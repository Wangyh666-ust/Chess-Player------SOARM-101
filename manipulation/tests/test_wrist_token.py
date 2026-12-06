"""The optional wrist token changes representation, not observation content."""

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from manipulation.tests.test_wrist_history import HAS_TORCH, wrist_dataset
from manipulation.tests.test_wrist_tilt import add_tilt
from manipulation.training_adapter import TrainingAdapter
from manipulation.gripper import ACTION_TYPE, INTENTS

if HAS_TORCH:
    import torch
    from manipulation.act_policy import ACTPolicy, PolicyRunner


@unittest.skipUnless(HAS_TORCH, 'Install manipulation/requirements-training.txt')
class WristTokenTests(unittest.TestCase):
    def test_split_columns_masks_gradients_and_checkpoint_roundtrip(self):
        torch.set_num_threads(1)

        for timed in (False, True):
            with self.subTest(timed=timed), tempfile.TemporaryDirectory() as directory:
                dataset = wrist_dataset(directory)
                add_tilt(dataset)
                adapter = TrainingAdapter.fit(
                    dataset, 3, intent_timing=timed, wrist_history=True, wrist_tilt=True,
                )
                example = adapter[0]
                config = dict(
                    horizon=2, hidden_size=16, arm_bounds=[[-2, 3]] * 5,
                    history_size=3, history_features=31, dropout=0,
                    observation_size=len(example['observation']),
                )
                old = ACTPolicy(**config).eval()
                original = copy.deepcopy(old.state_dict())
                new = ACTPolicy(**config, wrist_token=True).eval()
                new.load_context_weights(original)
                observation = torch.tensor(example['observation'])[None].requires_grad_()
                history = torch.tensor(example['history'])[None]
                valid = torch.tensor(example['history_valid'])[None]
                wrist = torch.cat((observation[:, 989:1001], observation[:, -4:]), dim=1)
                context = torch.cat((observation[:, 6:989], observation[:, 1001:-4]), dim=1)

                # Splitting preserves projection coefficients, not attention outputs.
                torch.testing.assert_close(
                    new.context_projection(context) + new.wrist_projection(wrist),
                    old.context_projection(observation[:, 6:]),
                )
                torch.testing.assert_close(
                    new.context_positions.weight[:-1], old.context_positions.weight,
                )
                for key, value in old.state_dict().items():
                    torch.testing.assert_close(value, original[key], rtol=0, atol=0)

                # Poison padded history: neither attention stage may see it.
                history[~valid] = float('nan')
                with patch.object(new.decoder, 'forward', wraps=new.decoder.forward) as forward:
                    arm, logits, _ = new(observation, history=history, history_valid=valid)
                    self.assertEqual(
                        forward.call_args.kwargs['memory_key_padding_mask'].tolist(),
                        [[False, False, False, True, True, False, False]],
                    )
                self.assertTrue(torch.isfinite(arm).all() and torch.isfinite(logits).all())
                (arm.square().mean() + logits.square().mean()).backward()
                self.assertGreater(new.wrist_projection.weight.grad.abs().sum().item(), 0)
                self.assertGreater(observation.grad[:, 989:1001].abs().sum().item(), 0)

                # Old schema-8 checkpoints remain loadable with the default encoder.
                for model, options in ((old, config), (new, dict(config, wrist_token=True))):
                    path = Path(directory) / 'policy.pt'
                    torch.save(dict(
                        schema_version=8, architecture='structured_act_temporal_v2',
                        action_type=ACTION_TYPE, intent_classes=list(INTENTS),
                        model_config=options, model_state=model.state_dict(),
                        statistics=adapter.statistics, sample_stride=2, control_dt_s=.2,
                        gripper_controller={'test': True}, n_action_steps=1,
                    ), path)
                    runner = PolicyRunner(path)
                    with torch.no_grad():
                        expected = model(observation, history=history, history_valid=valid)
                        actual = runner.model(observation, history=history, history_valid=valid)
                    for a, b in zip(expected[:2], actual[:2]):
                        torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_requires_tilt_contract(self):
        with self.assertRaisesRegex(ValueError, 'requires current wrist tilt'):
            ACTPolicy(arm_bounds=[[-2, 3]] * 5, wrist_token=True)


if __name__ == '__main__':
    unittest.main()
