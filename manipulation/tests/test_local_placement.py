"""Compact placement keeps causal geometry while removing game identifiers."""

import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from manipulation.tests.test_handoff_progress import placement_dataset
from manipulation.tests.test_wrist_history import HAS_TORCH
from manipulation.training_adapter import TrainingAdapter, observation_size
from manipulation.gripper import ACTION_TYPE, INTENTS
from manipulation.observations import square_index

if HAS_TORCH:
    import torch
    from manipulation.act_policy import ACTPolicy, PolicyRunner


class LocalPlacementTests(unittest.TestCase):
    def test_geometry_history_and_piece_kind_are_retained(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset, episode = placement_dataset(directory)
            settings = dict(history_size=3, intent_timing=True, wrist_history=True,
                            wrist_tilt=True, handoff_progress=True)
            full = TrainingAdapter.fit(dataset, **settings)
            local = TrainingAdapter.fit(dataset, local_placement=True, **settings)
            before = local[0]

            self.assertEqual(observation_size(local.statistics), 58)
            np.testing.assert_array_equal(before['observation'][:6], full[0]['observation'][:6])
            np.testing.assert_array_equal(before['observation'][6:-6], full[0]['observation'][966:])
            np.testing.assert_array_equal(before['history'], full[0]['history'])
            self.assertEqual(before['observation'][-6:].sum(), 1)

            context = episode['task_context']
            source = square_index(context['source_square'])
            destination = square_index(context['destination_square'])
            other = next(i for i in range(64) if i not in (source, destination))
            context['board'][other] = 2 if context['board'][other] != 2 else 3
            np.testing.assert_array_equal(before['observation'], local[0]['observation'])

            context['target_type'] = context['board'][source] = context['target_type'] % 6 + 1
            self.assertFalse(np.array_equal(before['observation'][-6:], local[0]['observation'][-6:]))

    def test_contract_requires_explicit_handoff(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset, _ = placement_dataset(directory)
            with self.assertRaisesRegex(ValueError, 'handoff progress'):
                TrainingAdapter.fit(dataset, 3, wrist_history=True, wrist_tilt=True, local_placement=True)

    @unittest.skipUnless(HAS_TORCH, 'Install manipulation/requirements-training.txt')
    def test_schema_and_training_runtime_parity(self):
        torch.set_num_threads(1)

        with tempfile.TemporaryDirectory() as directory:
            dataset, episode = placement_dataset(directory)
            adapter = TrainingAdapter.fit(dataset, 3, intent_timing=True, wrist_history=True,
                                          wrist_tilt=True, handoff_progress=True, local_placement=True)
            config = dict(horizon=2, hidden_size=16, arm_bounds=[[-2, 3]] * 5,
                          history_size=3, history_features=31, dropout=0, observation_size=58)
            model = ACTPolicy(**config).eval()
            payload = dict(schema_version=10, architecture='structured_act_temporal_v2',
                           control_scope='place', release_handoff=True, action_type=ACTION_TYPE,
                           intent_classes=list(INTENTS), model_config=config, model_state=model.state_dict(),
                           statistics=adapter.statistics, sample_stride=2, control_dt_s=.2,
                           gripper_controller={'test': True}, n_action_steps=1)
            path = Path(directory)/'policy.pt'
            torch.save(payload, path)

            for index, tick in enumerate((2, 4)):
                runner = PolicyRunner(path)
                for i, row in enumerate(episode['samples'][:tick]):
                    if i == 2:
                        runner.begin_placement(row)
                    runner.observe_action(dict(row, task_context=episode['task_context']),
                                          dict(arm_targets=row['action'], gripper_intent=row['gripper_intent']))
                if tick == 2:
                    runner.begin_placement(episode['samples'][2])

                with patch.object(runner.model, 'forward', wraps=runner.model.forward) as forward:
                    runner(dataset[index]['observation'])
                    np.testing.assert_allclose(forward.call_args.args[0][0].numpy(),
                                               adapter[index]['observation'], atol=1e-7)

            bad = copy.deepcopy(payload)
            bad['schema_version'] = 9
            torch.save(bad, path)
            with self.assertRaisesRegex(ValueError, 'contract disagree'):
                PolicyRunner(path)


if __name__ == '__main__':
    unittest.main()
