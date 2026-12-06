"""Causal wrist histories must match between recorded data and staged execution."""

import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
HAS_TORCH = importlib.util.find_spec("torch") is not None

if HAS_TORCH:
    import torch
    from manipulation.act_policy import ACTPolicy, PolicyRunner
from manipulation.gripper import ACTION_TYPE, INTENTS
from manipulation.tests.test_temporal import make_dataset
from manipulation.training_adapter import TrainingAdapter, WRIST_HISTORY
from manipulation.wrist_feedback import CONTRACT, camera_measurement, relative_feedback, feedback_features


def wrist_dataset(directory):
    """Use moving TCP frames and one delayed/missing camera observation."""

    dataset = make_dataset(directory)
    dataset.index['feedback_contract'] = CONTRACT
    episode = next(iter(dataset.episodes.values()))
    episode['feedback_contract'] = CONTRACT

    for i, row in enumerate(episode['samples']):
        now = row['time_s']
        tcp = np.eye(4)
        tcp[0, 3] = i * .002
        packet = camera_measurement(np.eye(4), np.eye(4), now, now, .9, yaw_known=True)
        row['wrist_feedback'] = relative_feedback(
            None if i == 2 else packet, now, tcp, episode['task_context']
        )

    return dataset


class WristHistoryTests(unittest.TestCase):
    def test_causal_rows_masks_and_missing_feedback(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = wrist_dataset(directory)
            adapter = TrainingAdapter.fit(dataset, history_size=3, wrist_history=True)
            rows = next(iter(dataset.episodes.values()))['samples']
            before = adapter[1]
            self.assertEqual(before['history'].shape, (3, 27))
            self.assertEqual(before['history_valid'].tolist(), [False, True, True])

            for encoded, row in zip(before['history'][-2:], (rows[0], rows[2])):
                np.testing.assert_array_equal(encoded[15:], feedback_features(row['wrist_feedback'], row['time_s']))

            # No camera detection is different from a zero displacement detection.
            self.assertEqual(before['history'][-1, 23], 0)
            self.assertEqual(before['history'][-2, 23], 1)
            rows[2]['action'][0] += 100
            rows[4]['wrist_feedback']['confidence'] = .1
            np.testing.assert_array_equal(before['history'], adapter[1]['history'])

            rows[2]['wrist_feedback'] = copy.deepcopy(rows[0]['wrist_feedback'])
            with self.assertRaises(ValueError):
                adapter[1]  # Age must agree with this historical timestamp.

    def test_contract_requires_wrist_data_and_history(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = make_dataset(directory)
            with self.assertRaisesRegex(ValueError, 'wrist observation'):
                TrainingAdapter.fit(dataset, history_size=3, wrist_history=True)

        with tempfile.TemporaryDirectory() as directory:
            dataset = wrist_dataset(directory)
            with self.assertRaisesRegex(ValueError, 'positive history'):
                TrainingAdapter.fit(dataset, wrist_history=True)

    @unittest.skipUnless(HAS_TORCH, "Install manipulation/requirements-training.txt")
    def test_migration_preserves_predictions_and_runner_matches_training(self):
        torch.set_num_threads(1)

        with tempfile.TemporaryDirectory() as directory:
            dataset = wrist_dataset(directory)
            old_adapter = TrainingAdapter.fit(dataset, history_size=3)
            adapter = TrainingAdapter(dataset, dict(old_adapter.statistics, wrist_history=WRIST_HISTORY), 3)
            config = dict(horizon=2, hidden_size=16, arm_bounds=[[-2, 3]] * 5,
                          history_size=3, dropout=0, observation_size=1001)
            old = ACTPolicy(**config).eval()
            new_config = dict(config, history_features=27)
            new = ACTPolicy(**new_config).eval()
            weights = copy.deepcopy(old.state_dict())
            weights['history_projection.weight'] = torch.nn.functional.pad(weights['history_projection.weight'], (0, 12))
            new.load_state_dict(weights)

            def predict(model, example):
                return model(torch.tensor(example['observation'])[None],
                             history=torch.tensor(example['history'])[None],
                             history_valid=torch.tensor(example['history_valid'])[None])

            with torch.inference_mode():
                for a, b in zip(predict(old, old_adapter[1])[:2], predict(new, adapter[1])[:2]):
                    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)

            payload = dict(schema_version=7, architecture='structured_act_temporal_v2',
                           action_type=ACTION_TYPE, intent_classes=list(INTENTS),
                           model_config=new_config, model_state=new.state_dict(), statistics=adapter.statistics,
                           sample_stride=2, control_dt_s=.2, gripper_controller={'test': True}, n_action_steps=1)
            path = Path(directory) / 'policy.pt'
            torch.save(payload, path)
            runner = PolicyRunner(path)
            rows = next(iter(dataset.episodes.values()))['samples']

            # Planner ticks populate the same past poses and issued actions as
            # training. ACT takes over at the next shared command boundary.
            for row in rows[:4]:
                runner.observe_action(row, dict(arm_targets=row['action'], gripper_intent=row['gripper_intent']))

            observation = dataset[2]['observation']
            with patch.object(runner.model, 'forward', wraps=runner.model.forward) as forward:
                runner(observation)
                np.testing.assert_array_equal(forward.call_args.kwargs['history'][0].numpy(), adapter[2]['history'])

            payload['schema_version'] = 6
            torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, 'contract disagree'):
                PolicyRunner(path)

            payload['schema_version'] = 7
            payload['model_config'] = config
            torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, 'history dimensions'):
                PolicyRunner(path)


if __name__ == '__main__':
    unittest.main()
