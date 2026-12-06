"""Tilt inputs preserve causal history, coordinate frames and old checkpoints."""

import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from manipulation.tests.test_wrist_history import HAS_TORCH, wrist_dataset
from manipulation.training_adapter import TrainingAdapter, WRIST_TILT
from manipulation.wrist_feedback import tilt_features
from manipulation.gripper import ACTION_TYPE, INTENTS

if HAS_TORCH:
    import torch
    from manipulation.act_policy import ACTPolicy, PolicyRunner


def add_tilt(dataset):
    """Give each valid camera capture a distinct tilted orientation."""

    episode = next(iter(dataset.episodes.values()))
    for i, row in enumerate(episode['samples']):
        feedback = row['wrist_feedback']
        feedback['orientation_valid'] = feedback['position_valid']
        feedback['piece_quaternion_robot_xyzw'] = (
            Rotation.from_euler('xy', [i * 2, 7], degrees=True).as_quat().tolist()
            if feedback['position_valid'] else [0.] * 4
        )
    return episode


class WristTiltTests(unittest.TestCase):
    def test_board_coordinates_sign_and_unknown_masks(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = wrist_dataset(directory)
            episode = add_tilt(dataset)
            row = episode['samples'][0]
            board = np.eye(4)
            board[:3, :3] = Rotation.from_euler('xyz', [12, -8, 37], degrees=True).as_matrix()
            context = dict(episode['task_context'], robot_from_board=board.tolist())
            local = Rotation.from_euler('xy', [9, 17], degrees=True).as_matrix()
            feedback = row['wrist_feedback']
            feedback['piece_quaternion_robot_xyzw'] = Rotation.from_matrix(board[:3, :3] @ local).as_quat()
            result = tilt_features(feedback, row['time_s'], context)
            np.testing.assert_allclose(result[:3], local[:, 2], atol=1e-7)
            self.assertEqual(result[3], 1)
            feedback['piece_quaternion_robot_xyzw'] *= -1
            np.testing.assert_array_equal(result, tilt_features(feedback, row['time_s'], context))

            missing = episode['samples'][2]
            np.testing.assert_array_equal(tilt_features(missing['wrist_feedback'], missing['time_s'], context), np.zeros(4))
            feedback.pop('orientation_valid')
            with self.assertRaisesRegex(ValueError, 'explicit orientation'):
                tilt_features(feedback, row['time_s'], context)

    def test_current_history_and_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = wrist_dataset(directory)
            episode = add_tilt(dataset)
            adapter = TrainingAdapter.fit(dataset, 3, intent_timing=True, wrist_history=True, wrist_tilt=True)
            result = adapter[1]
            self.assertEqual(result['observation'].shape, (1006,))
            self.assertEqual(result['history'].shape, (3, 31))
            np.testing.assert_array_equal(result['observation'][-4:], result['history'][-1, -4:])
            for encoded, row in zip(result['history'][-2:], episode['samples'][::2]):
                np.testing.assert_array_equal(encoded[-4:], tilt_features(row['wrist_feedback'], row['time_s'], episode['task_context']))

            episode['samples'][4]['wrist_feedback']['piece_quaternion_robot_xyzw'] = [1, 0, 0, 0]
            np.testing.assert_array_equal(result['history'], adapter[1]['history'])
            with self.assertRaisesRegex(ValueError, 'wrist history'):
                TrainingAdapter.fit(dataset, 3, wrist_tilt=True)

    @unittest.skipUnless(HAS_TORCH, 'Install manipulation/requirements-training.txt')
    def test_migration_and_live_history(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            dataset = wrist_dataset(directory)
            episode = add_tilt(dataset)
            old_adapter = TrainingAdapter.fit(dataset, 3, intent_timing=True, wrist_history=True)
            adapter = TrainingAdapter(dataset, dict(old_adapter.statistics, wrist_tilt=WRIST_TILT), 3)
            config = dict(horizon=2, hidden_size=16, arm_bounds=[[-2, 3]] * 5,
                          history_size=3, history_features=27, dropout=0, observation_size=1002)
            old = ACTPolicy(**config).eval()
            new_config = dict(config, history_features=31, observation_size=1006)
            new = ACTPolicy(**new_config).eval()
            weights = copy.deepcopy(old.state_dict())
            for name in ('context_projection.weight', 'history_projection.weight'):
                weights[name] = torch.nn.functional.pad(weights[name], (0, 4))
            new.load_state_dict(weights)

            def predict(model, example):
                return model(torch.tensor(example['observation'])[None],
                             history=torch.tensor(example['history'])[None],
                             history_valid=torch.tensor(example['history_valid'])[None])

            with torch.inference_mode():
                for a, b in zip(predict(old, old_adapter[1])[:2], predict(new, adapter[1])[:2]):
                    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)

            payload = dict(schema_version=8, architecture='structured_act_temporal_v2',
                           action_type=ACTION_TYPE, intent_classes=list(INTENTS),
                           model_config=new_config, model_state=new.state_dict(), statistics=adapter.statistics,
                           sample_stride=2, control_dt_s=.2, gripper_controller={'test': True}, n_action_steps=1)
            path = Path(directory) / 'policy.pt'
            torch.save(payload, path)
            runner = PolicyRunner(path)
            for row in episode['samples'][:4]:
                observation = dict(row, task_context=episode['task_context'])
                runner.observe_action(observation, dict(arm_targets=row['action'], gripper_intent=row['gripper_intent']))

            with patch.object(runner.model, 'forward', wraps=runner.model.forward) as forward:
                runner(dataset[2]['observation'])
                np.testing.assert_array_equal(forward.call_args.kwargs['history'][0].numpy(), adapter[2]['history'])
                np.testing.assert_array_equal(forward.call_args.args[0][0].numpy(), adapter[2]['observation'])

            payload['schema_version'] = 7
            torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, 'contract disagree'):
                PolicyRunner(path)


if __name__ == '__main__':
    unittest.main()
