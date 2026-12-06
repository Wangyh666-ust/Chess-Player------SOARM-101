"""Check metric frames, causal availability, masks and synthetic sensor limits."""

import copy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from manipulation.dataset import build_index, EpisodeDataset
from manipulation.episodes import validate_episode
from manipulation.training_adapter import TrainingAdapter
from manipulation.tests.test_pipeline import collection, label_goals
from manipulation.tests.test_training_adapter import structured_episode
from manipulation.wrist_feedback import (
    CONTRACT, camera_measurement, relative_feedback, feedback_features, SyntheticWristSensor,
)


def transform(x=0, y=0, z=0):
    value = np.eye(4)
    value[:3, 3] = [x, y, z]
    return value


class WristFeedbackTests(unittest.TestCase):
    def test_full_orientation_is_robot_frame_planner_only_and_masks_with_age(self):
        camera = transform(.2, .1, .1)
        camera[:3, :3] = Rotation.from_euler('xyz', [20, -15, 70], degrees=True).as_matrix()
        piece = transform(.02, .01, .03)
        piece[:3, :3] = Rotation.from_euler('xyz', [1, 9, 3], degrees=True).as_matrix()
        packet = camera_measurement(piece, camera, 1., 1.08, .9, orientation_known=True)
        value = relative_feedback(packet, 1.1, transform(), self.context)
        np.testing.assert_allclose(
            Rotation.from_quat(value['piece_quaternion_robot_xyzw']).as_matrix(),
            (camera @ piece)[:3, :3], atol=1e-12)

        legacy = dict(value)
        del legacy['orientation_valid'], legacy['piece_quaternion_robot_xyzw']
        np.testing.assert_array_equal(feedback_features(value, 1.1), feedback_features(legacy, 1.1))
        for now, confidence in ((1.3, .9), (1.1, .2)):
            masked = relative_feedback(dict(packet, confidence=confidence), now, transform(), self.context)
            self.assertFalse(masked['orientation_valid'])
            self.assertEqual(masked['piece_quaternion_robot_xyzw'], [0.] * 4)
            feedback_features(masked, now)

        for changes in ({'piece_quaternion_robot_xyzw': [0., 0., 0., 2.]},
                        {'orientation_valid': False}, {'orientation_valid': 1},
                        {'piece_quaternion_robot_xyzw': [float('nan')] * 4}):
            with self.assertRaisesRegex(ValueError, 'orientation'):
                feedback_features(dict(value, **changes), 1.1)

    def setUp(self):
        self.context = dict(robot_from_board=transform().tolist(), destination_xyz_m=[.3, .1, 0])
        self.packet = camera_measurement(transform(.02, .01, .03), transform(.2, .1, .1),
                                         1.0, 1.08, .9, yaw_known=True)

    def test_capture_calibration_current_tcp_and_yaw_frames(self):
        feedback = relative_feedback(self.packet, 1.1, transform(.2, .1, .1), self.context)
        np.testing.assert_allclose(feedback['piece_in_tcp_m'], [.02, .01, .03])
        np.testing.assert_allclose(feedback['destination_error_board_m'], [-.08, .01, .13])
        np.testing.assert_allclose(feedback['yaw_sin_cos'], [0, 1])

        # The camera pose was fixed at exposure. Only the current TCP moves.
        moved = relative_feedback(self.packet, 1.1, transform(.21, .1, .1), self.context)
        self.assertAlmostEqual(moved['piece_in_tcp_m'][0], .01)
        board = copy.deepcopy(self.context)
        board['robot_from_board'] = [[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
        rotated = relative_feedback(self.packet, 1.1, transform(), board)
        np.testing.assert_allclose(rotated['yaw_sin_cos'], [-1, 0], atol=1e-8)
        self.assertEqual(feedback_features(feedback, 1.1).shape, (12,))

    def test_missing_stale_uncertain_future_and_bad_masks(self):
        missing = relative_feedback(None, 0, transform(), self.context)
        self.assertEqual(feedback_features(missing, 0)[8:10].tolist(), [0, 0])

        for now, confidence in ((1.3, .9), (1.1, .2)):
            packet = dict(self.packet, confidence=confidence)
            value = relative_feedback(packet, now, transform(), self.context)
            self.assertFalse(value['position_valid'])
            np.testing.assert_array_equal(feedback_features(value, now)[:10], 0)

        with self.assertRaisesRegex(ValueError, 'future'):
            relative_feedback(self.packet, 1.01, transform(), self.context)

        good = relative_feedback(self.packet, 1.1, transform(), self.context)
        for key, value in (('age_s', 0), ('available_at_s', 1.2),
                           ('position_valid', False), ('confidence', float('nan'))):
            bad = dict(good, **{key: value})
            with self.subTest(field=key), self.assertRaises(ValueError):
                feedback_features(bad, 1.1)

    def test_sensor_rate_latency_visibility_dropout_and_no_physics_mutation(self):
        class Physics:
            hit = 2

            def getMatrixFromQuaternion(self, quaternion):
                return np.eye(3).reshape(-1).tolist()

            def getLinkState(self, *args, **kwargs):
                return [None] * 4 + [[0, 0, .1], [0, 0, 0, 1]]

            def rayTest(self, *args, **kwargs):
                return [(self.hit,)]

        world = SimpleNamespace(
            robot=1, tcp_link=2, client=0, bodies={'piece': 2},
            case={'target_key': 'piece', 'pieces': [{'key': 'piece', 'type': 'knight'}]},
            geometry={'knight': {'height_m': .03}},
            bottom_pose=lambda key: ([0, 0, 0], [0, 0, 0, 1]),
        )
        reader = SimpleNamespace(
            world=world, p=Physics(),
            camera_pose=lambda view: (np.array([0., 0, .5]), np.zeros(3), np.array([0., 1, 0])),
            cameras={'near_m': .01, 'far_m': 2, 'width': 320, 'height': 180,
                     'wrist': {'vertical_fov_deg': 75}},
        )
        config = dict(period_s=.1, latency_s=.08, position_std_m=0, yaw_std_deg=0,
                      dropout_probability=0, confidence=.9, seed=7)
        sensor = SyntheticWristSensor(reader, config)
        full_pose = SyntheticWristSensor(reader, dict(config, tilt_std_deg=1.))
        legacy_packet, full_packet = sensor.capture(0), full_pose.capture(0)
        np.testing.assert_array_equal(np.asarray(legacy_packet['robot_from_piece'])[:3, 3],
                                      np.asarray(full_packet['robot_from_piece'])[:3, 3])
        self.assertFalse(legacy_packet['orientation_known'])
        self.assertTrue(full_packet['orientation_known'])
        with self.assertRaisesRegex(ValueError, 'bounds'):
            SyntheticWristSensor(reader, dict(config, tilt_std_deg=-1))

        self.assertFalse(sensor.observe(0, self.context)['position_valid'])
        self.assertFalse(sensor.observe(.05, self.context)['position_valid'])
        first = sensor.observe(.1, self.context)
        self.assertTrue(first['position_valid'])
        self.assertEqual(first['captured_at_s'], 0)
        self.assertEqual(first, sensor.observe(.1, self.context))

        reader.p.hit = 1  # The robot occludes the target.
        self.assertFalse(sensor.observe(.4, self.context)['position_valid'])
        reader.p.hit = 2
        lost = SyntheticWristSensor(reader, dict(config, dropout_probability=1))
        self.assertFalse(lost.observe(1, self.context)['position_valid'])
        world.bottom_pose = lambda key: ([10, 0, 0], [0, 0, 0, 1])
        self.assertIsNone(SyntheticWristSensor(reader, config).capture(0))

    def test_dataset_uses_current_feedback_only_and_rejects_mixed_contracts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / 'episodes'
            goals = Path(temporary) / 'goals.json'
            episode = structured_episode('one', 'game', 0)
            episode['feedback_contract'] = CONTRACT

            for row in episode['samples']:
                row['wrist_feedback'] = relative_feedback(None, row['time_s'], transform(), episode['task_context'])

            collection(root, [episode])
            label_goals(root, goals)
            index = build_index(root, goals, horizon=2)
            dataset = EpisodeDataset(root, index)
            adapter = TrainingAdapter.fit(dataset)
            self.assertEqual(adapter[0]['observation'].shape, (1001,))
            before = adapter[0]['observation'].copy()
            dataset.episodes['one']['samples'][1]['wrist_feedback']['age_s'] = .5
            np.testing.assert_array_equal(before, adapter[0]['observation'])

            bad = copy.deepcopy(episode)
            bad['samples'][0]['wrist_feedback']['position_valid'] = True
            self.assertTrue(validate_episode(bad))

            mixed = Path(temporary) / 'mixed'
            collection(mixed, [episode, structured_episode('legacy', 'other', 0)])
            with self.assertRaisesRegex(ValueError, 'mix episodes'):
                build_index(mixed)
