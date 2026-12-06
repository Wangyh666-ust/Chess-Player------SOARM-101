"""Confirmed does not necessarily mean resolved, current or physically calibrated."""

import copy
import unittest

import numpy as np

from manipulation.perception import board_from_confirmation, observation_from_confirmation


class PerceptionTests(unittest.TestCase):
    def setUp(self):
        self.result = dict(id='selected-capture', unresolved={},
                           board={f'{file}{rank}': 'empty' for file in 'abcdefgh' for rank in '12345678'})
        self.result['board']['e2'] = 'wP'
        self.result['board']['a8'] = 'bR'

    def test_labels_frames_and_unknown_orientation(self):
        camera_robot = np.eye(4)
        camera_board = np.eye(4)
        camera_robot[0, 3], camera_board[0, 3] = .1, .3
        result = observation_from_confirmation(self.result, 'selected-capture', [0] * 6,
                                                camera_robot, camera_board, [.025] * 2, 'e2', 'e3')
        self.assertEqual(result['task_context']['board'][12], 1)
        self.assertEqual(result['task_context']['board'][56], 10)
        self.assertAlmostEqual(result['task_context']['source_xyz_m'][0], .3)
        self.assertFalse(result['task_context']['target_yaw_known'])

    def test_cached_unresolved_unsure_and_missing_boards_rejected(self):
        self.assertEqual(board_from_confirmation(self.result, 'selected-capture').count(0), 62)
        with self.assertRaisesRegex(ValueError, 'expected'):
            board_from_confirmation(self.result, 'another-capture')
        with self.assertRaisesRegex(ValueError, 'unresolved'):
            board_from_confirmation(dict(self.result, unresolved={'e2': 'manual review needed'}), 'selected-capture')

        broken = copy.deepcopy(self.result)
        broken['board']['e2'] = 'unsure'
        with self.assertRaisesRegex(ValueError, 'Unresolved'):
            board_from_confirmation(broken, 'selected-capture')
        del broken['board']['a8']
        with self.assertRaisesRegex(ValueError, '64'):
            board_from_confirmation(broken, 'selected-capture')
