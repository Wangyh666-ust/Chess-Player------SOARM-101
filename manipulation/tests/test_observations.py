"""Check calibrated geometry, unknown yaw and camera-free episode boundaries."""

import copy
import math
import unittest

import numpy as np

from manipulation.episodes import validate_episode
from manipulation.observations import robot_from_board, task_context
from manipulation.tests.test_pipeline import fixture_episode


class StructuredTests(unittest.TestCase):
    def context(self):
        board = [0] * 64
        board[0] = 2  # White knight, a1.

        return task_context(board, np.eye(4), [0.0245, 0.025], "a1", "b2")

    def test_camera_composition_and_rotated_rectangular_grid(self):
        camera_robot = np.eye(4)
        camera_robot[:3, 3] = [1, 2, 3]
        robot_board = np.array(
            [[0, -1, 0, 0.2], [1, 0, 0, 0.1], [0, 0, 1, 0.015], [0, 0, 0, 1]]
        )
        transform = robot_from_board(camera_robot, camera_robot @ robot_board)
        context = task_context(
            self.context()["board"], transform, [0.0245, 0.025], "a1", "b2", math.pi / 2
        )

        np.testing.assert_allclose(context["destination_xyz_m"], [0.175, 0.1245, 0.015])
        np.testing.assert_allclose(context["target_yaw_sin_cos"], [1, 0], atol=1e-8)
        self.assertTrue(context["target_yaw_known"])
        self.assertFalse(self.context()["target_yaw_known"])
        self.assertEqual(self.context()["target_yaw_sin_cos"], [0, 0])

    def test_bad_calibration_and_unresolved_board(self):
        for transform in (np.diag([2, 1, 1, 1]), np.diag([-1, 1, 1, 1])):
            with self.assertRaises(ValueError):
                robot_from_board(np.eye(4), transform)

        board = self.context()["board"]
        board[1] = -1

        with self.assertRaises(ValueError):
            task_context(board, np.eye(4), [0.025, 0.025], "a1", "b2")

    def test_camera_free_contract_and_corrupted_context(self):
        episode = fixture_episode()
        episode.update(
            observation_type="structured_v1", task_context=self.context(), videos={}
        )
        episode["task"].update(source_square="a1", destination_square="b2")

        for row in episode["samples"]:
            row["frames"] = {}

        self.assertEqual(validate_episode(episode), [])

        for field, value in (
            ("destination_xyz_m", [9, 9, 9]),
            ("target_yaw_sin_cos", [0, 1]),
        ):
            broken = copy.deepcopy(episode)
            broken["task_context"][field] = value
            self.assertTrue(validate_episode(broken))

        episode.pop("observation_type")
        self.assertTrue(validate_episode(episode))  # Legacy RGB still requires images.
