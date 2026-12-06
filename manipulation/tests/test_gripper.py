"""Check intent semantics, rate limits, and the discrete training target."""

import copy
import unittest
import tempfile
from pathlib import Path

from manipulation.dataset import EpisodeDataset, build_index, compute_statistics

from manipulation.episodes import validate_episode
from manipulation.gripper import ACTION_TYPE, GripperController, expert_intent, controller_contract
from manipulation.tests.test_pipeline import fixture_episode, collection, label_goals


class GripperTests(unittest.TestCase):
    def test_variable_jaw_positions_preserve_controller_contract(self):
        controller = dict(implementation="frozen_runner_pressure_feedback_with_intent_open_ramp",
                          open_position_rad=.15, close_limit_rad=-.08,
                          open_speed_rad_s=.05, simulated_target_contact_force_N=.25)
        other = dict(controller, open_position_rad=.08, close_limit_rad=-.15)
        self.assertEqual(controller_contract(controller), controller_contract(other))
        self.assertNotEqual(controller_contract(controller),
                            controller_contract(dict(other, open_speed_rad_s=.1)))
        self.assertEqual(controller["open_position_rad"], .15)
        self.assertEqual(controller_contract({"legacy": True}), {"legacy": True})

        for change in ({"open_position_rad": float("nan")}, {"close_limit_rad": .2},
                       {"simulated_target_contact_force_N": 0}):
            with self.assertRaises(ValueError):
                controller_contract(dict(controller, **change))

    def test_open_is_rate_limited_and_reaches_target_without_overshoot(self):
        controller = GripperController(0.04, 0.05)
        mode, command = controller.command("open", 0.0, 0.1)

        self.assertEqual(mode, "position")
        self.assertAlmostEqual(command, 0.005)
        self.assertEqual(controller.command("open", 0.039, 0.1), ("position", 0.04))
        self.assertEqual(controller.command("open", 0.041, 0.1), ("position", 0.04))

    def test_hold_requires_close_and_preserves_pressure_mode(self):
        controller = GripperController(0.04)

        with self.assertRaises(ValueError):
            controller.command("hold", 0, 0.01)

        self.assertEqual(controller.command("close", 0.02, 0.01), ("close", 0.02))
        self.assertEqual(controller.command("hold", 0.01, 0.01), ("hold", 0.01))
        controller.command("open", 0.01, 0.01)

        with self.assertRaises(ValueError):
            controller.command("hold", 0.01, 0.01)

        with self.assertRaises(ValueError):
            expert_intent("unknown")

    def test_intent_episode_requires_five_arm_targets_and_valid_category(self):
        episode = fixture_episode()
        episode["action_type"] = ACTION_TYPE

        for row in episode["samples"]:
            row["action"] = row["action"][:5]
            row["gripper_intent"] = "hold"

        self.assertEqual(validate_episode(episode), [])

        broken = copy.deepcopy(episode)
        broken["samples"][0]["gripper_intent"] = 0
        self.assertTrue(validate_episode(broken))

        broken = copy.deepcopy(episode)
        broken["samples"][0]["action"].append(0.0)
        self.assertTrue(validate_episode(broken))

    def test_loader_keeps_intents_categorical_and_masks_padding(self):
        episode = fixture_episode()
        episode["action_type"] = ACTION_TYPE
        intents = ["open", "close", "hold", "hold", "open"]

        for row, intent in zip(episode["samples"], intents):
            row["action"] = row["action"][:5]
            row["gripper_intent"] = intent

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "episodes"
            goals = Path(directory) / "goals.json"
            collection(root, [episode])
            label_goals(root, goals)
            index = build_index(root, goals, horizon=3)
            dataset = EpisodeDataset(root, index, include_images=False)

            self.assertEqual(dataset[1]["gripper_intent"], [1, 2, 2])
            self.assertEqual(dataset[-1]["gripper_intent"], [0, 0, 0])
            self.assertEqual(dataset[-1]["action_valid"], [True, False, False])
            self.assertEqual(len(compute_statistics(dataset)["action"]["mean"]), 5)
