"""Check observation/action round trips, categorical labels and train-only scales."""

import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np

from manipulation.dataset import EpisodeDataset, build_index
from manipulation.gripper import ACTION_TYPE
from manipulation.observations import task_context
from manipulation.training_adapter import TrainingAdapter, encode_observation
from manipulation.tests.test_pipeline import collection, fixture_episode, label_goals


def structured_episode(key, group, offset):
    episode = fixture_episode(key, group, offset)
    episode.update(
        domain="simulation",
        units={"arm": "model_rad", "gripper": "model_rad"},
        action_type=ACTION_TYPE,
        observation_type="structured_v1",
        videos={},
    )
    episode["task"]["destination_square"] = "e4"
    board = [0] * 64
    board[12] = 1
    episode["task_context"] = task_context(
        board, np.eye(4), [0.0245, 0.025], "e2", "e4"
    )

    for row in episode["samples"]:
        row["frames"] = {}
        row["action"] = row["action"][:5]
        row["gripper_intent"] = "open"

    return episode


class AdapterTests(unittest.TestCase):
    def test_batch_padding_roundtrip_and_training_only_statistics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "episodes"
            goals = Path(directory) / "goals.json"
            collection(root, [
                structured_episode("train", "game1", 0),
                structured_episode("val", "game2", 100),
            ])
            label_goals(root, goals)
            index = build_index(
                root, goals, assignments={"game1": "train", "game2": "validation"},
                horizon=3,
            )
            dataset = EpisodeDataset(root, index)
            adapter = TrainingAdapter.fit(dataset)
            batch = adapter.batch([0, 4])

            self.assertEqual(batch["observation"].shape, (2, 989))
            self.assertEqual(batch["arm_targets"].shape, (2, 3, 5))
            self.assertEqual(batch["gripper_intent"].dtype, np.int64)
            self.assertEqual(batch["action_valid"][1].tolist(), [True, False, False])
            self.assertEqual(adapter.statistics["state"]["mean"][0], 2.0)

            decoded = adapter.decode_action(adapter[0]["arm_targets"][0], 0)
            np.testing.assert_allclose(decoded["arm_targets"], dataset[0]["action"][0], atol=1e-6)
            self.assertEqual(decoded["gripper_intent"], "open")

            validation = EpisodeDataset(root, index, split="validation")
            TrainingAdapter(validation, adapter.statistics)

            with self.assertRaises(ValueError):
                TrainingAdapter.fit(validation)

            broken = copy.deepcopy(adapter.statistics)
            broken["action"]["std"][0] = 0

            with self.assertRaises(ValueError):
                TrainingAdapter(dataset, broken)

            obs = dataset[0]["observation"]
            obs["goal"] = [0, 1]

            with self.assertRaises(ValueError):
                encode_observation(obs, adapter.statistics)

            with self.assertRaises(ValueError):
                adapter.decode_action([0] * 5, 3)
