"""Check held-command timing, disturbance exclusion and collection split identity."""

import copy
import gzip
import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import tempfile
import unittest

from manipulation.collect_replays import ExpertCommands, collect_replay, validate_takeover
from manipulation.dataset import build_index, EpisodeDataset
from manipulation.episodes import merge_collections, load_collection, JOINTS, write_episode, read_episode
from robot_calibration.records import write_json, sha256
from manipulation.tests.test_pipeline import collection, label_goals
from manipulation.tests.test_training_adapter import structured_episode


class RecoveryTests(unittest.TestCase):
    def test_disturbance_is_once_and_held_without_accumulation(self):
        stream = ExpertCommands(stride=2, degrees=0.25, commands=2)
        nominal = [0.1] * 5
        packets = [stream.sample(nominal, "open", phase) for phase in
                   ("home", "source", "source", "source", "source", "source", "source", "source")]
        joint = JOINTS.index("wrist_roll")

        self.assertEqual([p[2] for p in packets], [False, False, True, True, True, True, False, False])
        self.assertEqual(stream.start, 2)
        self.assertEqual(nominal, [0.1] * 5)
        self.assertAlmostEqual(packets[2][0][joint], 0.1 + math.radians(0.25))
        self.assertEqual(packets[2][0], packets[4][0])
        self.assertEqual(packets[6][0], nominal)

        # Caller mutation cannot corrupt the next held command.
        packets[6][0][joint] = 99
        self.assertEqual(stream.sample(nominal, "close", "hold")[0], nominal)
        self.assertEqual(stream.sample(nominal, "hold", "hold")[1], "close")

    def test_invalid_disturbance_is_rejected(self):
        for kwargs in ({"stride": 0}, {"degrees": float("nan")}, {"degrees": 3},
                       {"phase": "release"}, {"joint": "gripper"}, {"commands": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ExpertCommands(**kwargs)

    def test_takeover_requires_explicit_compatible_boundaries(self):
        validate_takeover(24, 12, 12, 100, 0)

        for start, resume, degrees in ((0, 12, 0), (13, 12, 0), (24, 120, 0),
                                       (24, None, 0), (24, 12, 0.25)):
            with self.subTest(start=start, resume=resume), self.assertRaises(ValueError):
                validate_takeover(start, resume, 12, 100, degrees)

    def test_merge_preserves_groups_exclusions_and_stride_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = root / "first", root / "second"
            source = structured_episode("episode_000", "same_game", 0)
            source["command_stride"] = 2
            changed = copy.deepcopy(source)
            changed["samples"][1].update(eligible=False, exclusion_reasons=["scripted_disturbance"])

            for path, episode in ((first, source), (second, changed)):
                collection(path, [episode])
                label_goals(path, path / "goals.json")

            combined = root / "combined"
            merge_collections([first, second], combined)
            _, episodes = load_collection(combined)
            self.assertEqual(len(episodes), 2)
            self.assertEqual({ep["split_group"] for ep in episodes.values()}, {"same_game"})
            index = build_index(combined, combined / "goals.json", horizon=2, sample_stride=2)
            dataset = EpisodeDataset(combined, index)

            for window in dataset.windows:
                ep = dataset.episodes[window["episode_id"]]
                self.assertTrue(all(row["eligible"] for row in ep["samples"][window["start"]:window["stop"]]))

            with self.assertRaisesRegex(ValueError, "recorded command stride"):
                build_index(combined, combined / "goals.json", sample_stride=1)

            with self.assertRaises(FileExistsError):
                merge_collections([first], combined)

    def test_pre_command_pairing_and_failed_rollout_exclusion(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "robot_windows.urdf").write_text("test-only model identity")
            write_json(root / "materialization.json", {})
            episode = structured_episode("episode_000", "same_game", 0)
            episode.update(physical_outcome_verified=True, gripper_controller={},
                           coordinate_system="so101-urdf:" + sha256(root / "robot_windows.urdf"))
            write_episode(root / "source.json", episode)
            write_json(root / "query.json", dict(
                asset_dir=str(root), case=dict(source="e2", dest="e4", target_key="test-pawn"),
            ))

            class FakeWorld:
                """Exercise collection bookkeeping, not physical success scoring."""

                def __init__(self, *args, wrist_feedback_config=None):
                    self.world = SimpleNamespace(dt=0.1)
                    self.rows = [{}]
                    self.criteria = {}
                    self.elapsed_steps = 0
                    self.reason = None
                    self.gripper = SimpleNamespace(previous_intent="open")

                def reset(self):
                    return dict(state=[0.0] * 6, task_context=episode["task_context"])

                def step(self, action):
                    self.elapsed_steps += 1
                    return dict(state=[10.0 * self.elapsed_steps] * 6), False, {}

                def score(self):
                    return dict(complete_transfer_success=False, physical_result="evaluated")

                def evidence(self):
                    return dict(rows=self.rows)

                def close(self):
                    pass

            with patch("manipulation.collect_replays.RolloutEnv", FakeWorld):
                collect_replay(root, root / "query.json", root / "source.json", root / "out", stride=1)

            saved = read_episode(root / "out/episode_000.json")
            self.assertEqual(saved["samples"][0]["state"], [0.0] * 6)
            self.assertEqual(saved["samples"][1]["state"], [10.0] * 6)
            self.assertFalse(saved["imitation_candidate"])
            self.assertTrue(all(not row["eligible"] for row in saved["samples"]))
            self.assertEqual(saved["evaluation_evidence"]["sha256"], sha256(root / "out/physical.json.gz"))

            class ChangedBoard(FakeWorld):
                def reset(self):
                    observation = copy.deepcopy(super().reset())
                    observation["task_context"]["source_xyz_m"][2] += 0.003
                    return observation

            with patch("manipulation.collect_replays.RolloutEnv", ChangedBoard):
                with self.assertRaisesRegex(ValueError, "Board geometry changed"):
                    collect_replay(root, root / "query.json", root / "source.json",
                                   root / "changed-board", stride=1)

            class FakePolicy:
                control_scope = "transfer"
                sample_stride = 1

                def check_environment(self, *args):
                    pass

                def __call__(self, observation):
                    return dict(arm_targets=[0.123] * 5, gripper_intent="open")

            (root / "checkpoint.pt").write_text("mocked checkpoint")

            for success in (True, False):
                output = root / f"takeover-{success}"
                report = dict(complete_transfer_success=success, physical_result="evaluated")

                with patch("manipulation.collect_replays.RolloutEnv", FakeWorld), \
                     patch("manipulation.act_policy.PolicyRunner", return_value=FakePolicy()), \
                     patch.object(FakeWorld, "score", return_value=report):
                    collect_replay(
                        root, root / "query.json", root / "source.json", output,
                        stride=1, checkpoint=root / "checkpoint.pt",
                        takeover_step=2, resume_step=1,
                    )

                saved = read_episode(output / "episode_000.json")
                rows = saved["samples"]
                self.assertEqual(saved["split_group"], "same_game")
                self.assertEqual(rows[0]["action"], [0.123] * 5)
                self.assertEqual(rows[2]["action"], episode["samples"][1]["action"])
                self.assertEqual(rows[2]["state"], [20.0] * 6)
                self.assertEqual(len(rows), len(episode["samples"]) + 1)
                self.assertTrue(all(not row["eligible"] for row in rows[:2]))
                self.assertIn("policy_prefix", rows[0]["exclusion_reasons"])
                self.assertTrue(all(row["eligible"] == success for row in rows[2:]))
                self.assertEqual(saved["provenance"]["takeover"]["state"], [20.0] * 6)

                self.assertEqual(saved["evaluation_evidence"]["warmup_steps"], 1)
                self.assertEqual(saved["evaluation_evidence"]["criteria"], {})


    def test_saved_evidence_checks_explicit_warmup_and_timing(self):
        from simulation.evaluation.check_episode import check_episode

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "physical.json.gz"
            episode = structured_episode("episode_000", "same_game", 0)
            rows = [{"phase": "home", "time_s": 0.1}]
            rows += [dict(phase="policy", time_s=row["time_s"] + 0.2)
                     for row in episode["samples"]]
            evidence = dict(task=episode["task"], dt_s=0.1, rows=rows)

            def save():
                with gzip.open(path, "wt") as stream:
                    json.dump(evidence, stream)

                episode["evaluation_evidence"] = dict(
                    path=str(path), sha256=sha256(path), warmup_steps=1, criteria={},
                )

            save()
            scored = dict(physical_result="evaluated", complete_transfer_success=True)

            with patch("simulation.evaluation.check_episode.score_transfer", return_value=scored):
                self.assertEqual(check_episode(episode)["physical_result"], "evaluated")
                evidence["rows"][-1]["time_s"] += 0.1
                save()
                self.assertEqual(check_episode(episode)["physical_result"], "inconclusive")
                evidence["rows"][-1]["time_s"] -= 0.1
                evidence["rows"][0]["phase"] = "carry"
                save()
                self.assertEqual(check_episode(episode)["physical_result"], "inconclusive")
