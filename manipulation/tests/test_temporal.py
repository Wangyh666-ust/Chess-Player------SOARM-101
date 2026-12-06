"""Check causal history, gap boundaries and policy-rate command holding."""

import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from manipulation.dataset import EpisodeDataset, build_index, validate_windows
from manipulation.tests.test_pipeline import collection, label_goals
from manipulation.tests.test_training_adapter import structured_episode
from manipulation.training_adapter import TrainingAdapter, disturbance_interval

HAS_TORCH = importlib.util.find_spec("torch") is not None


def make_dataset(directory, excluded=False, brief_close=False):
    """Five 0.1-second samples; stride two produces 0.2-second policy targets."""

    root = Path(directory) / "episodes"
    goals = Path(directory) / "goals.json"
    episode = structured_episode("train", "game", 0)

    for row in episode["samples"]:
        row["command_interval_s"] = [row["time_s"]] * 2
        row["observation_interval_s"] = [row["time_s"]] * 2

    if excluded:
        episode["samples"][1]["eligible"] = False
        episode["samples"][1]["exclusion_reasons"] = ["test_gap"]

    if brief_close:
        for row, intent in zip(episode["samples"], ("open", "close", "hold", "hold", "hold")):
            row["gripper_intent"] = intent

    collection(root, [episode])
    label_goals(root, goals)
    index = build_index(root, goals, horizon=2, sample_stride=2)

    return EpisodeDataset(root, index)


def make_takeover(directory, prefix_stop=2, barrier=False):
    """A verified expert suffix after a recorded, target-ineligible policy prefix."""

    root = Path(directory) / "takeover"
    goals = Path(directory) / "goals.json"
    episode = structured_episode("takeover", "game", 0)
    episode.update(
        segment_kind="simulated_expert_takeover", physical_outcome_verified=True,
        command_stride=2, provenance={"takeover": {"takeover_step": prefix_stop}},
        gripper_controller={"test": True},
    )

    for i, row in enumerate(episode["samples"]):
        row["observation_interval_s"] = [row["time_s"]] * 2
        row["command_interval_s"] = [row["time_s"]] * 2

        if i < prefix_stop:
            row.update(eligible=False, exclusion_reasons=["policy_prefix"])
            row["action"] = [-100.0] * 5

    if barrier:
        episode["samples"][2]["exclusion_reasons"].append("operator_intervention")

    collection(root, [episode])
    label_goals(root, goals)
    index = build_index(root, goals, horizon=2, sample_stride=2)

    return EpisodeDataset(root, index)


def make_disturbance(directory):
    """Two excluded perturbation commands followed by verified expert recovery."""

    dataset = make_takeover(directory)
    episode = dataset.episodes["takeover"]
    episode.update(
        segment_kind="simulated_expert_recovery_replay",
        provenance={
            "expert_commands": {"stride": 2, "commands": 1, "degrees": 1.0},
            "disturbance_start_tick": 0,
        },
    )

    for row in episode["samples"][:2]:
        row["exclusion_reasons"] = ["scripted_disturbance"]

    return dataset


class TemporalDataTests(unittest.TestCase):
    def test_verified_disturbance_keeps_causal_history_but_not_targets(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = make_disturbance(directory)
            original = copy.deepcopy(dataset.episodes)
            adapter = TrainingAdapter.fit(dataset, history_size=3, intent_timing=True)
            example = adapter[0]

            self.assertEqual([w["start"] for w in dataset.windows], [2, 4])
            self.assertEqual(example["history_valid"].tolist(), [False, True, True])
            self.assertEqual(example["history"][-1, 14], 1)
            self.assertAlmostEqual(float(example["observation"][-1]), .2 / 5)
            np.testing.assert_allclose(adapter.statistics["action"]["mean"], [4.] * 5)
            self.assertEqual(dataset.episodes, original)

            episode = dataset.episodes["takeover"]
            episode["samples"][2]["action"][0] += 10
            episode["samples"][2]["gripper_intent"] = "close"
            changed = adapter[0]
            np.testing.assert_array_equal(changed["history"], example["history"])
            np.testing.assert_array_equal(changed["observation"], example["observation"])

            episode["physical_outcome_verified"] = False
            reset = TrainingAdapter.fit(dataset, history_size=3, intent_timing=True)[0]
            self.assertEqual(reset["history_valid"].tolist(), [False, False, True])
            self.assertEqual(reset["observation"][-1], 0)

    def test_disturbance_provenance_cannot_cross_unrelated_exclusions(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = make_disturbance(directory)
            episode = dataset.episodes["takeover"]
            self.assertEqual(disturbance_interval(episode), (0, 2))

            episode["samples"][1]["exclusion_reasons"].append("operator_intervention")
            with self.assertRaisesRegex(ValueError, "provenance"):
                disturbance_interval(episode)

            episode["provenance"]["disturbance_start_tick"] = 1
            with self.assertRaisesRegex(ValueError, "boundary"):
                disturbance_interval(episode)

    def test_stride_history_and_no_future_target_leakage(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = make_dataset(directory)
            adapter = TrainingAdapter.fit(dataset, history_size=3)
            first, second, last = adapter[0], adapter[1], adapter[2]

            self.assertEqual(len(dataset), 3)
            np.testing.assert_allclose(first["action_offset_s"], [0, 0.2])
            self.assertEqual(last["action_valid"].tolist(), [True, False])
            self.assertEqual(first["history_valid"].tolist(), [False, False, True])
            self.assertEqual(second["history_valid"].tolist(), [False, True, True])
            self.assertEqual(first["history"][-1, 14], 0)
            self.assertEqual(second["history"][-1, 14], 1)
            np.testing.assert_allclose(second["history"][-1, 6:11], first["arm_targets"][0])

            # Current and future targets must not enter history. Only past issued
            # commands are visible; training targets remain separate tensors.
            episode = next(iter(dataset.episodes.values()))
            episode["samples"][2]["action"][0] += 100
            episode["samples"][4]["state"][0] += 100
            changed = adapter[1]
            np.testing.assert_array_equal(second["history"], changed["history"])
            self.assertNotEqual(second["arm_targets"][0, 0], changed["arm_targets"][0, 0])

    def test_history_resets_at_exclusion_and_skipped_rows_are_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = make_dataset(directory, excluded=True)
            adapter = TrainingAdapter.fit(dataset, history_size=3)
            self.assertEqual(dataset.windows[1]["start"], 2)
            self.assertEqual(adapter[1]["history_valid"].tolist(), [False, False, True])
            self.assertEqual(adapter[1]["history"][-1, 14], 0)

            broken = copy.deepcopy(dataset.index)
            broken["windows"][0]["stop"] = 4

            with self.assertRaisesRegex(ValueError, "excluded sample"):
                validate_windows(broken, dataset.episodes)

    def test_unselected_failed_episode_does_not_block_sampling(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "episodes"
            goals = Path(directory) / "goals.json"
            good = structured_episode("good", "game1", 0)
            failed = structured_episode("failed", "game2", 0)
            failed["imitation_candidate"] = False

            for row, intent in zip(failed["samples"], ("open", "close", "hold", "hold", "hold")):
                row["gripper_intent"] = intent
                row["eligible"] = False
                row["exclusion_reasons"] = ["failed_episode"]

            collection(root, [good, failed])
            label_goals(root, goals)
            index = build_index(root, goals, horizon=2, sample_stride=2)
            self.assertEqual(len(EpisodeDataset(root, index)), 3)

    def test_stride_cannot_erase_brief_close(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "skips a gripper transition"):
                make_dataset(directory, brief_close=True)


    def test_takeover_history_retains_prefix_without_target_or_statistics_leakage(self):
        from manipulation.training_adapter import encode_history_step

        with tempfile.TemporaryDirectory() as directory:
            dataset = make_takeover(directory)
            original = copy.deepcopy(dataset.episodes)
            adapter = TrainingAdapter.fit(dataset, history_size=3)
            example = adapter[0]
            rows = dataset.episodes["takeover"]["samples"]

            self.assertEqual([w["start"] for w in dataset.windows], [2, 4])
            self.assertEqual(example["history_valid"].tolist(), [False, True, True])
            # The previous issued command is policy data, only in the INPUT.
            expected = encode_history_step(rows[2]["state"], dict(
                arm_targets=rows[0]["action"], gripper_intent=rows[0]["gripper_intent"],
            ), adapter.statistics)
            np.testing.assert_allclose(example["history"][-1], expected)
            np.testing.assert_allclose(adapter.statistics["action"]["mean"], [4.0] * 5)
            self.assertEqual(dataset.episodes, original)

            rows[2]["action"][0] += 10
            rows[4]["state"][0] += 10
            changed = adapter[0]
            np.testing.assert_array_equal(example["history"], changed["history"])
            self.assertNotEqual(example["arm_targets"][0, 0], changed["arm_targets"][0, 0])

    def test_takeover_history_stops_at_other_exclusions_and_stays_on_current_grid(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = make_takeover(directory, prefix_stop=4, barrier=True)
            adapter = TrainingAdapter.fit(dataset, history_size=3)
            example = adapter[0]

            self.assertEqual(dataset.windows[0]["start"], 4)
            self.assertEqual(example["history_valid"].tolist(), [False, False, True])
            self.assertEqual(example["history"][-1, 14], 0)
            np.testing.assert_allclose(example["history"][-1, :6], example["observation"][:6])

            # A prefix label alone is insufficient permission to cross exclusions.
            dataset.episodes["takeover"]["segment_kind"] = "ordinary_recording"
            adapter = TrainingAdapter.fit(dataset, history_size=3)
            self.assertEqual(adapter.run_starts["takeover", 4], 4)

    def test_takeover_history_resets_at_missing_indices_and_time_gaps(self):
        for mode in ("index", "time"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                dataset = make_takeover(directory)
                rows = dataset.episodes["takeover"]["samples"]

                for row in rows[2:]:
                    row["source_sample"] += int(mode == "index")
                    row["time_s"] += 1.0 if mode == "time" else 0.0

                adapter = TrainingAdapter.fit(dataset, history_size=3)
                self.assertEqual(adapter[0]["history_valid"].tolist(), [False, False, True])


@unittest.skipUnless(HAS_TORCH, "Install manipulation/requirements-training.txt")
class TemporalPolicyTests(unittest.TestCase):
    def test_decoder_cannot_attend_to_padded_history_outputs(self):
        """Encoder padding also needs masking when the decoder reads its output."""
        import torch
        from manipulation.act_policy import ACTPolicy

        torch.manual_seed(7)
        model = ACTPolicy(
            horizon=2, hidden_size=16, arm_bounds=[[-2, 3]] * 5,
            history_size=3, dropout=0,
        ).eval()
        observation = torch.zeros(1, 989)
        history = torch.zeros(1, 3, 15)
        valid = torch.tensor([[False, False, True]])

        def corrupt_padding(module, args, output):
            changed = output.clone()
            # Three non-history tokens precede the padded history positions.
            changed[:, 3:5] = torch.arange(16) * 1000.0
            return changed

        with torch.inference_mode():
            clean = model(observation, history=history, history_valid=valid)
            handle = model.observation_encoder.register_forward_hook(corrupt_padding)

            try:
                dirty = model(observation, history=history, history_valid=valid)
            finally:
                handle.remove()

        torch.testing.assert_close(clean[0], dirty[0])
        torch.testing.assert_close(clean[1], dirty[1])

    def test_coarse_timing_cannot_hide_irregular_raw_ticks(self):
        import torch
        from manipulation.train import control_contract

        with tempfile.TemporaryDirectory() as directory:
            dataset = make_dataset(directory)
            episode = next(iter(dataset.episodes.values()))
            episode["gripper_controller"] = {"test": True}
            adapter = TrainingAdapter.fit(dataset, history_size=3)
            batch = {key: torch.from_numpy(value) for key, value in adapter.batch(range(3)).items()}
            dt, _ = control_contract(dataset, batch)
            self.assertAlmostEqual(dt, 0.2)

            # Retained times 0, .2, .4 are unchanged, but the skipped .1 tick drifts.
            episode["samples"][1]["time_s"] += 0.01
            episode["samples"][1]["command_interval_s"] = [0.11, 0.11]

            with self.assertRaisesRegex(ValueError, "Underlying recording ticks"):
                control_contract(dataset, batch)

    def test_takeover_timing_checks_excluded_policy_ticks(self):
        import torch
        from manipulation.train import control_contract

        with tempfile.TemporaryDirectory() as directory:
            dataset = make_takeover(directory)
            adapter = TrainingAdapter.fit(dataset, history_size=3)
            batch = {k: torch.from_numpy(v) for k, v in adapter.batch(range(len(adapter))).items()}
            self.assertAlmostEqual(control_contract(dataset, batch)[0], 0.2)
            row = dataset.episodes["takeover"]["samples"][1]
            row["time_s"] += 0.01
            row["command_interval_s"] = [row["time_s"]] * 2

            with self.assertRaisesRegex(ValueError, "Underlying recording ticks"):
                control_contract(dataset, batch)

    def test_history_mask_holding_and_reset_match_training_contract(self):
        import torch
        from manipulation.gripper import ACTION_TYPE, INTENTS
        from manipulation.act_policy import ACTPolicy, PolicyRunner

        torch.set_num_threads(2)

        with tempfile.TemporaryDirectory() as directory:
            dataset = make_dataset(directory)
            adapter = TrainingAdapter.fit(dataset, history_size=3)
            config = {
                "horizon": 2, "hidden_size": 16, "arm_bounds": [[-2, 3]] * 5,
                "history_size": 3, "dropout": 0,
            }
            model = ACTPolicy(**config).eval()
            payload = {
                "schema_version": 4,
                "architecture": "structured_act_temporal_v2",
                "action_type": ACTION_TYPE,
                "intent_classes": list(INTENTS),
                "model_config": config,
                "model_state": model.state_dict(),
                "statistics": adapter.statistics,
                "sample_stride": 2,
                "control_dt_s": 0.2,
                "gripper_controller": {"test": True},
                "n_action_steps": 2,
            }
            checkpoint = Path(directory) / "policy.pt"
            torch.save(payload, checkpoint)
            runner = PolicyRunner(checkpoint)
            observations = [dataset[i]["observation"] for i in range(3)]

            with patch.object(runner.model, "forward", wraps=runner.model.forward) as forward:
                first = runner(observations[0])
                kwargs = forward.call_args.kwargs
                np.testing.assert_allclose(kwargs["history"].numpy()[0], adapter[0]["history"])
                self.assertEqual(first, runner(observations[1]))  # Hold at physics tick 1.
                second = runner(observations[1])  # Boundary at tick 2, queued action.
                self.assertEqual(second, runner(observations[2]))
                self.assertEqual(forward.call_count, 1)
                runner(observations[2])  # Boundary at tick 4, fresh prediction.
                self.assertEqual(forward.call_count, 2)
                self.assertEqual(forward.call_args.kwargs["history_valid"].tolist(), [[True] * 3])

            runner.reset()
            self.assertEqual(first, runner(observations[0]))
            self.assertEqual(len(runner.history), 1)
            runner.check_environment(adapter.statistics["coordinate_system"][-1], 0.1, {"test": True})

            # An illegal hold picks the model's best legal alternative; opening
            # invalidates hold again, including between consecutive chunks.
            runner.reset()
            predictions = [
                torch.tensor([[[2., 1., 3.], [0., 2., 3.]]]),
                torch.tensor([[[0., 1., 3.], [3., 1., 0.]]]),
                torch.tensor([[[2., 1., 3.], [2., 1., 3.]]]),
            ]
            with patch.object(runner.model, "forward", side_effect=[
                (torch.zeros(1, 2, 5), scores, None) for scores in predictions
            ]):
                commands = [runner(observations[0])["gripper_intent"] for _ in range(12)]

            self.assertEqual(commands[::2], ["open", "close", "hold", "open", "open", "open"])
            self.assertEqual(commands[::2], commands[1::2])
            self.assertEqual(runner.masked_hold_commands, 4)
            runner.reset()
            self.assertEqual(runner.masked_hold_commands, 0)

            with self.assertRaisesRegex(ValueError, "control periods"):
                runner.check_environment(adapter.statistics["coordinate_system"][-1], 0.2, {"test": True})

            batch = adapter.batch([0])
            observation = torch.from_numpy(batch["observation"])
            history = torch.from_numpy(batch["history"])
            mask = torch.from_numpy(batch["history_valid"])

            with torch.inference_mode():
                arm, _, _ = model(observation, history=history, history_valid=mask)
                history[~mask] = float("nan")
                same, _, _ = model(observation, history=history, history_valid=mask)
                torch.testing.assert_close(arm, same)

                history[:, -1, 0] += 5
                different, _, _ = model(observation, history=history, history_valid=mask)
                self.assertFalse(torch.allclose(arm, different))
