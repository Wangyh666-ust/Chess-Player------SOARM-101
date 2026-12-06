"""Placement progress is causal, explicit and identical during training and use."""

import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from manipulation.gripper import ACTION_TYPE, INTENTS
from manipulation.tests.test_wrist_history import HAS_TORCH, wrist_dataset
from manipulation.tests.test_wrist_tilt import add_tilt
from manipulation.training_adapter import TrainingAdapter, HANDOFF_PROGRESS, encode_observation

if HAS_TORCH:
    import torch
    from manipulation.act_policy import ACTPolicy, PolicyRunner


def placement_dataset(directory):
    """Two planner-prefix ticks, then measured correction and first opening."""

    dataset = wrist_dataset(directory)
    episode = add_tilt(dataset)
    episode.update(segment_kind="simulated_expert_takeover", physical_outcome_verified=True,
                   command_stride=2, provenance=dict(planner_lowering=True,
                                                     takeover=dict(takeover_step=2)))

    for index, row in enumerate(episode["samples"]):
        row.update(phase="open" if index == 4 else "support", gripper_intent="open" if index == 4 else "hold")

        if index < 2:
            row.update(eligible=False, exclusion_reasons=["policy_prefix"])

    dataset.windows = [window for window in dataset.windows if window["start"] >= 2]
    dataset.index.update(control_scope="place", release_handoff=True, windows=dataset.windows)
    return dataset, episode


class HandoffProgressTests(unittest.TestCase):
    def adapter(self, dataset):
        return TrainingAdapter.fit(dataset, 3, intent_timing=True, wrist_history=True,
                                   wrist_tilt=True, handoff_progress=True)

    def test_measured_progress_without_target_or_future_leakage(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset, episode = placement_dataset(directory)
            adapter = self.adapter(dataset)
            first, last = adapter[0], adapter[1]
            self.assertEqual(first["observation"].shape, (1012,))
            np.testing.assert_array_equal(first["observation"][-6:], np.zeros(6))
            expected = (np.array(episode["samples"][4]["state"][:5])
                        - episode["samples"][2]["state"][:5]) / HANDOFF_PROGRESS["joint_scale_rad"]
            np.testing.assert_allclose(last["observation"][-6:], np.r_[.2, expected], rtol=1e-6)

            episode["samples"][2]["action"] = [999.] * 5
            episode["samples"][4]["state"] = [999.] * 6
            np.testing.assert_array_equal(first["observation"], adapter[0]["observation"])
            np.testing.assert_array_equal(first["history"], adapter[0]["history"])

            observation = dict(dataset[0]["observation"], intent_elapsed_s=0,
                               placement_elapsed_s=-1, placement_start_joints=[0.] * 5)
            with self.assertRaisesRegex(ValueError, "Placement progress"):
                encode_observation(observation, adapter.statistics)

    def test_missing_wrong_or_interrupted_handoff_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset, episode = placement_dataset(directory)
            episode["provenance"]["planner_lowering"] = False
            with self.assertRaisesRegex(ValueError, "post-lowering"):
                self.adapter(dataset)

            episode["provenance"]["planner_lowering"] = True
            episode["samples"][3].update(eligible=False, exclusion_reasons=["operator_intervention"])
            with self.assertRaisesRegex(ValueError, "same causal run"):
                self.adapter(dataset)

    @unittest.skipUnless(HAS_TORCH, "Install manipulation/requirements-training.txt")
    def test_zero_migration_live_parity_and_reset(self):
        torch.set_num_threads(1)

        with tempfile.TemporaryDirectory() as directory:
            dataset, episode = placement_dataset(directory)
            old_adapter = TrainingAdapter.fit(dataset, 3, intent_timing=True, wrist_history=True, wrist_tilt=True)
            adapter = TrainingAdapter(dataset, dict(old_adapter.statistics, handoff_progress=HANDOFF_PROGRESS), 3)
            config = dict(horizon=2, hidden_size=16, arm_bounds=[[-2, 3]] * 5,
                          history_size=3, history_features=31, dropout=0, observation_size=1006)
            old = ACTPolicy(**config).eval()
            new_config = dict(config, observation_size=1012)
            new = ACTPolicy(**new_config).eval()
            weights = copy.deepcopy(old.state_dict())
            weights["context_projection.weight"] = torch.nn.functional.pad(weights["context_projection.weight"], (0, 6))
            new.load_state_dict(weights)

            def predict(model, example):
                return model(torch.tensor(example["observation"])[None],
                             history=torch.tensor(example["history"])[None],
                             history_valid=torch.tensor(example["history_valid"])[None])

            with torch.inference_mode():
                for a, b in zip(predict(old, old_adapter[1])[:2], predict(new, adapter[1])[:2]):
                    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)

            payload = dict(schema_version=9, architecture="structured_act_temporal_v2",
                           control_scope="place", release_handoff=True, action_type=ACTION_TYPE,
                           intent_classes=list(INTENTS), model_config=new_config, model_state=new.state_dict(),
                           statistics=adapter.statistics, sample_stride=2, control_dt_s=.2,
                           gripper_controller={"test": True}, n_action_steps=1)
            path = Path(directory)/"policy.pt"
            torch.save(payload, path)

            for example_index, tick in enumerate((2, 4)):
                runner = PolicyRunner(path)
                with self.assertRaisesRegex(ValueError, "explicit placement handoff"):
                    runner(dataset[example_index]["observation"])

                for index, row in enumerate(episode["samples"][:tick]):
                    if index == 2:
                        runner.begin_placement(row)
                    runner.observe_action(dict(row, task_context=episode["task_context"]),
                                          dict(arm_targets=row["action"], gripper_intent=row["gripper_intent"]))
                if tick == 2:
                    runner.begin_placement(episode["samples"][2])

                with self.assertRaisesRegex(ValueError, "one finite measured handoff"):
                    runner.begin_placement(episode["samples"][2])

                observation = dict(dataset[example_index]["observation"], placement_elapsed_s=999,
                                   placement_start_joints=[999.] * 5)
                with patch.object(runner.model, "forward", wraps=runner.model.forward) as forward:
                    runner(observation)
                    np.testing.assert_allclose(forward.call_args.args[0][0].numpy(), adapter[example_index]["observation"], atol=1e-7)
                    np.testing.assert_array_equal(forward.call_args.kwargs["history"][0].numpy(), adapter[example_index]["history"])

                runner.reset()
                with self.assertRaisesRegex(ValueError, "explicit placement handoff"):
                    runner(observation)

            payload["schema_version"] = 8
            torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, "contract disagree"):
                PolicyRunner(path)


if __name__ == "__main__":
    unittest.main()
