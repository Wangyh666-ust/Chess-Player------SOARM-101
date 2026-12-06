"""Check padded losses, checkpoint inference and train/validation boundaries."""

import copy
import importlib.util
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

HAS_TORCH = importlib.util.find_spec("torch") is not None

if HAS_TORCH:
    import torch
    from manipulation.act_policy import ACTPolicy, PolicyRunner, imitation_loss
    from manipulation.train import sampling_weights, recovery_windows, train

from manipulation.dataset import EpisodeDataset, build_index
from manipulation.tests.test_pipeline import collection, label_goals
from manipulation.tests.test_training_adapter import structured_episode
from robot_calibration.records import read_json, write_json, sha256
from manipulation.episodes import JOINTS


@unittest.skipUnless(HAS_TORCH, "Install manipulation/requirements-training.txt")
class PolicyTests(unittest.TestCase):
    def test_transition_sampling_ignores_padding_and_keeps_targets(self):
        batch = {
            "gripper_intent": torch.tensor([[0, 0], [0, 1], [1, 1], [0, 2], [0, 0]]),
            "action_valid": torch.tensor([[True, True]] * 3 + [[True, False], [True, True]]),
            "history": torch.zeros(5, 1, 15),
        }
        batch["history"][:, -1, 11] = 1  # Previous command was open.
        batch["history"][:4, -1, 14] = 1  # Last row is an episode start.
        original = batch["gripper_intent"].clone()

        self.assertEqual(sampling_weights(batch, 5).tolist(), [1, 1, 5, 1, 5])
        self.assertEqual(sampling_weights(batch, 1).tolist(), [1] * 5)
        torch.testing.assert_close(batch["gripper_intent"], original)

        with self.assertRaises(ValueError):
            sampling_weights(batch, float("nan"))

    def test_recovery_sampling_marks_only_verified_expert_start_and_never_changes_targets(self):
        from manipulation.tests.test_temporal import make_takeover

        with tempfile.TemporaryDirectory() as directory:
            dataset = make_takeover(directory)
            mask = recovery_windows(dataset, .1)
            self.assertEqual(mask.tolist(), [True, False])
            labels = torch.tensor([[0, 0], [1, 1]])
            batch = dict(gripper_intent=labels, history=torch.zeros(2, 1, 15))
            batch['history'][:, -1, 11] = 1
            batch['history'][:, -1, 14] = 1
            original = labels.clone()

            self.assertEqual(sampling_weights(batch, 5, mask, 20).tolist(), [20, 5])
            self.assertEqual(sampling_weights(batch, 100, torch.ones(2, dtype=torch.bool), 20).tolist(), [20, 100])
            torch.testing.assert_close(labels, original)

            episode = next(iter(dataset.episodes.values()))
            episode['physical_outcome_verified'] = False
            self.assertEqual(recovery_windows(dataset, .1).tolist(), [False, False])
            with self.assertRaises(ValueError):
                recovery_windows(dataset, float('nan'))
            with self.assertRaises(ValueError):
                sampling_weights(batch, 5, torch.ones(2), 20)
            with self.assertRaises(ValueError):
                sampling_weights(batch, 5, recovery_weight=20)

    def test_recovery_sampling_starts_after_recorded_disturbance(self):
        from manipulation.tests.test_temporal import make_disturbance

        with tempfile.TemporaryDirectory() as directory:
            dataset = make_disturbance(directory)
            original = copy.deepcopy(dataset.episodes)
            self.assertEqual(recovery_windows(dataset, .1).tolist(), [True, False])
            self.assertEqual(dataset.episodes, original)

            dataset.episodes["takeover"]["physical_outcome_verified"] = False
            self.assertEqual(recovery_windows(dataset, .1).tolist(), [False, False])

    def test_mask_excludes_bad_padded_targets_and_gradients(self):
        torch.manual_seed(7)
        model = ACTPolicy(horizon=2, hidden_size=16, arm_bounds=[[-2, 3]] * 5)
        arm, logits, _ = model(torch.zeros(1, 989))
        targets = torch.zeros(1, 2, 5)
        targets[:, 1] = float("nan")
        batch = {
            "arm_targets": targets,
            "gripper_intent": torch.tensor([[1, 99]]),
            "action_valid": torch.tensor([[True, False]]),
        }
        arm.retain_grad()
        logits.retain_grad()
        loss, _, _, _ = imitation_loss(arm, logits, batch)
        loss.backward()

        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(float(arm.grad[:, 1].abs().sum()), 0)
        self.assertEqual(float(logits.grad[:, 1].abs().sum()), 0)

    def test_training_checkpoint_and_closed_loop_callable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "episodes"
            goals = Path(directory) / "goals.json"
            index_path = Path(directory) / "index.json"
            output = Path(directory) / "training"
            urdf = Path(directory) / "robot.urdf"
            urdf.write_text("<robot>" + "".join(
                f'<joint name="{name}"><limit lower="-1000" upper="1000"/></joint>'
                for name in JOINTS[:5]
            ) + "</robot>")
            episodes = [
                structured_episode("train", "game1", 0),
                structured_episode("val", "game2", 50),
                structured_episode("test", "game3", 100),
            ]
            controller = {
                "implementation": "frozen_runner_pressure_feedback_with_intent_open_ramp",
                "open_position_rad": .04, "close_limit_rad": -.08,
                "open_speed_rad_s": .05, "simulated_target_contact_force_N": .25,
            }

            for episode in episodes:
                episode["coordinate_system"] = "so101-urdf:" + sha256(urdf)
                episode["gripper_controller"] = controller

                for row in episode["samples"]:
                    row["observation_interval_s"] = [row["time_s"]] * 2
                    row["command_interval_s"] = [row["time_s"]] * 2

            episodes[1]["gripper_controller"] = dict(controller, open_position_rad=.1, close_limit_rad=-.1)
            episodes[2]["gripper_controller"] = {"unrelated_test_controller": True}

            collection(root, episodes)
            label_goals(root, goals)
            index = build_index(root, goals, assignments={
                "game1": "train", "game2": "validation", "game3": "test",
            }, horizon=2)
            write_json(index_path, index)
            result = train(root, index_path, output, epochs=2, batch_size=4,
                           hidden_size=16, robot_urdf=urdf, transition_weight=5)
            runner = PolicyRunner(output / "best.pt")
            dataset = EpisodeDataset(root, index, split="train")
            observation = dataset[0]["observation"]
            action = runner(observation)

            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["selection"], "validation")
            self.assertEqual(result["training_windows"], 5)
            self.assertEqual(result["transition_weight"], 5)
            self.assertEqual(result["emphasized_training_windows"], 1)
            self.assertEqual(result["split_groups"]["train"], ["game1"])
            runner.check_environment(episodes[0]["coordinate_system"], .1, episodes[1]["gripper_controller"])
            with self.assertRaisesRegex(ValueError, "controllers differ"):
                runner.check_environment(episodes[0]["coordinate_system"], .1,
                                         dict(controller, simulated_target_contact_force_N=.5))
            self.assertEqual(runner.statistics["state"]["mean"][0], 2)
            self.assertTrue(np.isfinite(action["arm_targets"]).all())
            self.assertEqual(len(action["arm_targets"]), 5)
            self.assertIn(action["gripper_intent"], ("open", "close", "hold"))
            metrics = read_json(output / "metrics.json")
            self.assertTrue(all("test" not in row for row in metrics))
            self.assertEqual(metrics[-1]["train"]["startup_windows"], 1)
            self.assertTrue(np.isfinite(metrics[-1]["train"]["startup_arm_rmse_deg"]))

            runner.reset()

            with patch.object(runner.model, "forward", wraps=runner.model.forward) as forward:
                first = runner(observation)
                runner(observation)
                self.assertEqual(forward.call_count, 1)
                runner(observation)
                self.assertEqual(forward.call_count, 2)

            runner.reset()
            self.assertEqual(first, runner(observation))
            runner.reset()
            changed = copy.deepcopy(observation)
            changed["state"][0] += 1
            self.assertNotEqual(action, runner(changed))

            with self.assertRaises(ValueError):
                runner.check_environment("different-robot", 0.1, controller)

            with self.assertRaises(FileExistsError):
                train(root, index_path, output, epochs=1, robot_urdf=urdf)



            absolute_output = Path(directory) / "absolute"
            absolute = train(root, index_path, absolute_output, epochs=1, batch_size=4,
                             hidden_size=16, robot_urdf=urdf, arm_head="absolute")
            absolute_runner = PolicyRunner(absolute_output / "last.pt")
            self.assertFalse(absolute_runner.model.relative_arm)
            self.assertEqual(absolute["arm_parameterization"], "absolute_joint_targets")
            self.assertTrue(np.isfinite(absolute_runner(observation)["arm_targets"]).all())

            # Reusing weights must also reuse normalization, and epoch zero must
            # reproduce the parent's predictions before the new optimizer runs.
            fine_output = Path(directory) / "fine-tuning"
            parent = output / "last.pt"
            fine = train(
                root, index_path, fine_output, epochs=1, batch_size=4,
                hidden_size=16, robot_urdf=urdf, initialize_from=parent,
            )
            self.assertEqual(fine["initialize_from_sha256"], sha256(parent))
            self.assertEqual(read_json(fine_output / "normalization.json"),
                             read_json(output / "normalization.json"))
            self.assertEqual(read_json(fine_output / "metrics.json")[0]["train"],
                             metrics[-1]["train"])

            with self.assertRaisesRegex(ValueError, "contract differs"):
                train(root, index_path, Path(directory) / "incompatible", epochs=1,
                      hidden_size=32, robot_urdf=urdf, initialize_from=parent)

            from manipulation.wrist_feedback import CONTRACT, relative_feedback
            wrist_root = Path(directory) / "wrist-episodes"
            wrist_goals = Path(directory) / "wrist-goals.json"
            wrist_index = Path(directory) / "wrist-index.json"

            for episode in episodes:
                episode["feedback_contract"] = CONTRACT
                for row in episode["samples"]:
                    row["wrist_feedback"] = relative_feedback(
                        None, row["time_s"], np.eye(4), episode["task_context"]
                    )

            collection(wrist_root, episodes)
            label_goals(wrist_root, wrist_goals)
            index = build_index(wrist_root, wrist_goals, assignments={
                "game1": "train", "game2": "validation", "game3": "test",
            }, horizon=2)
            write_json(wrist_index, index)
            wrist_output = Path(directory) / "wrist-training"
            migrated = train(wrist_root, wrist_index, wrist_output, epochs=1,
                             batch_size=4, hidden_size=16, robot_urdf=urdf, initialize_from=parent)
            self.assertIn("input_migration", migrated)
            self.assertAlmostEqual(read_json(wrist_output / "metrics.json")[0]["train"]["loss"],
                                   metrics[-1]["train"]["loss"], places=5)
            wrist_runner = PolicyRunner(wrist_output / "last.pt")
            wrist_observation = EpisodeDataset(wrist_root, index, split="train")[0]["observation"]
            self.assertEqual(wrist_runner.model.observation_size, 1001)
            self.assertTrue(np.isfinite(wrist_runner(wrist_observation)["arm_targets"]).all())

            with self.assertRaisesRegex(ValueError, "explicit feedback"):
                wrist_runner.reset()
                wrist_runner(observation)

            # The optional clock must survive training, saving, inference and fine-tuning.
            for timed_root, timed_index, obs, width in (
                (root, index_path, observation, 990),
                (wrist_root, wrist_index, wrist_observation, 1002),
            ):
                timed_output = Path(directory) / f"timed-{width}"
                train(timed_root, timed_index, timed_output, epochs=1, batch_size=4,
                      hidden_size=16, robot_urdf=urdf, intent_timing=True, save_snapshots=True)
                self.assertEqual(sorted(p.name for p in (timed_output / "snapshots").iterdir()),
                                 ["epoch_0000.pt", "epoch_0001.pt"])
                snapshot_runner = PolicyRunner(timed_output / "snapshots/epoch_0001.pt")
                timed_runner = PolicyRunner(timed_output / "last.pt")
                self.assertEqual(timed_runner(obs), snapshot_runner(obs))
                timed_runner.reset()
                self.assertEqual(timed_runner.model.observation_size, width)
                self.assertTrue(np.isfinite(timed_runner(obs)["arm_targets"]).all())
                train(timed_root, timed_index, Path(directory) / f"timed-fine-{width}",
                      epochs=1, batch_size=4, hidden_size=16, robot_urdf=urdf,
                      initialize_from=timed_output / "last.pt", intent_timing=True)

    def test_relative_head_uses_current_state_and_learns_bounded_offsets(self):
        """Different state/action normalizations must still decode a zero offset to hold."""

        model = ACTPolicy(
            horizon=2, hidden_size=16, arm_bounds=[[-2, 3]] * 5,
            state_to_action=[[2] * 5, [0.5] * 5], dropout=0,
        )
        observation = torch.zeros(1, 989)
        observation[:, :5] = 0.25
        arm, _, _ = model(observation)
        torch.testing.assert_close(arm, torch.ones_like(arm))
        arm.sum().backward()
        self.assertGreater(float(model.arm_head.weight.grad.abs().sum()), 0)

        with torch.no_grad():
            model.arm_head.bias.fill_(100)

        upper, _, _ = model(observation)
        torch.testing.assert_close(upper, torch.full_like(upper, 3))

        with torch.no_grad():
            model.arm_head.bias.fill_(-100)

        lower, _, _ = model(observation)
        torch.testing.assert_close(lower, torch.full_like(lower, -2))

    def test_bounded_head_handles_extreme_inputs(self):
        model = ACTPolicy(horizon=2, hidden_size=16, arm_bounds=[[-2, 3]] * 5)
        arm, _, _ = model(torch.full((2, 989), 1e4))
        self.assertTrue(torch.all(arm >= -2))
        self.assertTrue(torch.all(arm <= 3))

    def test_cvae_masks_padding_and_trains_posterior(self):
        model = ACTPolicy(
            horizon=3, hidden_size=16, arm_bounds=[[-2, 3]] * 5,
            dropout=0, latent_size=4,
        )
        inputs = torch.randn(2, 989)
        targets = {
            "arm_targets": torch.randn(2, 3, 5),
            "gripper_intent": torch.tensor([[0, 1, 2], [1, 2, 0]]),
            "action_valid": torch.tensor([[True, True, False], [True, False, False]]),
        }
        dirty = copy.deepcopy(targets)
        dirty["arm_targets"][~targets["action_valid"]] = float("nan")
        dirty["gripper_intent"][~targets["action_valid"]] = 99

        torch.manual_seed(10)
        clean = model(inputs, targets)
        torch.manual_seed(10)
        padded = model(inputs, dirty)

        torch.testing.assert_close(clean[0], padded[0])
        torch.testing.assert_close(clean[2][0], padded[2][0])
        loss, _, _, kl = imitation_loss(padded[0], padded[1], dirty, posterior=padded[2])
        loss.backward()
        self.assertGreater(float(kl.detach()), 0)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(model.posterior_parameters.weight.grad.abs().sum()), 0)

        model.eval()
        arm1, logits1, posterior = model(inputs)
        arm2, logits2, _ = model(inputs)
        self.assertIsNone(posterior)
        torch.testing.assert_close(arm1, arm2)
        torch.testing.assert_close(logits1, logits2)

    def test_old_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "old.pt"
            for version in (1, 2, 3):
                torch.save({"schema_version": version}, checkpoint)

                with self.assertRaisesRegex(ValueError, "ACT checkpoint"):
                    PolicyRunner(checkpoint)
