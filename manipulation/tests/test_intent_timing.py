"""Check causal intent timing, resets and matching offline/rollout inputs."""

import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
HAS_TORCH = importlib.util.find_spec("torch") is not None

if HAS_TORCH:
    import torch
    from manipulation.act_policy import ACTPolicy, PolicyRunner
from manipulation.gripper import ACTION_TYPE, INTENTS
from manipulation.tests.test_temporal import make_dataset, make_takeover
from manipulation.training_adapter import (
    INTENT_TIMING, TrainingAdapter, encode_observation, intent_elapsed_times,
)


class IntentTimingTests(unittest.TestCase):
    def test_timer_cannot_see_current_or_future_intents(self):
        rows = [dict(time_s=i * .1, gripper_intent=intent) for i, intent in enumerate(
            ("open", "open", "close", "close", "hold", "open")
        )]
        elapsed = list(intent_elapsed_times(rows, 0, len(rows)))
        np.testing.assert_allclose(elapsed, [0, .1, .2, .1, .2, .1])

        changed = copy.deepcopy(rows)
        for row in changed[2:]:
            row["gripper_intent"] = "hold"

        np.testing.assert_allclose(list(intent_elapsed_times(changed, 0, len(rows)))[:3], elapsed[:3])

    def test_adapter_resets_after_gaps_and_retains_verified_policy_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = make_dataset(directory, excluded=True)
            adapter = TrainingAdapter.fit(dataset, intent_timing=True)
            self.assertEqual(adapter[0]["observation"].shape, (990,))
            np.testing.assert_allclose([adapter[i]["observation"][-1] for i in range(3)], [0, 0, .04])

            takeover = Path(directory) / "prefix"
            takeover.mkdir()
            dataset = make_takeover(takeover)
            adapter = TrainingAdapter.fit(dataset, intent_timing=True)
            self.assertAlmostEqual(adapter[0]["observation"][-1], .2 / 5)

            obs = dict(dataset[0]["observation"], intent_elapsed_s=1000)
            self.assertEqual(encode_observation(obs, adapter.statistics)[-1], 12)
            for invalid in (-1, float("nan")):
                with self.assertRaises(ValueError):
                    encode_observation(dict(obs, intent_elapsed_s=invalid), adapter.statistics)

    @unittest.skipUnless(HAS_TORCH, "Install manipulation/requirements-training.txt")
    def test_runner_clock_matches_recordings_at_changes_and_held_ticks(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = make_dataset(directory)
            adapter = TrainingAdapter.fit(dataset, history_size=3, intent_timing=True)
            config = dict(horizon=2, hidden_size=16, arm_bounds=[[-2, 3]] * 5,
                          history_size=3, dropout=0, observation_size=990)
            model = ACTPolicy(**config)
            payload = dict(
                schema_version=6, architecture="structured_act_temporal_v2",
                action_type=ACTION_TYPE, intent_classes=list(INTENTS),
                model_config=config, model_state=model.state_dict(), statistics=adapter.statistics,
                sample_stride=2, control_dt_s=.2, gripper_controller={"test": True}, n_action_steps=1,
            )
            path = Path(directory) / "policy.pt"
            torch.save(payload, path)
            runner = PolicyRunner(path)
            observation = dict(dataset[0]["observation"], intent_elapsed_s=999)
            intents = ("open", "open", "close", "close", "hold", "open")
            for action_steps in (1, 2):
                runner.reset()
                runner.n_action_steps = action_steps
                seen = []

                def predict(features, **kwargs):
                    first = len(seen) * action_steps
                    seen.append(float(features[0, -1]))
                    logits = torch.full((1, 2, 3), -10.)

                    for offset in range(action_steps):
                        logits[:, offset, INTENTS.index(intents[first + offset])] = 10

                    return torch.zeros(1, 2, 5), logits, None

                with patch.object(runner.model, "forward", side_effect=predict):
                    actions = [runner(observation) for _ in range(12)]

                rows = [dict(time_s=i * .1, gripper_intent=action["gripper_intent"])
                        for i, action in enumerate(actions)]
                expected = np.asarray(list(intent_elapsed_times(rows, 0, 12)))[::2 * action_steps] / 5
                np.testing.assert_allclose(seen, expected, atol=1e-7)

            runner.reset()
            with patch.object(runner.model, "forward", wraps=runner.model.forward) as forward:
                runner(observation)
                self.assertEqual(float(forward.call_args.args[0][0, -1]), 0)

            # Old schemas cannot silently accept a new feature contract.
            payload["schema_version"] = 4
            torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, "contract disagree"):
                PolicyRunner(path)

            payload["schema_version"] = 6
            payload["statistics"]["intent_timing"] = dict(INTENT_TIMING, scale_s=1)
            torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, "timing contract"):
                PolicyRunner(path)
