"""Residual limits, zero-baseline equivalence and the optional Gym/PPO interface."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from manipulation.observations import task_context
from manipulation.wrist_feedback import relative_feedback
from robot_calibration.records import read_json

HAS_RL = importlib.util.find_spec('gymnasium') is not None and importlib.util.find_spec('stable_baselines3') is not None
if HAS_RL:
    from manipulation.residual import BoundedCorrection, ResidualEnv, ResidualRunner


def observation(now=0.):
    board = [0] * 64
    board[12] = 1
    context = task_context(board, np.eye(4), [.025] * 2, 'e2', 'e3')
    pose = np.eye(4)
    pose[:3, 3] = np.asarray(context['destination_xyz_m']) + [.001, 0, .005]
    packet = dict(robot_from_piece=pose.tolist(), captured_at_s=now, available_at_s=now,
                  confidence=1., yaw_known=True, source='synthetic_wrist_proxy')
    return dict(state=[0.] * 6, goal=[12, 20], goal_known=True, task_context=context,
                time_s=now, wrist_feedback=relative_feedback(packet, now, np.eye(4), context))


class BasePolicy:
    statistics = dict(encoding='structured_989_v1', state=dict(mean=[0.] * 6, std=[1.] * 6))
    def reset(self):
        self.active_action = None

    def record_applied_action(self, action):
        self.active_action = action

    def check_environment(self, *args):
        pass

    def __call__(self, obs):
        return dict(arm_targets=[0.] * 5, gripper_intent='hold')


class FakePhysics:
    """Deterministic interface fixture, not evidence of physical performance."""
    def __init__(self):
        self.world = SimpleNamespace(dt=.01, case=dict(target_key='piece'))
        self.coordinate_system, self.controller_config = 'fixture', {}
        self.limits = [[-1, 1]] * 5

    def reset(self):
        self.tick = 0
        self.context = observation()['task_context']
        self.last = dict(pieces=dict(piece=dict(pos=self.context['destination_xyz_m'])), phase='policy')
        return observation()

    def step(self, action):
        self.tick += 1
        self.done = self.tick >= 8
        self.reason = 'time_limit' if self.done else None
        return observation(self.tick * .01), self.done, {}

    def score(self):
        return dict(complete_transfer_success=False)

    def close(self):
        pass


@unittest.skipUnless(HAS_RL, 'Install manipulation/requirements-rl.txt')
class ResidualTests(unittest.TestCase):
    def setUp(self):
        self.config = read_json(Path(__file__).parents[1] / 'configs/residual.json')
        self.base = dict(arm_targets=[0.] * 5, gripper_intent='hold')
        self.limits = [[-1, 1]] * 5

    def test_timed_act_retains_residual_feature_contract(self):
        from manipulation.residual import residual_features
        from manipulation.training_adapter import INTENT_TIMING

        correction = BoundedCorrection(self.config)
        stats = BasePolicy.statistics
        plain = residual_features(observation(), self.base, stats, correction)
        timed = residual_features(observation(), self.base, dict(stats, intent_timing=INTENT_TIMING), correction)
        self.assertEqual(timed.shape, (1014,))
        np.testing.assert_array_equal(plain, timed)

    def test_bounds_zero_and_missing_feedback(self):
        correction = BoundedCorrection(self.config)
        obs = observation()
        changed, active = correction.apply(self.base, obs, [1] * 5, self.limits, .01)
        self.assertTrue(active)
        self.assertLessEqual(max(changed['arm_targets']), np.radians(.05) + 1e-10)
        self.assertEqual(changed['gripper_intent'], 'hold')
        for _ in range(100):
            changed, _ = correction.apply(self.base, obs, [1] * 5, self.limits, .01)
        self.assertLessEqual(max(changed['arm_targets']), np.radians(.5) + 1e-10)
        with self.assertRaisesRegex(ValueError, 'slew bound'):
            correction.apply(dict(self.base, arm_targets=[1.] * 5), obs, [1] * 5, self.limits, .01)
        self.assertEqual(correction.apply(self.base, obs, [0] * 5, self.limits, .01)[0], self.base)
        self.assertEqual(correction.apply(self.base, {}, [1] * 5, self.limits, .01)[0], self.base)
        opening = dict(self.base, gripper_intent='open')
        self.assertEqual(correction.apply(opening, obs, [1] * 5, self.limits, .01)[0], opening)
        with self.assertRaises(ValueError):
            correction.apply(self.base, obs, [float('nan')] * 5, self.limits, .01)

    def test_gym_contract_ppo_update_and_inference_share_zero_behavior(self):
        from stable_baselines3.common.env_checker import check_env
        from stable_baselines3 import PPO
        env = ResidualEnv(lambda seed: FakePhysics(), BasePolicy(), self.config)
        try:
            check_env(env)
            model = PPO('MlpPolicy', env, n_steps=8, batch_size=8, n_epochs=1, device='cpu')
            model.learn(total_timesteps=8)
            actor = SimpleNamespace(predict=lambda *args, **kw: (np.zeros(5), None))
            runner = ResidualRunner(BasePolicy(), actor, self.config, self.limits, .01)
            for _ in range(9):
                self.assertEqual(runner(observation()), self.base)
        finally:
            env.close()
