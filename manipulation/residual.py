"""Bounded local joint correction around a frozen ACT policy in simulation.

The residual sees deployable structured observations and wrist feedback. Exact
piece poses are used ONLY for the training reward and independent scoring.
Zero correction reproduces ACT commands; gripping always remains ACT's intent.
"""

import copy
import gzip
import json
import math
from pathlib import Path

import gymnasium as gym
import numpy as np

from manipulation.gripper import INTENTS
from manipulation.training_adapter import encode_observation
from manipulation.wrist_feedback import ENCODING, feedback_features
from robot_calibration.records import write_json


def residual_features(observation, base_action, statistics, correction):
    """One shared input encoding for PPO training and rollout inference."""
    # ACT owns its command clock. Keep the established residual input contract;
    # the residual receives ACT's resulting action and never chooses grip intent.
    residual_statistics = {key: value for key, value in statistics.items() if key != "intent_timing"}
    parts = [encode_observation(observation, residual_statistics)]
    if statistics['encoding'] != ENCODING:
        parts.append(feedback_features(observation['wrist_feedback'], observation['time_s']))
    parts.extend([np.asarray(base_action['arm_targets']) / math.pi,
                  np.eye(3)[INTENTS.index(base_action['gripper_intent'])],
                  correction.previous / math.radians(correction.config['max_offset_deg'])])
    return np.concatenate(parts).astype(np.float32)


def validate_config(config):
    """Keep deliberately small simulation-only correction/search bounds."""
    for key, ceiling in (('max_offset_deg', 2), ('max_offset_rate_deg_s', 30),
                         ('activation_xy_m', .04), ('activation_height_m', .03)):
        value = config[key]
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= ceiling:
            raise ValueError(f'{key} must be positive and at most {ceiling}')
    if type(config['action_repeat']) is not int or not 1 <= config['action_repeat'] <= 24:
        raise ValueError('action_repeat must be an integer in 1..24')


def eligible(observation, base_action, config):
    """Activate only while holding, near destination, with current wrist evidence."""
    feedback = observation.get('wrist_feedback')
    if feedback is None:
        return False
    feedback_features(feedback, observation['time_s'])
    error = feedback['destination_error_board_m']
    return (base_action['gripper_intent'] == 'hold' and feedback['position_valid']
            and np.linalg.norm(error[:2]) <= config['activation_xy_m']
            and -.002 <= error[2] <= config['activation_height_m'])


class BoundedCorrection:
    """Limit residual amplitude/rate outside the learned policy and reward.

    These are joint-space bounds, not a calibrated Cartesian clearance proof.
    Missing feedback, release or a zero residual immediately restores baseline
    commands. Simulator joint limits and contact termination still apply.
    """
    def __init__(self, config):
        validate_config(config)
        self.config = copy.deepcopy(config)
        self.previous = np.zeros(5)

    def apply(self, base_action, observation, residual, limits, dt_s):
        """Return a copied action; never alter the gripper command or ACT weights."""
        residual = np.asarray(residual, dtype=float)
        if (residual.shape != (5,) or not np.isfinite(residual).all()
                or np.any(np.abs(residual) > 1) or not math.isfinite(dt_s) or dt_s <= 0):
            raise ValueError('Residual needs five finite values in [-1,1] and a positive timestep')
        limits = np.asarray(limits, dtype=float)
        base = np.asarray(base_action['arm_targets'], dtype=float)
        if (limits.shape != (5, 2) or base.shape != (5,) or not np.isfinite(limits).all()
                or not np.isfinite(base).all() or np.any(limits[:, 1] <= limits[:, 0])
                or np.any(base < limits[:, 0]) or np.any(base > limits[:, 1])):
            raise ValueError('Base action must be inside finite joint limits')

        active = eligible(observation, base_action, self.config)
        if not active or not residual.any():
            self.previous[:] = 0
            return copy.deepcopy(base_action), False

        maximum = math.radians(self.config['max_offset_deg'])
        change = math.radians(self.config['max_offset_rate_deg_s']) * dt_s
        desired = residual * maximum
        lower = np.maximum(self.previous - change, limits[:, 0] - base)
        upper = np.minimum(self.previous + change, limits[:, 1] - base)
        if np.any(lower > upper):
            raise ValueError('Cannot satisfy residual slew bound and joint limits together')
        delta = np.clip(desired, lower, upper)
        corrected = base + delta
        self.previous = corrected - base
        return dict(arm_targets=corrected.tolist(), gripper_intent=base_action['gripper_intent']), True


class ResidualEnv(gym.Env):
    """Gymnasium adapter; ACT acts at every physics tick, PPO at a slower rate.

    env_factory(seed) creates one RolloutEnv from a TRAINING case. It must supply
    wrist feedback. No expert prefix, pose reset or scripted grasp is injected.
    Full-transfer outcomes are scored independently from shaped reward.
    """
    metadata = {'render_modes': []}

    def __init__(self, env_factory, base_policy, config, output=None):
        super().__init__()
        validate_config(config)
        if getattr(base_policy, "control_scope", "transfer") != "transfer":
            raise ValueError("Local ACT requires a staged residual adapter, not this full-transfer environment")
        self.factory, self.base = env_factory, base_policy
        self.config, self.output = copy.deepcopy(config), Path(output) if output else None
        self.action_space = gym.spaces.Box(-1., 1., (5,), np.float32)
        # Base structured input + wrist (once) + base joint targets/intent + prior delta.
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (1014,), np.float32)
        self.env = None
        self.episode = 0
        self.finished = True
        if self.output:
            self.output.mkdir(parents=True, exist_ok=False)

    def features(self):
        """Expose no reward, contact force, true piece pose or expert phase."""
        return residual_features(self.observation, self.base_action, self.base.statistics, self.correction)

    def reset(self, *, seed=None, options=None):
        """Start a fresh physics world and clear ACT chunks/residual history."""
        super().reset(seed=seed)
        self.close()
        self.env = self.factory(int(self.np_random.integers(0, 2**31)))
        self.observation = self.env.reset()
        self.base.reset()
        self.base.check_environment(self.env.coordinate_system, self.env.world.dt, self.env.controller_config)
        self.correction = BoundedCorrection(self.config)
        self.base_action = self.base(self.observation)
        self.active_ticks = 0
        self.finished = False
        return self.features(), {}

    def error(self):
        """Privileged distance for reward only; absent from the actor's inputs."""
        key = self.env.world.case['target_key']
        return math.dist(self.env.last['pieces'][key]['pos'], self.env.context['destination_xyz_m'])

    def finish(self, interrupted=False):
        """Record the physical outcome, including failed/interrupted episodes."""
        report = self.env.score()
        report['active_residual_ticks'] = self.active_ticks
        if interrupted:
            report['complete_transfer_success'] = False
            report['interrupted'] = True
        if self.output:
            stem = self.output / f'{self.episode:06d}'
            write_json(stem.with_suffix('.json'), report)
            with gzip.open(stem.with_suffix('.physical.json.gz'), 'wt') as stream:
                json.dump(self.env.evidence(), stream, allow_nan=False)
        self.episode += 1
        self.finished = True
        return report

    def step(self, residual):
        """Apply bounded corrections; never award success from reward alone."""
        if self.finished:
            raise RuntimeError('Reset before stepping a finished residual episode')
        reward = 0.
        for _ in range(self.config['action_repeat']):
            old_error = self.error()
            action, active = self.correction.apply(self.base_action, self.observation, residual,
                                                    self.env.limits, self.env.world.dt)
            self.observation, done, _ = self.env.step(action)
            # ACT history must contain the command actually applied to the arm.
            self.base.record_applied_action(action)
            self.active_ticks += int(active)
            if active:
                reward += 100 * (old_error - self.error()) - .001 * float(np.mean(np.square(residual)))

            if done:
                report = self.finish()
                reward += 10. if report['complete_transfer_success'] is True else -2.
                if self.env.reason == 'prohibited_contact':
                    reward -= 10.
                truncated = self.env.reason == 'time_limit'
                return self.features(), float(reward), not truncated, truncated, {'physical_report': report}

            self.base_action = self.base(self.observation)
        return self.features(), float(reward), False, False, {}

    def close(self):
        """Disconnect even if learning stops in the middle of a transfer."""
        if self.env is not None:
            try:
                if not self.finished:
                    self.finish(interrupted=True)
            finally:
                self.env.close()
                self.env = None


class ResidualRunner:
    """Apply the same bounded correction and action-repeat rule during evaluation."""
    def __init__(self, base_policy, residual_policy, config, limits, dt_s):
        if getattr(base_policy, "control_scope", "transfer") != "transfer":
            raise ValueError("Local ACT requires a staged residual adapter")
        self.base, self.policy = base_policy, residual_policy
        self.config, self.limits, self.dt_s = copy.deepcopy(config), limits, dt_s
        self.reset()

    def reset(self):
        self.base.reset()
        self.correction = BoundedCorrection(self.config)
        self.tick = 0
        self.residual = np.zeros(5)

    def __call__(self, observation):
        base = self.base(observation)
        if self.tick % self.config['action_repeat'] == 0:
            features = residual_features(observation, base, self.base.statistics, self.correction)
            self.residual, _ = self.policy.predict(features, deterministic=True)
        corrected, _ = self.correction.apply(base, observation, self.residual, self.limits, self.dt_s)
        self.base.record_applied_action(corrected)
        self.tick += 1
        return corrected
