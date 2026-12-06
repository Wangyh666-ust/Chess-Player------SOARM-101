"""Camera-only release permission, stationary veto and causal policy bookkeeping."""

from collections import deque
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from manipulation.release_readiness import ReleaseReadiness
from manipulation.staged import StagedController
from manipulation.tests.test_staged import Actor, Routes
from manipulation.wrist_feedback import camera_measurement, relative_feedback
from robot_calibration.records import read_json


def config():
    return read_json(Path(__file__).parents[1] / 'configs/release_readiness.json')


def observation(now, captured=None, error=(0., 0., 0.), tilt=0., confidence=.9):
    context = dict(robot_from_board=np.eye(4).tolist(), destination_xyz_m=[0., 0., 0.])
    pose = np.eye(4)
    pose[:3, 3] = error
    pose[:3, :3] = Rotation.from_euler('y', tilt, degrees=True).as_matrix()
    packet = camera_measurement(pose, np.eye(4), now if captured is None else captured,
                                now, confidence, orientation_known=True)
    feedback = relative_feedback(packet, now, np.eye(4), context)
    return dict(time_s=now, state=[.1] * 5 + [.7], wrist_feedback=feedback, task_context=context)


class GateActor(Actor):
    def defer_release(self, targets):
        self.applied = dict(arm_targets=list(targets), gripper_intent='hold')


class ReadinessTests(unittest.TestCase):
    def test_requires_distinct_post_hold_frames_and_valid_dwell(self):
        gate = ReleaseReadiness(config())
        gate.start(1.)
        self.assertFalse(gate.ready(observation(1., .95)))
        self.assertFalse(gate.ready(observation(1.1, 1.)))
        self.assertFalse(gate.ready(observation(1.15, 1.)))
        self.assertEqual(len(gate.samples), 1)
        self.assertFalse(gate.ready(observation(1.2, 1.1)))
        self.assertTrue(gate.ready(observation(1.3, 1.2)))
        gate.reset()
        self.assertIsNone(gate.started_at)
        self.assertFalse(gate.audit)

    def test_bad_pose_clears_dwell_and_never_uses_truth(self):
        cases = [dict(error=(.004, 0, 0)), dict(error=(0, 0, .003)),
                 dict(tilt=11), dict(confidence=.7), dict(captured=.7)]
        for change in cases:
            with self.subTest(change=change):
                gate = ReleaseReadiness(config())
                gate.start(0.)
                gate.ready(observation(.8))
                row = observation(1., **change)
                # Deliberately conflicting private data must have no effect.
                row.update(support_N=100., pieces={'piece': 'perfectly placed'})
                self.assertFalse(gate.ready(row))
                self.assertFalse(gate.samples)

        gate = ReleaseReadiness(config())
        gate.start(0.)
        for now, x in ((0., -.0025), (.1, 0.), (.2, .0025)):
            self.assertFalse(gate.ready(observation(now, error=(x, 0, 0))))
        self.assertEqual(gate.audit[-1]['reason'], 'moving_or_noisy')
        with self.assertRaises(ValueError):
            ReleaseReadiness(dict(config(), samples=1))
        with self.assertRaises(ValueError):
            gate.ready(observation(.1, captured=.2))

    def controller(self, gate_config=None):
        bounds = read_json(Path(__file__).parents[1] / 'configs/staged.json')
        controller = StagedController(GateActor('grasp'), GateActor('place'), Routes(),
                                      .1, .7, [[-2, 2]] * 5, bounds, .2,
                                      release_readiness=gate_config or config())
        controller._enter('place', observation(0.))
        return controller

    def test_veto_holds_pose_and_both_actor_clocks_until_permission(self):
        controller = self.controller()
        for tick in range(7):
            row = observation(tick * .1)
            row['state'][:5] = [.1 + tick * .01] * 5
            action = controller(row)
            self.assertEqual(action['arm_targets'], [.1] * 5)
            self.assertEqual(action['gripper_intent'], 'open' if tick == 6 else 'hold')
            self.assertEqual([a.tick for a in controller.actors.values()], [controller.tick] * 2)
        self.assertEqual(controller.stage, 'release')
        self.assertEqual(controller.actors['place'].calls, 1)
        self.assertEqual(controller.ownership[:6], ['release_wait'] * 6)

    def test_timeout_keeps_grasp_closed_and_reset_clears_wait(self):
        controller = self.controller(dict(config(), timeout_s=.5))
        actions = []
        for tick in range(10):
            action = controller(observation(tick * .1, error=(0, 0, .015)))
            if action is None:
                break
            actions.append(action)
        self.assertEqual(controller.failure, 'release_readiness_timeout')
        self.assertTrue(all(a['gripper_intent'] == 'hold' for a in actions))
        controller.reset()
        self.assertIsNone(controller.release_wait_targets)
        self.assertIsNone(controller.release_gate.started_at)

    def test_real_runner_veto_restores_timer_history_and_clears_chunk(self):
        from manipulation.act_policy import PolicyRunner
        from manipulation.tests.test_temporal import make_dataset
        from manipulation.training_adapter import TrainingAdapter

        with tempfile.TemporaryDirectory() as directory:
            adapter = TrainingAdapter.fit(make_dataset(directory), history_size=3)
            runner = PolicyRunner.__new__(PolicyRunner)
            runner.model = SimpleNamespace(history_size=3)
            runner.sample_stride = 2
            runner.statistics = adapter.statistics
            runner.reset()
            row = dict(state=[0.] * 6)
            for _ in range(4):
                runner.observe_action(row, dict(arm_targets=[0.] * 5, gripper_intent='hold'))
            runner.pending = deque([([0.] * 5, np.array([10., 0., 0.]))] * 2)
            self.assertEqual(runner(row)['gripper_intent'], 'open')
            runner.defer_release([.25] * 5)
            self.assertEqual(runner.tick, 5)
            self.assertEqual(runner.intent_started_tick, 0)
            self.assertEqual(runner.history_action['gripper_intent'], 'hold')
            self.assertEqual(runner.active_action['arm_targets'], [.25] * 5)
            self.assertFalse(runner.pending)
            with self.assertRaises(ValueError):
                runner.defer_release([0.] * 5)


if __name__ == '__main__':
    unittest.main()
