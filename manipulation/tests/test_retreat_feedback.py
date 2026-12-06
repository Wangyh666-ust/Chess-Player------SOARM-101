"""Stationary camera fusion must preserve freshness and actor observations."""
import copy
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from manipulation.retreat_feedback import RetreatObservations, mean_pose
from manipulation.tests import test_staged
from manipulation.wrist_feedback import camera_measurement, relative_feedback


def observation(now, captured, x=0., angle=0., state=None):
    context = dict(robot_from_board=np.eye(4).tolist(), destination_xyz_m=[0., 0., 0.])
    pose = np.eye(4)
    pose[:3, 3] = [x, 0., .02]
    pose[:3, :3] = Rotation.from_euler('z', angle, degrees=True).as_matrix()
    packet = camera_measurement(pose, np.eye(4), captured, captured + .08, .9,
                                yaw_known=True, orientation_known=True)
    feedback = relative_feedback(packet, now, np.eye(4), context)
    return dict(time_s=now, state=state or [0.] * 5 + [.7],
                wrist_feedback=feedback, task_context=context)


class RetreatFeedbackTests(unittest.TestCase):
    def retry_controller(self, failures, enabled=True):
        controller = test_staged.StagedTests().controller(
            fuse_retreat_wrist=True, reacquire_retreat_wrist=enabled)
        controller.config['stage_timeout_s'] = 10
        calls = []

        class FailingRoutes(test_staged.Routes):
            def __call__(self, stage, obs):
                calls.append(copy.deepcopy(obs))
                if len(calls) <= len(failures):
                    raise failures[len(calls) - 1]
                return super().__call__(stage, obs)

        controller.planner = FailingRoutes()
        controller.release_targets = np.zeros(5)
        controller._enter('release', observation(.1, 0.))
        return controller, calls

    def test_retry_limit_new_pairs_and_stationary_hold(self):
        for failures in (1, 3):
            controller, calls = self.retry_controller(
                [RuntimeError('empty_return_no_plan: clearance') for _ in range(failures)])
            actor_inputs = []
            for actor in controller.actors.values():
                actor.observe_action = lambda obs, action: actor_inputs.append(copy.deepcopy(obs))
            for tick in range(40):
                now = round(.1 + tick * .1, 6)
                action = controller(observation(now, round(now - .1, 6)))
                if action is None or controller.route is not None:
                    break
                self.assertEqual(action, dict(arm_targets=[0.] * 5, gripper_intent='open'))
            self.assertEqual(len(calls), min(failures + 1, 3))
            frames = [s['captured_at_s'] for call in calls for s in call['retreat_wrist_samples']]
            self.assertEqual(len(frames), len(set(frames)))
            self.assertTrue(all('retreat_wrist_samples' not in obs for obs in actor_inputs))
            self.assertLessEqual(calls[-1]['time_s'] - controller.retreat_window.started_at, 2.)
            self.assertEqual(bool(controller.failure), failures == 3)

    def test_retry_keeps_original_deadline_and_does_not_reuse_frames(self):
        controller, calls = self.retry_controller([RuntimeError('empty_return_no_plan: clearance')])
        for tick in range(40):
            now = round(.1 + tick * .1, 6)
            captured = calls[0]['wrist_feedback']['captured_at_s'] if calls else round(now - .1, 6)
            action = controller(observation(now, captured))
            if action is None:
                break
        self.assertEqual(len(calls), 1)
        self.assertIn('timeout', controller.failure)
        self.assertLessEqual(now - controller.retreat_window.started_at, 2.1 + 1e-8)

    def test_disabled_and_unrelated_failures_stop_without_retry(self):
        for enabled, error in [(False, RuntimeError('empty_return_no_plan: clearance')),
                               (True, RuntimeError('other failure')),
                               (True, ValueError('bounded contact estimate'))]:
            controller, calls = self.retry_controller([error], enabled)
            for tick in range(20):
                now = round(.1 + tick * .1, 6)
                if controller(observation(now, round(now - .1, 6))) is None:
                    break
            self.assertEqual(len(calls), 1)
            self.assertEqual(controller.retreat_retries, [])
            self.assertIn(str(error), controller.failure)
        with self.assertRaises(ValueError):
            test_staged.StagedTests().controller(reacquire_retreat_wrist=True)

    def test_distinct_fresh_frames_and_quaternion_sign(self):
        window = RetreatObservations()
        self.assertFalse(window.observe(observation(1., .9)))
        first = observation(1.1, 1., x=-.001, angle=179)
        self.assertFalse(window.observe(first))
        self.assertFalse(window.observe(observation(1.15, 1., x=-.001, angle=179)))
        second = observation(1.2, 1.1, x=.001, angle=-179)
        second['wrist_feedback']['piece_quaternion_robot_xyzw'] = (
            -np.array(second['wrist_feedback']['piece_quaternion_robot_xyzw'])).tolist()
        self.assertTrue(window.observe(second))
        position, quaternion = mean_pose(window.samples, 1.2, second['task_context'])
        np.testing.assert_allclose(position, [0., 0., .02], atol=1e-12)
        self.assertAlmostEqual(Rotation.from_quat(quaternion).magnitude(), np.pi)
        self.assertEqual([s['captured_at_s'] for s in window.samples], [1., 1.1])
        with self.assertRaises(ValueError):
            mean_pose(window.samples, 1.3, second['task_context'])

    def test_movement_and_disagreement_restart_collection(self):
        window = RetreatObservations()
        window.observe(observation(1., .9))
        window.observe(observation(1.1, 1.))
        moved = [0.02] * 5 + [.7]
        self.assertFalse(window.observe(observation(1.2, 1.1, state=moved)))
        self.assertEqual(window.samples, [])
        window.observe(observation(1.3, 1.2, state=moved))
        self.assertFalse(window.observe(observation(1.4, 1.3, x=.02, state=moved)))
        self.assertEqual(len(window.samples), 1)
        self.assertFalse(window.audit[-1]['accepted'])

    def test_invalid_feedback_and_timeout_fail_closed(self):
        window = RetreatObservations()
        window.observe(observation(1., .9))
        low = observation(1.1, 1.)
        # Build an honestly masked low-confidence observation.
        packet = camera_measurement(np.eye(4), np.eye(4), 1., 1.08, .1,
                                    orientation_known=True)
        low['wrist_feedback'] = relative_feedback(packet, 1.1, np.eye(4), low['task_context'])
        self.assertFalse(window.observe(low))
        self.assertEqual(window.samples, [])
        with self.assertRaisesRegex(ValueError, 'timeout'):
            window.observe(observation(3.1, 3.))

    def test_controller_holds_and_only_planner_receives_samples(self):
        controller = test_staged.StagedTests().controller(fuse_retreat_wrist=True)
        planner_inputs = []
        actor_inputs = []

        class RecordingRoutes(test_staged.Routes):
            def __call__(self, stage, obs):
                planner_inputs.append(copy.deepcopy(obs))
                return super().__call__(stage, obs)

        controller.planner = RecordingRoutes()
        for actor in controller.actors.values():
            actor.observe_action = lambda obs, action: actor_inputs.append(copy.deepcopy(obs))
        controller.release_targets = np.zeros(5)
        controller._enter('release', observation(.1, 0.))

        for tick in range(20):
            now = round(.1 + tick * .1, 6)
            obs = observation(now, round(now - .1, 6), x=.001 * (tick % 2))
            before = copy.deepcopy(obs)
            action = controller(obs)
            self.assertEqual(obs, before)
            self.assertIsNotNone(action, controller.failure)
            if controller.stage == 'retreat':
                break
            self.assertEqual(action, dict(arm_targets=[0.] * 5, gripper_intent='open'))

        self.assertEqual(controller.stage, 'retreat')
        self.assertEqual(len(planner_inputs[-1]['retreat_wrist_samples']), 2)
        self.assertTrue(all('retreat_wrist_samples' not in obs for obs in actor_inputs))
        self.assertGreaterEqual(controller.transitions[-1]['time_s'], .6)


if __name__ == '__main__':
    unittest.main()
