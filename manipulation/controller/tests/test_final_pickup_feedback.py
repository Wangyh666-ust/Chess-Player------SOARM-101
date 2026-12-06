"""Final pickup corrections use measured motion and preserve the checked handoffs."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from manipulation.controller import supervised_transfer as ctl
from robot_calibration.records import JOINTS


class FinalPickupFeedback(unittest.TestCase):
    def controller(self, goal, pose):
        arm = SimpleNamespace(normalized_positions=dict, recovery=SimpleNamespace(bounds=dict.fromkeys(JOINTS, (0, 200))))
        return SimpleNamespace(raw=dict, goal=goal.copy(), arm=arm, ik=SimpleNamespace(pose=pose), emit=lambda *a, **k: None)

    def test_final_correction_screens_a_level_tap_before_lowering(self):
        for certified in (True, False):
            with self.subTest(certified=certified):
                actual = dict.fromkeys(JOINTS, 100)
                held = actual | {'shoulder_pan': 98, 'shoulder_lift': 98}

                def pose(raw):
                    wrist = np.eye(4)
                    wrist[0, 3] = .0006 + .00055 * (100 - raw['shoulder_pan']) + .00085 * (100 - raw['shoulder_lift'])
                    wrist[2, 3] = (-.0005 + .00024 * (100 - raw['shoulder_lift'])
                                   + 1e-9 * (100 - raw['shoulder_pan']))
                    return wrist

                ctrl = self.controller(held, pose)
                ctrl.ik.profile = {}
                ctrl.ik.robot = SimpleNamespace(joints=[{'origin': np.eye(4)}] * 6)
                ctrl.shoulder_lift_tracking_ticks = None
                # The final waypoint has been commanded. Its certificate covers
                # a downward shoulder tap, but pan breakaway needs a fresh proof.
                hi = dict.fromkeys(JOINTS, 120) | {'shoulder_pan': 100}
                row = dict(certified_span=[dict.fromkeys(JOINTS, 80), hi], path_rows_m=[[0.] * 7])
                route = dict(start=held | {'wrist_flex': 99}, goals=[held], descent_range=dict(
                    local_points=[[0, 0, 0]], base_targets=[[0, 0, 0]], tolerance_m=ctl.D4_GRASP_ACCEPT_M,
                    clearance_rows=[row]))
                screens, writes = [], []

                def screen(raw, goal, attempt, *, rank_spans):
                    screens.append(attempt)
                    return dict(correction_boxes=rank_spans[:1]) if certified else None

                def send(_, target, raw):
                    joint, = [j for j in JOINTS if target[j] != ctrl.goal[j]]
                    self.assertTrue(ctrl.path_contains(raw, ctrl.goal, target))
                    actual[joint] += target[joint] - ctrl.goal[joint]
                    ctrl.goal = target.copy()
                    writes.append(joint)

                with (patch.object(ctl, 'send_raw', side_effect=send),
                      patch('manipulation.calibration.mapping_arrays', return_value=(np.ones(5), None))):
                    ctl.descend_to_range(ctrl, route, actual.copy(), lambda: (actual.copy(), None),
                                         sweep_travel=True, screen_correction=screen)
                self.assertEqual(screens, ['rank'])
                self.assertEqual(writes, ['shoulder_pan' if certified else 'shoulder_lift'])

    def test_optional_rank_trim_keeps_the_height_of_a_low_pad(self):
        actual = dict.fromkeys(JOINTS, 100)
        def pose(raw):
            wrist = np.eye(4)
            step = raw['shoulder_lift'] - 100
            wrist[1, 3] = -.001 + step * .0003
            wrist[2, 3] = -.001 - step * .0002
            return wrist
        ctrl = self.controller(actual, pose)
        hold = ctl.GraspHold(actual, lambda lo, hi: True, lambda *poses: True)
        with patch.object(ctl, 'send_raw') as send:
            ctl.trim_grasp_rank(ctrl, actual, lambda: (actual, None), hold, np.zeros(3),
                                np.zeros(3), np.array([0., 1., 0.]))
        send.assert_not_called()

    def test_rank_trim_stops_promptly_with_or_without_a_shaft_response(self):
        for response_at, expected in ((1, [3, 1]), (4, [3, 1, 1, 1, -2]), (None, [3, 1, 1, 1, 1])):
            with self.subTest(response_at=response_at):
                actual = dict.fromkeys(JOINTS, 100)
                def pose(raw):
                    wrist = np.eye(4)
                    wrist[1, 3] = (raw['shoulder_pan'] - 100) * .00025
                    return wrist
                ctrl = self.controller(actual, pose)
                hold = ctl.GraspHold(actual, lambda lo, hi: True, lambda *poses: True)
                writes = []
                reads = []
                def send(_, target, raw):
                    self.assertTrue(ctrl.path_contains(raw, ctrl.goal, target))
                    step = target['shoulder_pan'] - ctrl.goal['shoulder_pan']
                    self.assertEqual(target, ctrl.goal | {'shoulder_pan': ctrl.goal['shoulder_pan'] + step})
                    self.assertLessEqual(abs(step), ctl.ARM_TAP_TICKS)
                    writes.append(step)
                    if response_at and len(writes) >= response_at:
                        actual.update(target)
                    ctrl.goal = target.copy()
                def cycle():
                    reads.append(actual.copy())
                    return actual.copy(), None
                with patch.object(ctl, 'send_raw', side_effect=send):
                    final = ctl.trim_grasp_rank(ctrl, actual.copy(), cycle, hold, np.zeros(3),
                                                np.array([0., .001, 0.]), np.array([0., 1., 0.]))
                self.assertEqual(writes, expected)
                self.assertLessEqual(len(reads), 2 * ctl.PICKUP_HOVER_TRIM_TAPS)
                hold.check(final, ctrl.goal)

    def exercise_lift(self, delayed=False, blocked=False):
        start = dict.fromkeys(JOINTS, 100)
        measured = start.copy()
        shoulder = 'shoulder_lift'
        def pose(raw):
            wrist = np.eye(4)
            wrist[2, 3] = (100 - raw[shoulder]) * .001
            return wrist
        ctrl = self.controller(start, pose)
        row = dict(path_rows_m=[[.010, *[.0001 for _ in JOINTS]]], travel_row_count=1)
        plan = dict(start=start, held_start=start, goals=[start | {shoulder:96}],
                    lift_regions=[(start,row)], target_rise_m=ctl.TEST_LIFT_RISE_M,
                    board_from_base=np.eye(4), tip=[0,0,0,1])
        writes = []
        exits = []
        def send(_, target, raw):
            self.assertTrue(ctrl.path_contains(raw, ctrl.goal, target))
            self.assertEqual(target, ctrl.goal | {shoulder:target[shoulder]})
            ctrl.goal = target.copy()
            writes.append(target[shoulder])
            if not delayed or len(writes) <= 2:
                measured[shoulder] = min(100, target[shoulder] + 2)
            elif len(writes) == 6:
                # First three compensation writes have no effect. The fourth
                # moves the shaft all the way to the accumulated motor goal.
                measured[shoulder] = target[shoulder]
        def screen(raw, goal, *, span=None):
            if span is None:
                exits.append(raw[shoulder])
                return start, row
            if blocked and span[0][shoulder] < 91:
                return None
            return raw, dict(certified_span=span)
        polls = 0
        def cycle():
            nonlocal polls
            polls += 1
            self.assertLess(polls, 80, 'lift waited for motion with the shoulder stationary')
            return measured.copy(), None
        with patch.object(ctl, 'send_raw', side_effect=send):
            if blocked:
                with self.assertRaisesRegex(ctl.JoggerHandoff, 'verified loaded clearance'):
                    ctl.lift_from_grasp(ctrl, plan, measured.copy(), cycle, screen)
                return writes, measured[shoulder], exits
            final, _ = ctl.lift_from_grasp(ctrl, plan, measured.copy(), cycle, screen)
        return writes, final[shoulder], exits

    def test_lift_completes_measured_stroke_with_persistent_shoulder_lag(self):
        writes, final, exits = self.exercise_lift()
        self.assertEqual(writes, [97,96,94])
        self.assertEqual(final, 96)
        self.assertEqual(exits, [96])

    def test_lift_catches_up_on_fourth_compensation(self):
        self.assertEqual(self.exercise_lift(delayed=True), ([97, 96, 94, 93, 92, 91], 91, [91]))

    def test_lift_refuses_uncleared_accumulated_travel(self):
        self.assertEqual(self.exercise_lift(delayed=True, blocked=True), ([97, 96, 94], 98, []))
