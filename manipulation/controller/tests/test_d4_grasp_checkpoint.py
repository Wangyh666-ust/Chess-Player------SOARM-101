"""Check the inclusive grasp tolerance and the response to an unexpected encoder reading."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from manipulation.controller import supervised_transfer as transfer
from robot_calibration.records import JOINTS


class D4GraspCheckpoint(TestCase):
    def exercise(self, pose_error, *, escape=False, tracks=False, refresh=False, drift_during_screen=False,
                 stalled_corrections=0, sweep_travel=False):
        start = dict.fromkeys(JOINTS, 100)
        measured = start.copy()
        goal = start.copy()
        nominal = start | {'wrist_flex': 101}
        spec = dict(local_points=[[0, 0, 0]], base_targets=[[0, 0, 0]],
                    tolerance_m=.002, clearance_rows=[[]])
        if refresh:
            spec['clearance_rows'] = [[[0., *([0.] * len(JOINTS))]]]
        result = dict(start=start, goals=[nominal], descent_range=spec)
        writes, qualified = [], []

        def send(_, requested, encoders):
            self.assertEqual(measured, encoders)
            writes.append(requested.copy())
            goal.update(requested)
            if tracks and not 2 <= len(writes) <= 1 + stalled_corrections:
                measured.update(requested)
            if escape and len(writes) == 2:
                measured['shoulder_pan'] += 10

        def emit(event, **details):
            if event == 'automatic_grasp_range_reached':
                qualified.append(details['tolerance_mm'])

        def screen(actual, held, attempt):
            self.assertEqual((actual, held), (measured, goal))
            if drift_during_screen:
                measured['shoulder_pan'] += 20
            return dict(anchors=[held.copy()], rows=[[]])

        controller = SimpleNamespace(raw=dict, goal=goal, emit=emit,
                                     elbow_tracking_ticks=8, shoulder_lift_tracking_ticks=8)
        with (patch.object(transfer, 'send_raw', side_effect=send),
              patch.object(transfer, 'grasp_pose_error', side_effect=lambda _, raw, *args: pose_error(raw))):
            transfer.descend_to_range(controller, result, measured.copy(), lambda: (measured.copy(), None),
                                      screen_correction=screen if refresh else None, sweep_travel=sweep_travel)
        return writes, qualified

    def test_descent_checks_breakaway_past_both_feedback_and_accumulated_goal(self):
        actual = dict.fromkeys(JOINTS, 1826)
        for held, step, expected in ((1826, 2, 1831), (1830, 2, 1835), (1822, -2, 1817)):
            with self.subTest(held=held, step=step):
                edge = transfer.pickup_response_edge(actual, actual | {'shoulder_lift': held}, 'shoulder_lift', step)
                self.assertEqual(edge, actual | {'shoulder_lift': expected})

    def test_metric_pickup_allows_accumulated_taps_only_inside_the_clearance(self):
        import numpy as np
        from robot_calibration.records import ARM

        axis = 'wrist_flex'
        start = dict.fromkeys(JOINTS, 100)
        goals = [start | {axis: value} for value in (103, 106, 109, 112)]
        row = [.020, *[.001 if j == axis else 0 for j in JOINTS]]
        spec = dict(local_points=[[0, 0, 0]], base_targets=[[0, 0, 0]], tolerance_m=.003,
                    clearance_rows=[{'path_rows_m': [row]} for _ in goals])
        for room, catches_up in ((.020, True), (.002, False)):
            with self.subTest(room=room):
                row[0] = room
                held, actual = start.copy(), start.copy()
                ctrl = SimpleNamespace(raw=dict, goal=held, emit=lambda *a, **k: None,
                    ik=SimpleNamespace(profile={}, robot=SimpleNamespace(joints=[{'origin': np.eye(4)}] * 6)))
                writes = []
                def send(_, target, measured):
                    self.assertTrue(ctrl.path_contains(measured, held, target))
                    writes.append(target[axis])
                    held.update(target)
                    if target[axis] >= 109:
                        actual.update(target)
                def drive():
                    return transfer.descend_to_range(ctrl, dict(start=start, goals=goals, descent_range=spec),
                        actual.copy(), lambda: (actual.copy(), None), sweep_travel=True)
                with (patch.object(transfer, 'send_raw', side_effect=send),
                      patch('manipulation.calibration.mapping_arrays', return_value=(np.ones(len(ARM)), None)),
                      patch.object(transfer, 'grasp_pose_error', side_effect=lambda _, p, *a: abs(112-p[axis])*.001)):
                    if catches_up:
                        self.assertEqual(drive()[axis], 109)
                        self.assertEqual(writes, [103, 106, 109])
                    else:
                        with self.assertRaises(transfer.JoggerHandoff):
                            drive()
                        self.assertNotIn(109, writes)

    def test_inclusive_three_mm_target_with_legacy_plan(self):
        for error, tolerance in [(0.00199, 3.), (0.002, 3.), (0.002858, 3.), (0.003, 3.)]:
            with self.subTest(error=error):
                writes, qualified = self.exercise(lambda raw: error)
                self.assertEqual(len(writes), 1)
                self.assertEqual(qualified, [tolerance])
        with self.assertRaises(transfer.JoggerHandoff):
            self.exercise(lambda raw: .003001)

    def test_near_piece_can_take_two_improving_taps_from_outside_acceptance(self):
        writes, qualified = self.exercise(lambda raw: abs(108 - raw['wrist_flex']) * .001, tracks=True)
        self.assertEqual([w['wrist_flex'] for w in writes], [101, 104, 107])
        self.assertEqual(qualified, [3.])

    def test_unexpected_motion_after_correction_stops(self):
        def error(raw):
            return abs(104 - raw['wrist_flex']) * .001
        with self.assertRaisesRegex(transfer.JogFallback, 'correction feedback left'):
            self.exercise(error, escape=True)

    def test_stationary_correction_gets_one_tick_in_the_same_direction(self):
        writes, qualified = self.exercise(lambda raw: abs(106 - raw['wrist_flex']) * .001,
                                          tracks=True, stalled_corrections=1)
        self.assertEqual([w['wrist_flex'] for w in writes], [101, 104, 105])
        self.assertEqual(qualified, [3.])

    def test_four_stationary_corrections_can_be_followed_by_catch_up(self):
        writes, qualified = self.exercise(lambda raw: abs(108 - raw['wrist_flex']) * .001,
                                          tracks=True, stalled_corrections=4, sweep_travel=True)
        self.assertEqual([w['wrist_flex'] for w in writes], [101, 104, 105, 106, 107, 108])
        self.assertEqual(qualified, [3.])

    def test_wait_at_tracking_limit_resumes_on_delayed_encoder_motion(self):
        axis = 'wrist_flex'
        start = dict.fromkeys(JOINTS, 100)
        measured, held = start.copy(), start.copy()
        writes, events = [], []
        waiting = False

        def emit(event, **details):
            nonlocal waiting
            events.append(event)
            if event == 'automatic_grasp_wait':
                waiting = True

        def cycle():
            if waiting:
                measured.update(held)
            return measured.copy(), None

        def send(_, target, sample):
            self.assertEqual(sample, measured)
            self.assertLessEqual(abs(target[axis] - sample[axis]), 8)
            writes.append(target[axis])
            held.update(target)

        controller = SimpleNamespace(raw=dict, goal=held, emit=emit,
                                     elbow_tracking_ticks=8, shoulder_lift_tracking_ticks=8)
        route = dict(start=start, goals=[start | {axis: 101}], descent_range=dict(
            tolerance_m=.003, local_points=[[0, 0, 0]], base_targets=[[0, 0, 0]], clearance_rows=[[]]))
        with (patch.object(transfer, 'send_raw', side_effect=send),
              patch.object(transfer, 'grasp_pose_error', side_effect=lambda _, q, *args: abs(110-q[axis])*.001)):
            result = transfer.descend_to_range(controller, route, start.copy(), cycle, sweep_travel=True)
        self.assertEqual(result[axis], 108)
        self.assertEqual(writes[-1], 108)
        self.assertEqual(events.count('automatic_grasp_wait'), 1)
        self.assertEqual(events[-1], 'automatic_grasp_range_reached')

    def test_full_move_skips_tap_when_pickup_is_already_in_range(self):
        writes, qualified = self.exercise(lambda raw: .0029, sweep_travel=True)
        self.assertEqual((writes, qualified), ([], [3.]))

    def test_planned_descent_uses_motor_feedback_without_live_clearance_regions(self):
        # This rejects any lookup, even when a region would have covered the tap.
        with patch.object(transfer, 'descent_box_covers', side_effect=AssertionError('unexpected region lookup')):
            writes, qualified = self.exercise(lambda raw: .0019, tracks=True)
        self.assertEqual(len(writes), 1)
        self.assertEqual(qualified, [3.])

    def test_measured_region_enables_an_endpoint_correction(self):
        writes, qualified = self.exercise(lambda raw: abs(105 - raw['wrist_flex']) * .001,
                                         tracks=True, refresh=True)
        self.assertEqual([w['wrist_flex'] for w in writes], [101, 104])
        self.assertEqual(qualified, [3.])

    def test_drift_while_screening_invalidates_the_returned_region(self):
        with self.assertRaisesRegex(transfer.JogFallback, 'endpoint left'):
            self.exercise(lambda raw: .004, tracks=True, refresh=True, drift_during_screen=True)

    def test_in_range_pan_lag_uses_a_shorter_checked_tap_or_hands_off(self):
        joint = 'shoulder_pan'
        start = dict.fromkeys(JOINTS, 100)
        nominal = start | {joint: 103}
        measured = start | {joint: 98}
        row = [5.5, *(float(j == joint) for j in JOINTS)]
        route = dict(start=start, goals=[nominal], descent_range=dict(
            local_points=[[0, 0, 0]], base_targets=[[0, 0, 0]], tolerance_m=.003,
            clearance_rows=[[row]]))
        for certified in (True, False):
            held = start.copy()
            controller = SimpleNamespace(raw=dict, goal=held, emit=lambda *a, **k: None,
                                         elbow_tracking_ticks=8, shoulder_lift_tracking_ticks=8)
            writes = []

            def send(_, target, actual):
                writes.append(target[joint])
                held.update(target)

            def screen(actual, goal, attempt):
                self.assertEqual((actual, goal, attempt), (measured, nominal, 1))
                boxes = [(start | {joint: 96}, nominal)] if certified else []
                return dict(anchors=[], rows=[], correction_boxes=boxes)

            with (self.subTest(certified=certified), patch.object(transfer, 'send_raw', side_effect=send),
                  patch.object(transfer, 'grasp_pose_error', return_value=.00185)):
                def descend():
                    return transfer.descend_to_range(controller, route, start, lambda: (measured.copy(), None),
                                                     screen_correction=screen)

                if certified:
                    self.assertEqual(descend(), measured)
                    # Both negative taps have a checked extra tick of travel.
                    self.assertEqual(writes, [103, 102, 101])
                else:
                    with self.assertRaises(transfer.JoggerHandoff):
                        descend()
                    self.assertEqual(writes, [103])

    def test_subdivision_requires_clearance_in_both_halves(self):
        try:
            from manipulation.controller import supervised_transfer_plan as planner
        except ModuleNotFoundError as exc:
            if exc.name == 'pybullet':
                self.skipTest('Requires the offline Bullet environment')
            raise

        low = dict.fromkeys(JOINTS, 100)
        high = low | {'wrist_flex': 102}
        model = SimpleNamespace(geo=SimpleNamespace(command=lambda center: list(center.values())))
        weights = [float(j == 'wrist_flex') for j in JOINTS]
        for blocked in (False, True):
            centers = []
            def geometry(_, route, goals, resting, neighbors, *, phases, clearance_rows, jaw_ticks):
                center = goals[0]['wrist_flex']
                centers.append(center)
                gap = 0. if blocked and center == 101.5 else .75
                clearance_rows.append([[gap, *weights]])
            with self.subTest(blocked=blocked), patch.object(planner, 'approach_tracking', side_effect=geometry):
                self.assertEqual(planner.certify_correction_box(model, None, {}, low, high), not blocked)
                self.assertEqual(centers, [101., 100.5, 101.5])
