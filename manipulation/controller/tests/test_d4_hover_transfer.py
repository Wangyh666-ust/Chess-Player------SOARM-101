"""Open-jaw hover handoff with shoulder/elbow lag and a piece on the board."""
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from manipulation.controller import supervised_transfer as transfer
from robot_calibration.records import JOINTS


class D4Hover(TestCase):
    def exercise(self, *, viable=True, escape=None, settling=0, endpoint_error=0., hover_error=None):
        measured = dict.fromkeys(JOINTS, 100)
        events = []
        writes = []
        plans = []
        keys = SimpleNamespace(terminal=Mock(), event=lambda _: 'next')
        controller = SimpleNamespace(goal=measured.copy(), raw=dict, limits={}, feedback=Mock(),
                                     elbow_tracking_ticks=8, shoulder_lift_tracking_ticks=8,
                                     ik=SimpleNamespace(pose=lambda _: np.eye(4)),
                                     arm=SimpleNamespace(operator=keys, normalized_positions=dict,
                                                         recovery=SimpleNamespace(drift_ticks=2)))

        def emit(event, **data):
            events.append((event, data))
            if event == 'pickup_hover_for_descent':
                measured['elbow_flex'] -= settling
            return True

        controller.emit = emit

        def send(_, target, actual):
            self.assertEqual(actual, measured)
            self.assertIsNone(controller.elbow_tracking_ticks)
            self.assertIsNone(controller.shoulder_lift_tracking_ticks)
            writes.append(target.copy())
            controller.goal = target.copy()
            if escape is not None:
                measured[escape] += 20

        def plan(request, directory, cycle, *, optional_route=False):
            plans.append((directory.name, request['start'].copy()))
            start = request['start']
            if request['phase'] == 'approach':
                hover = start | {'shoulder_lift': 99}
                goals = [hover, *(hover | {'elbow_flex': tick} for tick in range(98, 89, -2))]
                hover_tip = None if hover_error is None else dict(local_m=[0., 0., 0.], target_base_m=[hover_error, 0., 0.])
                return dict(start=start, goals=goals, hover_tip=hover_tip, approach_tracking_ticks=[8] * len(goals),
                            clearance={'minima': {'arm_board': {'gap_mm': 4.0}}})
            cycle()
            if optional_route and not viable:
                return None
            return dict(start=start, goals=[start | {'shoulder_lift': 99}],
                        descent_range=dict(clearance_rows=[[]], local_points=[[0., 0., 0.]],
                                           base_targets=[[endpoint_error, 0., 0.]], tolerance_m=.002))

        def descent(ctrl, result, actual, cycle, *, sweep_travel, screen_correction):
            self.assertFalse(sweep_travel)
            self.assertEqual((ctrl.elbow_tracking_ticks, ctrl.shoulder_lift_tracking_ticks), (8, 8))
            self.assertEqual(result['start'], actual)
            raise InterruptedError('End of offline approach test')

        with (patch.object(transfer, 'plan_phase', side_effect=plan),
              patch.object(transfer, 'descend_to_range', side_effect=descent),
              patch.object(transfer, 'send_raw', side_effect=send),
              patch.object(transfer, 'time', monotonic=Mock(return_value=10.), sleep=Mock()),
              patch('builtins.print')):
            code = transfer.run(controller, Mock(), Path('mock'), {'game_total': 1}, [], {'calibration': {}}, {},
                                measured.copy, aligned_pickup=True, act_close=Mock())
        self.assertEqual((controller.elbow_tracking_ticks, controller.shoulder_lift_tracking_ticks), (8, 8))
        return code, writes, plans, events

    def test_checked_shortcut_holds_through_settling_and_replans_after_consent(self):
        code, writes, plans, events = self.exercise(settling=3)
        self.assertEqual(code, 3)
        self.assertEqual([w['elbow_flex'] for w in writes], [100])
        self.assertEqual([name for name, _ in plans], ['approach', 'hover-descent-check', 'descend'])
        self.assertEqual([p['elbow_flex'] for _, p in plans], [100, 100, 97])
        self.assertTrue(any(e == 'automatic_operator_confirmed' and d['phase'] == 'descend' for e, d in events))

    def test_rejected_shortcut_uses_the_previous_box_for_the_next_tap(self):
        code, writes, _, events = self.exercise(viable=False, settling=3)
        self.assertEqual(code, 3)
        self.assertEqual(writes[-1]['elbow_flex'], 90)
        step = next(d for e, d in events if e == 'pickup_hover_clearance_step')
        self.assertLess(step['clearance_index'], step['waypoint_index'])

    def test_coarse_hover_uses_measured_descent_before_an_alignment_tap(self):
        for offset, expected_taps in ((.009, 0), (.010, 0), (.0101, 1)):
            with self.subTest(offset=offset):
                code, writes, _, events = self.exercise(hover_error=offset, endpoint_error=.00236)
                self.assertEqual((code, len(writes)), (3, expected_taps))
                self.assertFalse(next(d['nominal_end'] for e, d in events if e == 'pickup_hover_for_descent'))

    def test_coarse_hover_still_needs_a_clear_descent(self):
        _, writes, _, _ = self.exercise(hover_error=.009, viable=False)
        self.assertEqual(writes[-1]['elbow_flex'], 90)

    def test_departure_after_a_command_stops_before_another_write(self):
        for joint in ('elbow_flex', 'shoulder_lift', 'gripper'):
            with self.subTest(joint=joint):
                code, writes, plans, events = self.exercise(escape=joint)
                self.assertEqual((code, len(writes), len(plans)), (4, 1, 1))
                self.assertTrue(any(e == 'pickup_hover_clearance_exit' for e, _ in events))

    def test_departure_while_waiting_prevents_descent(self):
        code, _, plans, events = self.exercise(settling=25)
        self.assertEqual(code, 4)
        self.assertEqual(plans[-1][0], 'hover-descent-check')
        self.assertTrue(any(e == 'automatic_check_failed' and 'checked hold' in d['reason'] for e, d in events))
