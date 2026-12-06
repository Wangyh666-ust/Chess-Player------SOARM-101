"""Checked arm-position recovery keeps the latched motor goals throughout a recheck."""
from types import SimpleNamespace
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

from manipulation.controller import placement_guards as guards
from manipulation.controller import supervised_transfer as transfer
from robot_calibration.records import JOINTS, read_json


class CheckedPathRecovery(TestCase):
    def setUp(self):
        self.home = dict.fromkeys(JOINTS, 1000)
        self.drift = self.home | {'shoulder_pan': 1002}
        self.ctrl = SimpleNamespace(raw=dict, raw_measured=self.home.copy(), goal=self.home.copy(),
                                    path_contains=None, emit=Mock(), shoulder_lift_tracking_ticks=8,
                                    elbow_tracking_ticks=8)

    def bus_samples(self, poses, *, reread_jaw=False, **overrides):
        samples = iter(poses)
        def read(name, **kwargs):
            if name == 'Present_Position':
                return next(samples)
            if name == 'Goal_Position':
                return self.ctrl.goal.copy()
            value = {'Torque_Enable': 1, 'Status': 0, 'Present_Temperature': 32,
                     'Present_Current': 0, 'Present_Load': 0}[name]
            return dict.fromkeys(JOINTS, overrides.get(name, value))
        bus = SimpleNamespace(sync_read=read)
        def feedback():
            data = guards.check_feedback(bus, self.home, self.ctrl.goal, dict.fromkeys(JOINTS, (0, 4095)),
                                         active=JOINTS, path_contains=self.ctrl.path_contains,
                                         reread_jaw=reread_jaw,
                                         previous_position=self.ctrl.raw_measured, on_path_miss=self.ctrl.emit)
            self.ctrl.raw_measured = data['Present_Position'].copy()
        self.ctrl.feedback = feedback

    def test_return_on_fresh_read_needs_no_command(self):
        self.bus_samples([self.drift, self.home])
        inside = lambda actual, held: actual == held
        with transfer.checked_path(self.ctrl, inside):
            transfer.read_checked_feedback(self.ctrl, inside)
        self.ctrl.emit.assert_called_once_with(self.drift, self.home)
        self.assertEqual(self.ctrl.raw_measured, self.home)

    def test_new_fault_on_the_confirmation_read_is_preserved(self):
        def read(name, **kwargs):
            if name == 'Present_Position':
                return self.drift if not warned else self.home
            if name == 'Goal_Position':
                return self.home.copy()
            value = {'Torque_Enable': 1, 'Status': int(bool(warned)), 'Present_Temperature': 32,
                     'Present_Current': 0, 'Present_Load': 0}[name]
            return dict.fromkeys(JOINTS, value)

        warned = []
        with self.assertRaisesRegex(RuntimeError, 'motor fault'):
            guards.check_feedback(SimpleNamespace(sync_read=read), self.home, self.home,
                                  dict.fromkeys(JOINTS, (0, 4095)), active=JOINTS,
                                  path_contains=lambda actual, held: actual == held,
                                  on_path_miss=lambda pose, goal: warned.append(pose))
        self.assertEqual(warned, [self.drift])

    def test_jaw_change_and_hardware_fault_do_not_get_retried(self):
        for pose, overrides, error in ((self.drift | {'gripper': 1001}, {}, 'checked path'),
                                       (self.drift, {'Status': 1}, 'motor fault')):
            with self.subTest(error=error):
                self.bus_samples([pose], **overrides)
                with transfer.checked_path(self.ctrl, lambda *_: False), self.assertRaisesRegex(RuntimeError, error):
                    self.ctrl.feedback()
        self.ctrl.emit.assert_not_called()

    def test_unverified_or_worsening_drift_cannot_resume(self):
        for third in (self.drift, self.drift | {'shoulder_pan': 1003}):
            with self.subTest(third=third):
                self.bus_samples([self.drift, self.drift, third, third])
                def inside(*poses):
                    return all(p == self.home for p in poses)
                inside.recover = Mock(return_value=False)
                with transfer.checked_path(self.ctrl, inside), self.assertRaises(guards.CheckedPathDeparture):
                    transfer.read_checked_feedback(self.ctrl, inside)
                inside.recover.assert_called_once()
                self.assertEqual(inside.recover.call_args.args[1], third)
                self.assertEqual(self.ctrl.goal, self.home)
                self.ctrl.raw_measured = self.home.copy()

    def test_carry_rechecks_entire_tap_and_settles_without_a_second_write(self):
        ctrl, start = self.ctrl, self.home
        target = start | {'shoulder_lift': 1001}
        weights = [0.001 if j == 'shoulder_pan' else 0. for j in JOINTS]
        cert = {'path_rows_m': [[0.001, *weights]], 'travel_row_count': 1}
        route = dict(phase='carry', start=start, goals=[target], transit_clearance_rows=[cert.copy(), cert.copy()])
        off = target | {'shoulder_pan': 1002}
        settling = target | {'shoulder_pan': 1001}
        self.bus_samples([off, off, settling, target, target])
        def cycle():
            transfer.read_checked_feedback(ctrl, ctrl.path_contains)
            return ctrl.raw_measured.copy(), None
        def screen(span):
            self.assertIn(start, span)
            self.assertIn(target, span)
            self.assertIn(off, span)
            self.assertFalse(ctrl.path_contains(settling, target, target))
            cycle()
            return start, {'certified_span': [start, off]}
        def send(_, requested, actual):
            self.assertTrue(ctrl.path_contains(actual, ctrl.goal, requested))
            ctrl.goal = requested.copy()
        with patch.object(transfer, 'send_raw', side_effect=send) as writes:
            endpoint, _ = transfer.transit_steps(ctrl, route, start, cycle, refine_carry=screen)
        self.assertEqual(writes.call_count, 1)
        self.assertEqual(endpoint, target)

    def test_placement_history_rebases_after_a_verified_read(self):
        start = self.home
        a = start | {'shoulder_pan': 1001}
        b = start | {'elbow_flex': 1001}
        holds = [(start, {'certified_span': [start, end]}, start) for end in (a, b)]
        previous = transfer.placement_feedback_span(holds, (start, a), start, start)
        self.assertEqual(transfer.placement_feedback_span(holds, previous, b, start), (start, b))
        with self.assertRaisesRegex(transfer.JogFallback, 'Placement feedback'):
            transfer.placement_feedback_span(holds, (start, a), b, start)

    def test_motion_away_and_jaw_tick_rescreen_the_accumulated_span(self):
        first = self.drift | {'gripper': 1001}
        later = self.home | {'wrist_roll': 999, 'gripper': 1001}
        self.bus_samples([first, later, later, later])
        proved = []
        def contains(*poses):
            return bool(proved) and transfer.descent_box_covers(self.home, proved[0], *poses)
        def screen(before, measured, goal, *history):
            self.assertEqual(measured, later)
            self.assertTrue(history)
            self.assertFalse(self.ctrl.path_contains(measured, goal, goal))
            span = [{j: f(p[j] for p in (before, measured, goal, *history)) for j in JOINTS} for f in (min, max)]
            self.assertEqual(span, [self.home | {'wrist_roll': 999}, first])
            proved.append({'certified_span': span})
            return True
        contains.recover = screen
        with transfer.checked_path(self.ctrl, contains):
            self.assertTrue(transfer.read_checked_feedback(self.ctrl, contains))
        self.assertEqual(self.ctrl.raw_measured, later)
        self.assertEqual(self.ctrl.goal, self.home)

    def test_camera_wait_checks_adjacent_segments_and_keeps_recovery(self):
        a = self.home
        b = a | {'shoulder_pan': 1001}
        c = b | {'wrist_roll': 1001}
        areas = [(a, b), (b, c)]
        def inside(*poses):
            return any(transfer.descent_box_covers(lo, {'certified_span': [lo, hi]}, *poses)
                       for lo, hi in areas)
        inside.recover = Mock(return_value=False)
        self.assertFalse(inside(a, c, b))
        self.assertTrue(transfer.camera_segment(inside, a)(b, b))
        segment = transfer.camera_segment(inside, b)
        self.assertTrue(segment(c, b))
        self.assertFalse(segment.recover(c, a, b))
        inside.recover.assert_called_once_with(c, a, b, b)

    def test_jaw_reread_rescreens_the_combined_span_before_resuming(self):
        first = self.home | {'gripper': 1010}
        fresh = first | {'wrist_roll': 1002}
        self.ctrl.raw_measured = first
        self.bus_samples([fresh] * 5, reread_jaw=True)
        proved = []
        def contains(*poses):
            return len(poses) == 2 or bool(proved)
        def recover(before, measured, goal, *history):
            self.assertEqual(measured, fresh)
            self.assertEqual(goal, self.home)
            self.assertIn(first, history)
            proved.append(history)
            return True
        contains.recover = recover
        with transfer.checked_path(self.ctrl, contains):
            self.assertTrue(transfer.read_checked_feedback(self.ctrl, contains, history=(self.home, first)))
        self.assertEqual(len(proved), 1)
        self.assertEqual(self.ctrl.goal, self.home)

    def test_archived_knight_placement_handoff_with_a_shifted_loaded_jaw(self):
        folder = Path('runs/robot-calibration/session1-reference-bench-ptto4038/turn-001-d4b5/lower')
        if not (folder/'plan.json').is_file():
            self.skipTest('needs the recorded d4 to b5 landing')
        req, route = read_json(folder/'request.json'), read_json(folder/'plan.json')
        ctrl = self.ctrl
        ctrl.goal, ctrl.raw_measured = req['held'], req['start']
        ctrl.limits = req['limits']
        ctrl.arm = SimpleNamespace(operator=SimpleNamespace(event=lambda _: None),
                                   recovery=SimpleNamespace(drift_ticks=2))
        restart = dict(clamped_at=req['clamped_at'], registration=req['registration'],
                       loaded_jaw=req['clamped_at']['gripper'],
                       entry_regions=[(route['start'], route['transit_clearance_rows'][0]),
                                      (route['landing_centers'][0], route['landing_rows'][0])])
        shifted = req['start'] | {'gripper': restart['loaded_jaw'] + 4}
        self.assertEqual(shifted['gripper'] - ctrl.goal['gripper'], 12)
        self.bus_samples([shifted] * 6, reread_jaw=True)
        class AtLowerPlanner(Exception):
            pass
        with (patch.object(transfer, 'plan_phase', side_effect=AtLowerPlanner) as planner,
              patch.object(transfer, 'send_raw') as writer, self.assertRaises(AtLowerPlanner)):
            transfer.run(ctrl, Mock(), Path('.'), req['trial'], req['registration'],
                         {'calibration': req['calibration']}, req['profile'], lambda: ctrl.raw_measured.copy(),
                         placement_restart=restart, review_b5_wrist=True, aligned_pickup=True,
                         act_close=Mock(), act_place=Mock())
        self.assertEqual(planner.call_args.args[0]['start'], shifted)
        self.assertEqual(planner.call_args.args[0]['held'], req['held'])
        self.assertIn('automatic_loaded_jaw_confirmed', [call.args[0] for call in ctrl.emit.call_args_list])
        writer.assert_not_called()

    def test_move_resumes_after_two_camera_wait_segments(self):
        a = self.home
        b = a | {'shoulder_pan': 1001}
        c = b | {'wrist_roll': 1001}
        samples = iter((a, b, c))
        ctrl = self.ctrl
        ctrl.goal = b
        ctrl.limits = {}
        ctrl.arm = SimpleNamespace(operator=SimpleNamespace(event=lambda _: None))
        side = SimpleNamespace(origin=0., latest_sample=None)
        regions = [(lo, {'certified_span': [lo, hi]}) for lo, hi in [(a, b), (b, c)]]
        cert = dict(path_rows_m=[[0., *[.001 for _ in JOINTS]]], travel_row_count=1, travel_regions=regions)
        def feedback():
            pose = next(samples)
            self.assertTrue(ctrl.path_contains(pose, b))
            ctrl.raw_measured = pose
            if pose == c:
                side.latest_sample = (0, 0., None)
        ctrl.feedback = feedback
        def after(poll, _):
            self.assertEqual(poll()[0], c)
        with (patch.object(transfer, 'SQUARE_PHASES', []),
              patch.object(transfer, 'time', monotonic=lambda: 0., sleep=lambda _: None)):
            code = transfer.run(ctrl, Mock(), Path('.'), dict(game_total=1, square_transfer=True), [],
                                {'calibration': {}}, {}, lambda: ctrl.raw_measured.copy(),
                                aligned_pickup=True, act_close=Mock(), act_place=Mock(), side_camera=side,
                                after_withdraw=after, initial_hold=(b, cert, b))
        self.assertEqual(code, 0)
        self.assertIn('automatic_camera_resumed', [call.args[0] for call in ctrl.emit.call_args_list])
