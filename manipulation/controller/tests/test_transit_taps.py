"""An elbow eight ticks behind a latched goal can catch up on a travel tap."""
from types import SimpleNamespace
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

from manipulation.controller import supervised_transfer as transfer
from robot_calibration.records import JOINTS


class TransitTaps(TestCase):
    def test_refused_loaded_resume_keeps_the_planner_reason_in_supported_recovery(self):
        raw = dict.fromkeys(JOINTS, 100)
        held = raw | {'shoulder_lift': 88}
        ctrl = Mock(raw=dict, raw_measured=raw.copy(), goal=held.copy(), limits={}, path_contains=None)
        ctrl.arm.operator.event.return_value = None
        ctrl.emit.return_value = True
        hold = (raw, {'certified_span': [held, raw]}, held)
        refusal = 'carry blocked: No checked first carry lift tap from the measured and held poses'
        plan_phase = transfer.plan_phase

        def refuse(folder, poll, timeout):
            poll()
            (folder/'planner.log').write_text(refusal)
            return 2, False

        def plan(request, directory, poll, **options):
            if not request.get('carry_resume'):
                return dict(phase='carry', start=raw)
            self.assertEqual((request['start'], request['held']), (raw, held))
            return plan_phase(request, directory, poll, planner_session=SimpleNamespace(query=refuse))

        def travel(_, route, measured, cycle, *, replan_hold, refine_carry):
            replan_hold(measured, hold)
            self.fail('A refused carry produced a replacement route')

        with (TemporaryDirectory() as output, patch.object(transfer, 'SQUARE_PHASES', [('carry', '')]),
              patch.object(transfer, 'plan_phase', side_effect=plan), patch.object(transfer, 'transit_steps', side_effect=travel)):
            result = transfer.run(ctrl, Mock(), Path(output), dict(profiled_square_transfer=True, game_total=1), [],
                                  {'calibration': {}}, {}, raw.copy)
        self.assertEqual(result, 4)
        ctrl.emit.assert_any_call('automatic_check_failed', phase='carry', reason=refusal)
        self.assertNotIn('automatic_jogger_handoff', [call.args[0] for call in ctrl.emit.call_args_list])
        ctrl.arm.send.assert_not_called()
        self.assertEqual(ctrl.goal, held)

    def test_empty_approach_replans_from_the_hold_with_the_same_opening(self):
        raw = dict.fromkeys(JOINTS, 100)
        ctrl = Mock(raw=dict, goal=raw.copy(), limits={})
        ctrl.arm.operator.event.return_value = None
        ctrl.arm.recovery.drift_ticks = 2
        ctrl.emit.return_value = True
        initial = {'phase': 'empty-travel'}
        resumed = {'phase': 'empty-travel', 'start': raw}
        window = [98, 102]
        hold = (raw.copy(), {'certified_span': [raw.copy(), raw.copy()]}, raw.copy())
        class ReturnedRoute(Exception):
            pass

        def travel(_, route, measured, cycle, *, replan_hold, refine_carry):
            self.assertIs(route, initial)
            self.assertEqual(replan_hold(measured, hold), (resumed, raw))
            raise ReturnedRoute

        plans = [dict(empty_travel=route, opening_window=window) for route in (initial, resumed)]
        with (patch.object(transfer, 'SQUARE_PHASES', [('approach', '')]),
              patch.object(transfer, 'plan_phase', side_effect=plans) as planner,
              patch.object(transfer, 'transit_steps', side_effect=travel),
              self.assertRaises(ReturnedRoute)):
            transfer.run(ctrl, Mock(), Path('.'), dict(square_transfer=True, game_total=1), [],
                         {'calibration': {}}, {}, raw.copy, aligned_pickup=True, act_close=Mock(), act_place=Mock())
        request, path, _ = planner.call_args.args
        self.assertEqual((request['phase'], request['start'], path.name), ('approach', raw, 'approach-powered-resume'))
        ctrl.arm.send.assert_not_called()

    def test_board_wait_inherits_observation_endpoint_after_withdrawal(self):
        raw = dict.fromkeys(JOINTS, 100)
        ctrl = Mock(raw=dict, goal=raw.copy(), limits={})
        ctrl.arm.operator.event.return_value = None
        ctrl.emit.return_value = True
        ctrl.arm.recovery.drift_ticks = 2
        phases = []
        def plan(request, directory, cycle, *, planner_session=None):
            phases.append(directory.name)
            self.assertEqual(isinstance(planner_session, transfer.PhasePlanner), directory.name == 'withdraw')
            self.assertEqual(request['held'], ctrl.goal)
            for key in ('before_open', 'clamped_at', 'clamp_registration'):
                self.assertIn(key, request)
            target = ctrl.goal.copy()
            target['shoulder_lift' if directory.name == 'withdraw' else 'shoulder_pan'] += 1
            cert = {'path_rows_m': [[1., *([.001] * len(JOINTS))]], 'travel_row_count': 1}
            return dict(phase=directory.name, start=raw.copy(), goals=[target],
                        transit_clearance_rows=[cert, cert], clearance={'minima': {'arm_board': {'gap_mm': 2}}})

        def send(_, target, measured):
            self.assertTrue(ctrl.path_contains(measured, ctrl.goal, target))
            self.assertEqual(ctrl.goal['gripper'], target['gripper'])
            ctrl.goal = target.copy()
            raw.update(target)

        def vote(poll, hold):
            self.assertEqual(phases, ['withdraw', 'observe-end'])
            self.assertEqual(poll()[0], hold[0])
            self.assertEqual((hold[0]['shoulder_lift'], hold[0]['shoulder_pan']), (101, 101))
            self.assertEqual(hold[2], ctrl.goal)

        restart = dict(clamped_at=raw.copy(), clamp_registration=[], before_open=raw.copy(), opening_window=[99, 101])
        with (patch.object(transfer, 'plan_phase', side_effect=plan),
              patch.object(transfer, 'send_raw', side_effect=send)):
            result = transfer.run(ctrl, Mock(), Path('.'), dict(square_transfer=True, game_total=1), [],
                                  {'calibration': {}}, {}, raw.copy, aligned_pickup=True, act_close=Mock(),
                                  act_place=Mock(), withdrawal_restart=restart, after_withdraw=vote)
        self.assertEqual(result, 0)
        self.assertEqual(phases, ['withdraw', 'observe-end'])

    def test_jog_refinement_only_authorizes_the_checked_span(self):
        measured = dict.fromkeys(JOINTS, 100)
        axis = 'shoulder_pan'
        original = {'certified_span': [measured, measured]}
        route = dict(phase='withdraw', clearance={'clear': True}, start=measured, goals=[],
                     transit_clearance_rows=[original])

        def screen(origin, span):
            low, high = span
            if low[axis] < 100:
                return None
            self.assertEqual((origin, high[axis]), (measured, 104))
            return [origin, {'certified_span': span}]

        jog = transfer.WithdrawalJogClearance(route, screen)
        self.addCleanup(jog.close)
        for step, clear in ((3, True), (-3, False)):
            goal = measured | {axis: 100 + step}
            self.assertFalse(jog.permits_tap(measured, measured, goal))
            jog.pending.result(timeout=2)
            if clear:
                self.assertTrue(jog.permits_tap(measured, measured, goal))
                self.assertFalse(jog.contains(goal | {'wrist_roll': 101}, measured))
            else:
                with self.assertRaisesRegex(ValueError, 'lacks clearance'):
                    jog.permits_tap(measured, measured, goal)

    def test_closing_withdrawal_jog_releases_worker_after_pending_proof(self):
        raw = dict.fromkeys(JOINTS, 100)
        route = dict(phase='withdraw', clearance={'clear': True}, start=raw, goals=[],
                     transit_clearance_rows=[{'certified_span': [raw, raw]}])
        started, released = Event(), Event()
        def screen(origin, span):
            started.set()
            while True:
                jog.poll()
        close_planner = Mock(side_effect=released.set)
        jog = transfer.WithdrawalJogClearance(route, screen, close_planner=close_planner)
        self.addCleanup(jog.close)
        self.assertFalse(jog.permits_tap(raw, raw, raw | {'shoulder_pan': 102}))
        self.assertTrue(started.wait(2))
        jog.close()
        self.assertTrue(released.wait(2))
        with self.assertRaises(InterruptedError):
            jog.pending.result()
        jog.close()
        close_planner.assert_called_once_with()

    def exercise(self, phase, after):
        # The previous anchor covers both 2473 and 2463 within eight ticks.
        anchor = dict.fromkeys(JOINTS, 0) | {'elbow_flex': 2467}
        goals = [anchor | {'elbow_flex': tick} for tick in (2465, 2463)]
        actual = anchor | {'elbow_flex': 2473}
        controller = SimpleNamespace(raw=dict, goal=anchor.copy(), elbow_tracking_ticks=8,
                                     shoulder_lift_tracking_ticks=8)
        writes = []
        plan = dict(phase=phase, start=anchor, goals=goals, transit_clearance_rows=[[], [], []])

        def send(ctrl, target, measured):
            self.assertIsNone(ctrl.elbow_tracking_ticks)
            self.assertEqual(measured, actual)
            writes.append(target['elbow_flex'])
            ctrl.goal = target
            if len(writes) == 2:
                actual['elbow_flex'] = after

        try:
            with patch.object(transfer, 'send_raw', side_effect=send):
                transfer.transit_steps(controller, plan, actual.copy(), lambda: (actual.copy(), None))
        finally:
            self.assertEqual((controller.elbow_tracking_ticks, controller.shoulder_lift_tracking_ticks), (8, 8))
            self.assertEqual(writes, [2465, 2463])

    def test_carry_rise_advances_from_the_latched_shoulder_goal(self):
        start = dict.fromkeys(JOINTS, 100)
        held = start | {'shoulder_lift': 96}
        goals = [start | {'shoulder_lift': tick} for tick in (98, 96, 94, 96)]
        cert = {'path_rows_m': [[.01, *[.0001 for _ in JOINTS]]], 'travel_row_count': 1}
        route = dict(phase='carry', start=start, goals=goals, transit_clearance_rows=[cert] * 5,
                     travel_held_start=held, carry_rise_end=3)
        ctrl = SimpleNamespace(raw=dict, goal=held.copy(), elbow_tracking_ticks=8, shoulder_lift_tracking_ticks=8)
        commands = []

        def send(controller, target, measured):
            if target != controller.goal:
                self.assertTrue(controller.path_contains(measured, controller.goal, target))
                commands.append(target['shoulder_lift'])
                controller.goal = target.copy()

        with patch.object(transfer, 'send_raw', side_effect=send):
            transfer.transit_steps(ctrl, route, start, lambda: (ctrl.goal.copy(), None))
        self.assertEqual(commands, [94, 96])

    def test_upward_withdrawal_rejects_pan_roll_or_jaw_before_first_tap(self):
        start = dict.fromkeys(JOINTS, 100)
        lifted = start | {'shoulder_lift': 98}
        cert = {'path_rows_m': [[.015, *[.0001 for _ in JOINTS]]], 'travel_row_count': 1}
        for axis in ('shoulder_pan', 'wrist_roll', 'gripper'):
            route = dict(phase='withdraw', start=start, upward_withdrawal=True,
                         goals=[lifted, lifted | {axis: 101}], transit_clearance_rows=[cert] * 3)
            with self.subTest(axis=axis), self.assertRaisesRegex(transfer.JogFallback, 'only shoulder lift'):
                transfer.transit_steps(SimpleNamespace(), route, start, lambda: self.fail('unexpected tap'))

    def test_withdrawal_covers_coupled_wrist_motion_and_exact_latched_elbow(self):
        actual = dict.fromkeys(JOINTS, 2000) | {'elbow_flex': 2177, 'wrist_flex': 2815}
        held = actual | {'elbow_flex': 2169, 'wrist_flex': 2816}
        target = held | {'elbow_flex': 2167}
        response = transfer.tap_response_edge(actual, 'elbow_flex', -2)
        _, _, low, high = transfer.withdrawal_span(actual, held, target, response)
        self.assertEqual((low['wrist_flex'], high['wrist_flex']), (2814, 2816))
        self.assertEqual((low['elbow_flex'], high['elbow_flex']), (2167, 2178))
        measured = actual | {'wrist_flex': 2814, 'elbow_flex': 2172}
        self.assertTrue(transfer.descent_box_covers(actual, {'certified_span': [low, high]}, measured))

    def test_withdrawal_tracking_radius_is_phase_specific(self):
        start = dict.fromkeys(JOINTS, 100)
        cert = {'path_rows_m': [[.001, *[.001 if j == 'elbow_flex' else 0 for j in JOINTS]]],
                'travel_row_count': 1}
        for distance, allowed in ((14, True), (16, False)):
            pose = start | {'elbow_flex': 100 + distance}
            self.assertFalse(transfer.travel_radius_covers(start, cert, pose))
            wider = cert | {'travel_radius_m': transfer.WITHDRAW_TRAVEL_RADIUS_M}
            self.assertEqual(transfer.travel_radius_covers(start, wider, pose), allowed)
            self.assertFalse(transfer.descent_box_covers(start, wider, pose))

    def test_withdrawal_waits_for_the_wider_jaw_before_lifting(self):
        start = dict.fromkeys(JOINTS, 100)
        held = start | {'gripper': 103}
        goals = [start | {'gripper': tick} for tick in range(102, 117, 2)]
        goals.append(goals[-1] | {'shoulder_lift': 98})
        cert = {'path_rows_m': [[.010, *[.0001 for _ in JOINTS]]]}
        route = dict(phase='withdraw', start=start, goals=goals, withdraw_open_limit=116,
                     transit_clearance_rows=[cert] * (len(goals) + 1))
        for sticks in (False, True):
            with self.subTest(sticks=sticks):
                actual = start.copy()
                ctrl = SimpleNamespace(raw=dict, goal=held.copy(), elbow_tracking_ticks=8,
                                       shoulder_lift_tracking_ticks=8)
                writes = []
                def send(_, target, measured):
                    if target == ctrl.goal:
                        return
                    self.assertTrue(ctrl.path_contains(measured, ctrl.goal, target))
                    self.assertGreaterEqual(target['gripper'], ctrl.goal['gripper'])
                    self.assertLessEqual(target['gripper'] - ctrl.goal['gripper'], 2)
                    ctrl.goal = target.copy()
                    if not sticks:
                        actual.update(target)
                    writes.append(target)
                with (patch.object(transfer, 'send_raw', side_effect=send),
                      patch.object(transfer.time, 'monotonic', side_effect=count())):
                    if sticks:
                        polls = 0
                        def stop_while_waiting():
                            nonlocal polls
                            polls += 1
                            if polls > 40:
                                raise InterruptedError('Operator stop')
                            return actual.copy(), None
                        with self.assertRaises(InterruptedError):
                            transfer.transit_steps(ctrl, route, actual.copy(), stop_while_waiting)
                        self.assertTrue(all(goal['shoulder_lift'] == 100 for goal in writes))
                    else:
                        transfer.transit_steps(ctrl, route, actual.copy(), lambda: (actual.copy(), None))
                        self.assertEqual(actual, goals[-1])

    def test_metric_route_uses_displacement_for_hold_tap_and_feedback(self):
        axis = 'wrist_roll'
        start = dict.fromkeys(JOINTS, 100)
        held = start | {axis: 91}
        measured = start.copy()
        goal = start | {axis: 99}
        weights = [0.0005 if j == axis else 0 for j in JOINTS]
        cert = {'path_rows_m': [[transfer.FREE_TRAVEL_RADIUS_M, *weights]]}
        plan = dict(phase='carry', start=start, goals=[goal],
                    travel_held_start=held.copy(), transit_clearance_rows=[cert, cert])
        ctrl = SimpleNamespace(raw=dict, goal=held.copy(), elbow_tracking_ticks=8,
                               shoulder_lift_tracking_ticks=8)
        commands = []

        def send(controller, target, actual):
            self.assertTrue(controller.path_contains(actual, controller.goal, target))
            commands.append(target[axis])
            controller.goal = target

        with patch.object(transfer, 'send_raw', side_effect=send):
            transfer.transit_steps(ctrl, plan, measured, lambda: (measured.copy(), None))
        self.assertEqual(commands, [94, 97, 99])
        self.assertIsNone(ctrl.path_contains)
        self.assertTrue(transfer.descent_box_covers(start, cert, start | {axis: 120}))
        self.assertFalse(transfer.descent_box_covers(start, cert, start | {axis: 121}))
        # A board-clearance row may be tighter than the free-travel radius.
        cert['path_rows_m'].append([.002, *weights])
        self.assertFalse(transfer.descent_box_covers(start, cert, start | {axis: 105}))

    def test_local_carry_proof_preserves_original_radius_and_nearby_obstacles(self):
        anchor = dict.fromkeys(JOINTS, 100)
        measured = anchor | {'wrist_roll': 119}
        weights = [0.0005 if j == 'wrist_roll' else 0. for j in JOINTS]
        local = {'path_rows_m': [[0.001, *weights]], 'travel_row_count': 1}
        route = {'path_rows_m': [[0.002, *weights]], 'travel_row_count': 1,
                 'carry_regions': [(measured, local)]}
        self.assertTrue(transfer.descent_box_covers(anchor, route, measured))
        self.assertFalse(transfer.descent_box_covers(anchor, route, anchor | {'wrist_roll': 121}))
        self.assertFalse(transfer.descent_box_covers(anchor, route, anchor | {'wrist_roll': 116}))

    def test_loaded_landing_hold_uses_the_planners_jaw_range(self):
        measured = dict.fromkeys(JOINTS, 100) | {'gripper': 2092}
        held = measured | {'gripper': 2084}
        regions = [(measured, [])]
        self.assertEqual(transfer.landing_hold(measured, held, regions), (measured, [], held))
        self.assertIsNone(transfer.landing_hold(measured, held | {'gripper': 2083}, regions))

    def test_free_travel_certificate_cannot_run_a_contact_phase(self):
        start = dict.fromkeys(JOINTS, 100)
        certificate = {'path_rows_m': [[0.010, *[0.001 for _ in JOINTS]]]}
        for phase in ('size-jaw', 'approach', 'descend', 'clamp', 'test-lift', 'lower', 'open'):
            with self.subTest(phase=phase):
                route = dict(phase=phase, start=start, goals=[start],
                             transit_clearance_rows=[certificate, certificate])
                with self.assertRaisesRegex(transfer.JogFallback, 'Free-travel geometry'):
                    transfer.transit_steps(SimpleNamespace(), route, start, lambda: self.fail('unexpected tap'))

    def test_travel_accepts_catch_up_after_next_tap(self):
        for phase in ('carry', 'lower', 'withdraw'):
            with self.subTest(phase=phase):
                self.exercise(phase, 2463)

    def test_departure_is_seen_on_the_next_encoder_read(self):
        with self.assertRaisesRegex(transfer.JogFallback, 'Transit feedback left'):
            self.exercise('carry', 2485)

    def test_replans_once_from_a_certified_hold_before_an_unsent_tap(self):
        start = dict.fromkeys(JOINTS, 100)
        next_goal = start | {'wrist_flex': 101}
        tight = [[.5, *(1. for _ in JOINTS)]]
        plan = dict(phase='carry', start=start, goals=[next_goal], transit_clearance_rows=[tight, tight])
        controller = SimpleNamespace(raw=dict, goal=start.copy(), elbow_tracking_ticks=8, shoulder_lift_tracking_ticks=8)
        measured = start.copy()
        def replan(actual, hold):
            self.assertEqual((actual, hold), (start, (start, tight, start)))
            return plan | {'transit_clearance_rows': [[], []]}, actual
        def send(ctrl, target, actual):
            self.assertEqual(actual, start)
            ctrl.goal = target.copy()
            measured.update(target)
        with (patch.object(transfer.time, 'monotonic', side_effect=count()),
              patch.object(transfer, 'send_raw', side_effect=send) as writes):
            final, _ = transfer.transit_steps(controller, plan, measured.copy(), lambda: (measured.copy(), None),
                                              replan_hold=replan)
        self.assertEqual(final, next_goal)
        self.assertEqual(writes.call_count, 1)

    def test_second_blocked_route_can_replan_without_repeating_a_failed_tap(self):
        start = dict.fromkeys(JOINTS, 100)
        tight = [[.5, *(1. for _ in JOINTS)]]
        plan = dict(phase='carry', start=start, goals=[start | {'wrist_flex': 101}],
                    transit_clearance_rows=[tight, tight])
        other = plan | {'goals': [start | {'elbow_flex': 101}]}
        clear = other | {'transit_clearance_rows': [[], []]}
        for final_plan in (clear, other):
            with self.subTest(clear=final_plan is clear):
                ctrl = SimpleNamespace(raw=dict, goal=start.copy(), elbow_tracking_ticks=8, shoulder_lift_tracking_ticks=8)
                routes = iter([other, final_plan])
                with (patch.object(transfer.time, 'monotonic', side_effect=count()),
                      patch.object(transfer, 'send_raw', side_effect=lambda c, goal, _: c.goal.update(goal)) as writes):
                    def execute():
                        return transfer.transit_steps(ctrl, plan, start, lambda: (ctrl.goal.copy(), None),
                                                      replan_hold=lambda raw, _: (next(routes), raw))
                    if final_plan is clear:
                        self.assertEqual(execute()[0], clear['goals'][0])
                        writes.assert_called_once()
                    else:
                        with self.assertRaisesRegex(transfer.JogFallback, 'same blocked'):
                            execute()
                        writes.assert_not_called()

    def test_landing_handoff_precedes_tap_that_would_take_feedback_outside(self):
        base = dict.fromkeys(JOINTS, 100)
        measured = base | {'elbow_flex': 103}
        target = base | {'elbow_flex': 102}
        coeff = [float(j == 'elbow_flex') for j in JOINTS]
        plan = dict(phase='carry', start=base, goals=[target], placement_approach_index=0,
                    transit_clearance_rows=[[[4, *coeff]], [[2, *coeff]]])
        ctrl = SimpleNamespace(raw=dict, goal=base, emit=lambda *a, **k: None)
        with patch.object(transfer, 'send_raw') as write:
            endpoint, hold = transfer.transit_steps(ctrl, plan, measured, lambda: self.fail('unexpected tap'))
        write.assert_not_called()
        self.assertEqual((endpoint, hold[-1]), (measured, base))

    def test_lowering_holds_if_full_encoder_response_would_leave_both_boxes(self):
        start = dict.fromkeys(JOINTS, 100)
        measured = start | {'shoulder_lift': 103}
        target = start | {'shoulder_lift': 102}
        coeff = [float(j == 'shoulder_lift') for j in JOINTS]
        rows = [[[4, *coeff]], [[2, *coeff]]]
        plan = dict(phase='lower', start=start, goals=[target], held_start=start,
                    transit_clearance_rows=rows, landing_centers=[start, target], landing_rows=rows)
        ctrl = SimpleNamespace(raw=dict, goal=start.copy(), elbow_tracking_ticks=8, shoulder_lift_tracking_ticks=8)
        with (patch.object(transfer.time, 'monotonic', side_effect=count()),
              patch.object(transfer, 'send_raw') as write,
              self.assertRaises(transfer.JoggerHandoff)):
            transfer.transit_steps(ctrl, plan, measured, lambda: (measured.copy(), None))
        write.assert_not_called()
