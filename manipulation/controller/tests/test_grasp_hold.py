"""Descent to ACT close with a stationary four-tick wrist residual."""
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from manipulation.controller import supervised_transfer as ctl
from robot_calibration.records import ARM, JOINTS


class GraspHoldTest(TestCase):
    def test_seated_miss_rejoins_across_multiple_taps_without_moving_the_jaw(self):
        held = dict.fromkeys(JOINTS, 100)
        actual = held | {'wrist_roll': 102, 'shoulder_pan': 102, 'gripper': 108}
        bounds = dict.fromkeys(JOINTS, (0, 4095))
        ctrl = SimpleNamespace(raw=dict, goal=held.copy(), emit=Mock(), path_contains=None,
                               arm=SimpleNamespace(recovery=SimpleNamespace(bounds=bounds)))
        # Two independent residuals. The full hold can qualify only after both shrink.
        hold = ctl.GraspHold(held, lambda lo, hi: not (
            lo['wrist_roll'] < 102 or lo['shoulder_pan'] < 102), lambda *poses: True)
        hold.closing = True
        writes = []
        def cycle(*, return_check=None):
            check = return_check or hold.contains
            if not check(actual, ctrl.goal):
                raise ctl.placement_guards.CheckedPathDeparture(actual, ctrl.goal)
            return actual.copy(), None
        def send(_, target, raw):
            self.assertTrue(ctrl.path_contains(raw, ctrl.goal, target))
            ctrl.goal = target.copy()
            writes.append(target)
        with patch.object(ctl, 'send_raw', side_effect=send):
            self.assertEqual(hold.prepare_lift(ctrl, cycle), actual)
        self.assertGreater(len(writes), 1)
        self.assertTrue(all(g['gripper'] == 100 and g['elbow_flex'] == 100 for g in writes))
        hold.check(actual, ctrl.goal)

    def test_seated_hold_waits_for_a_cleared_return_and_honors_operator_stop(self):
        held = dict.fromkeys(JOINTS, 100)
        missed = held | {'shoulder_pan': 102}
        hold = ctl.GraspHold(held, lambda lo, hi: hi['shoulder_pan'] - lo['shoulder_pan'] <= 1,
                             lambda *poses: all(p['shoulder_pan'] <= 102 for p in poses))
        hold.closing = True
        ctrl = SimpleNamespace(raw=dict, goal=held, emit=Mock(),
                               arm=SimpleNamespace(recovery=SimpleNamespace(bounds=dict.fromkeys(ARM, (0, 4095)))))
        miss = ctl.placement_guards.CheckedPathDeparture(missed, held)
        with patch.object(ctl, 'send_raw') as write:
            for outcome in ((held, None), InterruptedError('operator stop')):
                cycle = Mock(side_effect=[(missed, None)] * 4 + [outcome])
                if isinstance(outcome, InterruptedError):
                    with self.assertRaises(InterruptedError):
                        hold.recover_close(ctrl, miss, cycle, seated=True)
                else:
                    self.assertEqual(hold.recover_close(ctrl, miss, cycle, seated=True), held)
                self.assertEqual(cycle.call_count, 5)
            write.assert_not_called()

    def test_clamp_correction_requires_clearance_for_overshoot(self):
        held = dict.fromkeys(JOINTS, 100)
        actual = held | {'shoulder_lift': 102, 'gripper': 106}
        def clearance(*poses):
            return all(p['shoulder_lift'] <= 102 for p in poses)
        hold = ctl.GraspHold(held, lambda lo, hi: hi['shoulder_lift'] - lo['shoulder_lift'] <= 1, clearance)
        hold.closing = True
        ctrl = SimpleNamespace(raw=dict, goal=held.copy(), emit=Mock(),
                               arm=SimpleNamespace(recovery=SimpleNamespace(bounds=dict.fromkeys(ARM, (0, 4095)))))
        reread = Mock(return_value=(actual, None))
        with patch.object(ctl, 'send_raw') as write, self.assertRaisesRegex(ctl.JoggerHandoff, 'No checked clamp correction'):
            hold.recover_close(ctrl, ctl.placement_guards.CheckedPathDeparture(actual, held), reread)
        reread.assert_called_once()
        write.assert_not_called()
        self.assertEqual(ctrl.goal, held)

    def test_rejected_lift_taps_use_fresh_reads_and_smaller_steps(self):
        for case in ('two ticks', 'one tick', 'no clearance', 'pose changed', 'goal changed', 'feedback fault'):
            with self.subTest(case=case):
                self.check_lift_tap(case)

    def check_lift_tap(self, case):
        start = dict.fromkeys(JOINTS, 100)
        axis = 'shoulder_lift'
        measured, held = start.copy(), start.copy()
        ctrl = SimpleNamespace(raw=dict, goal=held, ik=SimpleNamespace(pose=lambda raw: np.eye(4)),
                               arm=SimpleNamespace(normalized_positions=dict), emit=Mock())
        # All candidate taps fit the travel corridor, but only the initial
        # hold fits the cached obstacle clearance at this anchor.
        cert = dict(travel_row_count=1, path_rows_m=[
            [.010, *[.0001 for j in JOINTS]],
            [0., *[.001 if j == axis else 0. for j in JOINTS]],
        ])
        plan = dict(start=start, held_start=start.copy(), goals=[start | {axis: 96}],
                    lift_regions=[(start, cert)], board_from_base=np.eye(4), tip=[0, 0, 0, 1])
        events = []

        def cycle():
            events.append('read')
            if events.count('query') == 1:
                if case == 'pose changed':
                    measured['shoulder_pan'] = 101
                elif case == 'goal changed':
                    ctrl.goal = held | {'wrist_roll': 101}
                elif case == 'feedback fault':
                    raise OSError('incomplete motor read')
            return measured.copy(), None

        attempts = []
        def screen(raw, goal, *, span):
            self.assertEqual(events[-1], 'read')
            events.append('query')
            step = held[axis] - span[0][axis] - ctl.STALL_OVERSHOOT_TICKS
            attempts.append((raw['shoulder_pan'], step))
            largest = {'two ticks': 2, 'one tick': 1, 'no clearance': 0}.get(case, 3)
            if step <= largest:
                return raw, {'certified_span': span}

        class FirstWrite(Exception):
            pass

        def send(_, target, raw):
            self.assertEqual(events[-1], 'read')
            self.assertEqual(raw, measured)
            self.assertEqual(target, held | {axis: held[axis] - attempts[-1][1]})
            raise FirstWrite

        expected = {'no clearance': (ctl.JoggerHandoff, 'No forward shoulder tap'),
                    'goal changed': (ctl.JoggerHandoff, 'Latched goals changed'),
                    'feedback fault': (OSError, 'incomplete motor read')}
        error, message = expected.get(case, (FirstWrite, ''))
        with (patch.object(ctl, 'send_raw', side_effect=send) as write,
              self.assertRaisesRegex(error, message)):
            ctl.lift_from_grasp(ctrl, plan, measured.copy(), cycle, screen)
        probes = {'two ticks': [(100, 3), (100, 2)],
                  'one tick': [(100, 3), (100, 2), (100, 1)],
                  'no clearance': [(100, 3), (100, 2), (100, 1)],
                  'pose changed': [(100, 3), (101, 3)]}
        self.assertEqual(attempts, probes.get(case, [(100, 3)]))
        self.assertEqual(write.call_count, int(case not in expected))
        self.assertEqual(held, start)

    def test_loaded_feedback_recovery_checks_pending_shoulder_response_without_writing(self):
        start = dict.fromkeys(JOINTS, 100)
        axis = 'shoulder_lift'
        sample = start.copy()
        def pose(raw):
            matrix = np.eye(4)
            matrix[2, 3] = (100 - raw[axis]) * .001
            return matrix
        ctrl = SimpleNamespace(raw=dict, raw_measured=start.copy(), goal=start.copy(), emit=Mock(),
                               ik=SimpleNamespace(pose=pose), arm=SimpleNamespace(normalized_positions=dict))
        cert = dict(travel_row_count=1, path_rows_m=[
            [.010, *[.0001 for j in JOINTS]],
            [0., *[.001 if j == 'shoulder_pan' else 0. for j in JOINTS]],
        ])
        plan = dict(start=start, held_start=start.copy(), goals=[start | {axis: 97}],
                    lift_regions=[(start, cert)], board_from_base=np.eye(4), tip=[0, 0, 0, 1])
        def feedback():
            if not ctrl.path_contains(sample, ctrl.goal):
                raise ctl.placement_guards.CheckedPathDeparture(sample, ctrl.goal)
            ctrl.raw_measured = sample.copy()
        ctrl.feedback = feedback
        def cycle():
            ctl.read_checked_feedback(ctrl, ctrl.path_contains)
            return ctrl.raw_measured.copy(), None
        def send(_, target, raw):
            ctrl.goal = target.copy()
            sample.update(target | {'shoulder_pan': 101})
        def screen(raw, goal, *, span=None):
            if span is None:
                span = [goal, raw]
            else:
                self.assertEqual(span, [start | {axis: 94}, start | {'shoulder_pan': 101}])
                self.assertFalse(ctrl.path_contains(raw, goal, goal))
                cycle()
            return raw, {'certified_span': span}
        with patch.object(ctl, 'send_raw', side_effect=send) as write:
            actual, result = ctl.lift_from_grasp(ctrl, plan, start, cycle, screen)
        self.assertEqual(write.call_count, 1)
        self.assertEqual(actual, sample)
        self.assertEqual(result[-1], start | {axis: 97})
        self.assertIn('automatic_path_recovered', [call.args[0] for call in ctrl.emit.call_args_list])

    def test_settling_exit_can_clear_on_fourth_distinct_pose(self):
        start = dict.fromkeys(JOINTS, 100)
        axis = 'shoulder_lift'
        held, measured = start.copy(), start.copy()
        def pose(raw):
            matrix = np.eye(4)
            matrix[2, 3] = (100 - raw[axis]) * .001
            return matrix
        ctrl = SimpleNamespace(raw=dict, goal=held, ik=SimpleNamespace(pose=pose), emit=Mock(),
                               arm=SimpleNamespace(normalized_positions=dict))
        cert = dict(path_rows_m=[[1., *[0.] * len(JOINTS)]])
        plan = dict(start=start, held_start=start.copy(), goals=[start | {axis: 94}],
                    lift_regions=[(start, cert)], board_from_base=np.eye(4), tip=[0, 0, 0, 1])
        def cycle():
            measured[axis] = max(held[axis], measured[axis] - 1)
            return measured.copy(), None
        def screen(raw, goal):
            if raw[axis] <= 95:
                return start, cert
        with patch.object(ctl, 'send_raw', side_effect=lambda _, target, raw: held.update(target)) as write:
            checked = Mock(side_effect=screen)
            actual, result = ctl.lift_from_grasp(ctrl, plan, measured.copy(), cycle, checked)
        self.assertEqual([call.args[0][axis] for call in checked.call_args_list], [98, 97, 96, 95])
        self.assertEqual(write.call_count, 2)
        self.assertEqual(actual, result[-1])

    def test_pad_rise_requires_clearance_across_the_loaded_exit(self):
        start = dict.fromkeys(JOINTS, 100)
        axis = 'shoulder_lift'
        actual = start.copy()
        held = start | {'gripper': 92}
        ctrl = SimpleNamespace(raw=dict, goal=held, emit=Mock(), arm=SimpleNamespace(normalized_positions=dict))
        def pose(raw):
            matrix = np.eye(4)
            matrix[2, 3] = (100 - raw[axis]) * .001
            return matrix
        ctrl.ik = SimpleNamespace(pose=pose)
        route = dict(start=start, held_start=held.copy(), goals=[start | {axis: 96}],
                     lift_regions=[(start, {'path_rows_m': [[1., *[0.] * len(JOINTS)]]})],
                     board_from_base=np.eye(4), tip=[0, 0, 0, 1])
        now = [0.]
        def cycle():
            now[0] += .1
            actual[axis] = held[axis]
            return actual.copy(), None
        def send(_, target, raw):
            self.assertTrue(ctrl.path_contains(raw, held, target))
            held.update(target)
        exit_check = Mock(return_value=None)
        with (patch.object(ctl, 'send_raw', side_effect=send),
              patch.object(ctl, 'time', monotonic=lambda: now[0]),
              self.assertRaisesRegex(ctl.JoggerHandoff, 'without verified board separation')):
            ctl.lift_from_grasp(ctrl, route, actual.copy(), cycle, exit_check)
        exit_check.assert_called_once_with(actual, held)
        self.assertEqual(actual[axis], 96)
        ctrl.emit.assert_not_called()

    def test_clamp_keeps_arm_goal_through_planning_and_jaw_taps(self):
        for drift in ('inside', 'outside', 'changed goal', 'loaded stop', 'lift', 'positive lift', 'stationary lift'):
            with self.subTest(drift=drift):
                self.run_close(drift)

    def test_planning_miss_restarts_from_new_feedback_at_each_pickup_handoff(self):
        for phase in ('clamp', 'test-lift', 'carry'):
            with self.subTest(phase=phase):
                self.run_close('lift', handoff_miss=phase)

    def run_close(self, drift, handoff_miss=None):
        # Both endpoints have a four-tick residual on the last recorded bench.
        actual = dict(zip(JOINTS, (1940, 1860, 2401, 2770, 1906, 2190), strict=True))
        held = dict(zip(JOINTS, (1938, 1858, 2398, 2766, 1905, 2190), strict=True))
        original = held.copy()
        arm = SimpleNamespace(operator=Mock(), recovery=SimpleNamespace(drift_ticks=2,
                              bounds=dict.fromkeys(JOINTS, (0, 4095))), send=Mock())
        arm.operator.event.return_value = None
        ctrl = SimpleNamespace(goal=held, raw=dict, limits={}, feedback=Mock(), arm=arm,
                               last_send=0., last_feedback=0., emit=Mock(return_value=True),
                               ik=SimpleNamespace(profile={}, robot=SimpleNamespace(joints=[{'origin': np.eye(4)}] * 6)))
        for key in ('shoulder_lift_tracking_ticks', 'elbow_tracking_ticks'):
            setattr(ctrl, key, 8)
        now = [0.]
        ctrl.clock = lambda: now[0]
        arm.normalized_positions = dict
        axis = 'shoulder_lift'
        direction = 1 if drift == 'positive lift' else -1
        def pose(measured):
            matrix = np.eye(4)
            matrix[2, 3] = direction * .001 * measured[axis]
            return matrix
        ctrl.ik.pose = pose
        lift_start = {}
        if drift == 'stationary lift':
            arm.operator.event.side_effect = lambda _: 'stop' if lift_start and now[0] > 300 else None

        def sleep(seconds):
            now[0] += seconds

        def read():
            ctrl.last_feedback = now[0]
            return actual.copy()
        # A nonzero wrist bound tests both the spatial proof and subsequent drift.
        cert = {'path_rows_m': [[.010, *[.001 if j == 'wrist_roll' else 0 for j in JOINTS]]]}
        clearance = dict(minima={'arm_board': {'gap_mm': 4.}})

        ctrl.raw_measured = actual.copy()
        attempts = []
        injected = False
        def poll_registers():
            if ctrl.path_contains and not ctrl.path_contains(actual, held):
                raise ctl.placement_guards.CheckedPathDeparture(actual, held)
            ctrl.raw_measured = actual.copy()

        def plan(request, directory, cycle, **options):
            first = request['start']
            nonlocal injected
            if request['phase'] == handoff_miss:
                attempts.append(request['start'].copy())
                if not injected:
                    injected = True
                    actual['shoulder_pan'] += 1
                    # Inject a persistent guard departure at the planning poll.
                    def after_miss():
                        ctrl.feedback.side_effect = poll_registers
                        raise ctl.placement_guards.CheckedPathDeparture(actual, held)
                    ctrl.feedback.side_effect = after_miss
                    cycle()
                    self.fail('Discard the stale plan')
                self.assertEqual(request['start'], actual)
            if request['phase'] == 'carry':
                result = dict(phase='carry', start=first, goals=[first.copy()], clearance=clearance,
                              transit_clearance_rows=[cert, cert], travel_held_start=held.copy())
                return result
            if request['phase'] == 'test-lift-clearance':
                self.assertEqual(options, {'optional_route': True})
                if handoff_miss == 'carry' and 'span' not in request:
                    span = [{j: f(first[j], held[j]) for j in JOINTS} for f in (min, max)]
                    return {'region': (first, {'certified_span': span})}
                if 'span' in request:
                    self.assertIn('lift_exit_origin', request)
                    return {'region': (first, {'certified_span': request['span']})}
                return {'region': (first, cert)}
            if request['phase'] == 'descend':
                if drift == 'lift':
                    actual['shoulder_pan'] += 2  # Fresh entry still fits the checked descent box.
                return dict(start=first, goals=[first | {'wrist_flex': first['wrist_flex'] - 1}],
                            clearance=clearance, descent_range=dict(clearance_rows=[cert], tolerance_m=.003,
                            local_points=[[0, 0, 0]], base_targets=[[0, 0, 0]]))
            if request['phase'] == 'test-lift':
                lift_start.update(first)
                self.assertEqual(request['held']['gripper'], 2082)
                self.assertEqual(request['held']['elbow_flex'], original['elbow_flex'])
                self.assertEqual(request['clamped_at'], actual)
                return dict(start=first, goals=[first | {axis: first[axis] + direction * 5}], clearance=clearance,
                            held_start=request['held'], lift_regions=[[first, cert]], tip=[0, 0, 0, 1],
                            board_from_base=np.eye(4))
            self.assertEqual(request['held'], original)
            actual['wrist_roll'] = 1901 if drift != 'outside' else 1888
            if drift == 'changed goal':
                held['wrist_flex'] += 1
            cycle()  # Feedback while planning must retain the descent proof.
            ticks = (2188, 2186) if drift in ('inside', 'outside', 'changed goal') else range(2188, 2070, -2)
            goals = [first | {'gripper': tick} for tick in ticks]
            return dict(start=first, goals=goals, held_start=original, clamp_centers=[first, *goals],
                        clamp_rows=[cert] * (len(goals) + 1), clearance=clearance)

        writes = []

        def send(_, target, raw, *, decision_current=None):
            self.assertTrue(ctrl.path_contains(raw, held, target))
            if target['gripper'] != held['gripper']:
                self.assertEqual(target | {'gripper': original['gripper']}, original)
                writes.append(target['gripper'])
            else:
                self.assertEqual((target['gripper'], target['elbow_flex']), (2082, original['elbow_flex']))
                if lift_start:
                    self.assertEqual(target | {axis:held[axis]}, held)
                    if drift != 'stationary lift':
                        actual[axis] = target[axis]
            held.update(target)
            actual['gripper'] = max(target['gripper'], 2090)
            ctrl.last_send = now[0]

        def actor(poll):
            if held['gripper'] <= 2082:
                return {'intent': 'hold'}
            return {'intent': 'close', 'close_step': .5}

        phases = [('descend', ''), ('clamp', '')]
        if drift in ('lift', 'positive lift', 'stationary lift'):
            phases.append(('test-lift', ''))
        if handoff_miss == 'carry':
            phases.append(('carry', ''))
        with (patch.object(ctl, 'SQUARE_PHASES', phases),
              patch.object(ctl, 'grasp_pose_error', return_value=.0018),
              patch('manipulation.calibration.mapping_arrays', return_value=(np.ones(len(ARM)), None)),
              patch.object(ctl, 'time', monotonic=ctrl.clock, sleep=sleep),
              patch.object(ctl, 'plan_phase', side_effect=plan), patch.object(ctl, 'send_raw', side_effect=send)):
            result = ctl.run(ctrl, Mock(), Path('.'), dict(game_total=1, square_transfer=True), [],
                             {'calibration': {'gripper': {'range_min': 2047, 'range_max': 3092}}}, {}, read,
                             aligned_pickup=True, act_close=actor, act_place=Mock())
        if handoff_miss:
            self.assertEqual(len(attempts), 2)
            self.assertNotEqual(attempts[0], attempts[1])
            self.assertTrue(any(c.args[0] == 'automatic_handoff_replan' for c in ctrl.emit.call_args_list))
        detected = any(c.args[0] == 'automatic_clamp_detected' for c in ctrl.emit.call_args_list)
        if drift in ('lift', 'positive lift', 'stationary lift'):
            self.assertTrue(detected)
            self.assertTrue(lift_start)
            self.assertEqual(result, 3 if drift == 'stationary lift' else 0)
            measured_lift = any(c.args[0]=='automatic_test_lift_height' for c in ctrl.emit.call_args_list)
            self.assertEqual(measured_lift, drift != 'stationary lift')
        elif drift == 'loaded stop':
            self.assertEqual(result, 0)
            self.assertTrue(detected)
            self.assertEqual(writes[-1], 2082)
            arm.send.assert_called_with(original | {'gripper': 2082})
        else:
            self.assertEqual(result, ctl.JOGGER_HANDOFF)
            self.assertEqual(writes, [2188, 2186] if drift == 'inside' else [])
            self.assertFalse(detected)
        self.assertIsNone(ctrl.path_contains)

    def test_rejects_mixed_settlement_and_uncertified_close(self):
        raw = dict.fromkeys(JOINTS, 100)
        held = raw | {'wrist_roll': 104, 'wrist_flex': 96}
        visited = []

        def mixed(low, high):
            visited.append((low, high))
            return sum(high[j] - low[j] for j in ('wrist_roll', 'wrist_flex')) < 8

        hold = ctl.GraspHold(held, mixed, lambda *poses: True)
        with self.assertRaises(ctl.JoggerHandoff):
            hold.check(raw, held)
        self.assertEqual(visited[0], (raw | {'wrist_flex': 96}, raw | {'wrist_roll': 104}))
        with self.assertRaisesRegex(ctl.JoggerHandoff, 'Missing clearance'):
            hold.begin_close(dict(start=held, goals=[held | {'gripper': 98}]), held, held, None)
