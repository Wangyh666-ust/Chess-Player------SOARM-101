"""Jaw-only confirmation at the R7 d4 stop, with modeled responses after that point."""
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from manipulation.controller import supervised_transfer as transfer
from robot_calibration.records import JOINTS


class D4ConfirmClose(TestCase):
    def exercise(self, responses, *, measured=2096, held=2088, intent='close', floor=2080,
                 allow_test_lift=False):
        goal = dict(zip(JOINTS, (1930, 1871, 2385, 2820, 1904, held), strict=True))
        actual = goal | {'shoulder_lift': 1874, 'gripper': measured}
        self.writes = []
        controller = SimpleNamespace(raw=dict, goal=goal, last_send=0., last_feedback=.3,
                                     arm=Mock(), emit=Mock())
        controller.clock = lambda: controller.last_feedback

        def write(target):
            self.assertEqual(target | {'gripper': held}, goal)
            self.writes.append(target['gripper'])
            controller.goal = target
            controller.last_send = controller.clock()

        controller.arm.send.side_effect = write

        def cycle():
            controller.last_feedback += .1
            if self.writes:
                response = responses[len(self.writes)-1]
                actual['gripper'] = response(controller.last_feedback) if callable(response) else response
            return actual.copy(), None

        with patch.object(transfer, 'send_raw', side_effect=lambda _, target, __: write(target)):
            return transfer.confirm_d4_close(controller, cycle, actual.copy(), 2188, floor,
                                             loaded=intent == 'close', intent=intent, allow_test_lift=allow_test_lift)

    def test_stationary_nine_tick_stop_qualifies_only_for_a_supervised_test_lift(self):
        # Two writes and 101 identical settle readings from session1-reference-bench-t8ftokzy.
        _, actual, result = self.exercise([2093, 2093], measured=2094, held=2086, intent='hold',
                                          allow_test_lift=True)
        self.assertEqual((actual['gripper'], result, self.writes), (2093, transfer.TEST_LIFT_ONLY, [2084, 2084]))
        with self.assertRaisesRegex(transfer.TaskCheck, 'within 10 s'):
            self.exercise([2093, 2093], measured=2094, held=2086, intent='hold')

    def test_r7_unchanged_wide_after_additional_tap(self):
        with self.assertRaisesRegex(transfer.JogFallback, '2096'):
            self.exercise([2096])
        self.assertEqual(self.writes, [2086])

    def test_session1_confirmed_stop_at_2094(self):
        # Recorded confirmation writes and reads from session1-d4-b5-supervised-epDRTXc0.
        goal, actual, confirmed = self.exercise([2094, 2094], measured=2096, held=2088, intent='hold')
        self.assertTrue(confirmed)
        self.assertEqual((goal['gripper'], actual['gripper']), (2086, 2094))
        self.assertEqual(self.writes, [2086, 2086])

    def test_r7_closes_then_confirms_new_position(self):
        _, actual, confirmed = self.exercise([2092, 2092])
        self.assertTrue(confirmed)
        self.assertEqual(actual['gripper'], 2092)
        self.assertEqual(self.writes, [2086, 2086])

    def test_continued_travel_cannot_authorize_lift(self):
        with self.assertRaisesRegex(transfer.JogFallback, 'lost its loaded stop'):
            self.exercise([2092, lambda t: max(2086, 2091 - int(max(0., t - 1.) * 10))])
        self.assertEqual(self.writes, [2086, 2086])

    def test_r25_settles_after_two_different_reads_without_another_close(self):
        goal, actual, confirmed = self.exercise([2093, 2092], measured=2094, held=2086, intent='hold')
        self.assertTrue(confirmed)
        self.assertEqual((goal['gripper'], actual['gripper']), (2084, 2092))
        self.assertEqual(self.writes, [2084, 2084])

    def test_settling_allows_adjacent_loaded_readings_across_the_full_window(self):
        def jitter(t):
            return 2091 + int(t * 10) % 2
        _, measured, confirmed = self.exercise([2093, jitter], measured=2094, held=2086)
        self.assertTrue(confirmed)
        self.assertIn(measured['gripper'], (2091, 2092))
        self.assertEqual(self.writes, [2084, 2084])

    def test_hold_confirmed_by_write_at_already_loaded_width(self):
        self.exercise([2091], measured=2091, held=2083, intent='hold')
        self.assertEqual(self.writes, [2083])

    def test_hold_with_room_takes_one_small_close(self):
        self.exercise([2092], measured=2092, held=2086, intent='hold')
        self.assertEqual(self.writes, [2084])

    def test_matching_unloaded_positions_do_not_qualify(self):
        with self.assertRaisesRegex(transfer.JogFallback, 'without a qualified loaded'):
            self.exercise([2088, 2088], measured=2090, held=2090, intent='hold')
        self.assertEqual(self.writes, [2088, 2088])

    def test_floor_is_respected(self):
        with self.assertRaisesRegex(transfer.JogFallback, '2096'):
            self.exercise([2096], floor=2087)
        self.assertEqual(self.writes, [2087])

    def test_last_tick_can_settle_without_a_third_write(self):
        _, actual, confirmed = self.exercise([2093, lambda t: 2092 if t >= 8.5 else 2093],
                                             measured=2094, held=2086, allow_test_lift=True)
        self.assertIs(confirmed, True)
        self.assertEqual(actual['gripper'], 2092)
        self.assertEqual(self.writes, [2084, 2084])

    def test_single_narrow_read_does_not_confirm_a_grip(self):
        with self.assertRaisesRegex(transfer.JogFallback, 'within 10 s'):
            self.exercise([2093, lambda t: 2092 if 8.5 <= t < 8.65 else 2093],
                          measured=2094, held=2086, allow_test_lift=True)
        self.assertEqual(self.writes, [2084, 2084])

    def test_initial_missed_taps_wait_only_at_the_old_stall(self):
        # The recorded jaw stayed at 2190 through 2185. Responses beyond
        # that point are synthetic: either delayed travel or continued stall.
        for catches_up in (True, False):
            with self.subTest(catches_up=catches_up):
                actual = dict(zip(JOINTS, (1941, 1862, 2398, 2769, 1906, 2190), strict=True))
                start = actual.copy()
                ticks = [2188, 2186, 2185, 2183, 2181, 2179]
                route = dict(start=start, goals=[start | {'gripper': tick} for tick in ticks])
                keys = Mock()
                keys.event.side_effect = lambda _: 'stop' if now > 40 else None
                ctrl = SimpleNamespace(raw=dict, goal=start.copy(), limits={}, feedback=Mock(),
                    arm=SimpleNamespace(operator=keys, recovery=SimpleNamespace(drift_ticks=2)),
                    emit=Mock(return_value=True), last_send=0., last_feedback=0.)
                now = 0.
                writes = []
                def sleep(duration):
                    nonlocal now
                    now += duration
                def write(_, goal, measured, *, decision_current=None):
                    ctrl.goal = goal.copy()
                    ctrl.last_send = now
                    writes.append(goal['gripper'])
                    if goal['gripper'] < 2182:
                        raise InterruptedError('Observed the first resumed tap')
                def feedback():
                    ctrl.last_feedback = now
                    if catches_up and ctrl.goal['gripper'] == 2182 and now - ctrl.last_send > 20:
                        actual['gripper'] = 2186
                    return actual.copy()
                ctrl.clock = lambda: now
                ctrl.arm.send = lambda target: write(ctrl, target, actual)
                with (patch.object(transfer, 'SQUARE_PHASES', [('clamp', '')]),
                      patch.object(transfer, 'plan_phase', return_value=route),
                      patch.object(transfer, 'send_raw', side_effect=write),
                      patch.object(transfer, 'time', monotonic=ctrl.clock, sleep=sleep)):
                    result = transfer.run(ctrl, Mock(), Path('.'), dict(game_total=1, square_transfer=True), [],
                        {'calibration': {'gripper': {'range_min': 2047, 'range_max': 3092}}}, {}, feedback,
                        aligned_pickup=True, act_close=lambda poll: {'intent': 'close', 'close_step': .5},
                        act_place=Mock())
                self.assertEqual(writes, [2188, 2186, 2185, 2183, 2182, 2182] + ([2181] if catches_up else []))
                names = [c.args[0] for c in ctrl.emit.call_args_list]
                self.assertNotIn('automatic_clamp_detected', names)
                self.assertEqual(result, 3)

    def test_hold_at_start_and_free_motion_beyond_the_act_goal(self):
        for close_requested in (False, True):
            with self.subTest(close_requested=close_requested):
                start = dict.fromkeys(JOINTS, 2100)
                ticks = [2098, 2096, 2094]
                route = dict(start=start, goals=[start | {'gripper': t} for t in ticks])
                keys = Mock()
                keys.event.side_effect = lambda _: 'stop' if now > 40 else None
                ctrl = SimpleNamespace(raw=dict, goal=start.copy(), limits={}, feedback=Mock(),
                    arm=SimpleNamespace(operator=keys, recovery=SimpleNamespace(drift_ticks=2)),
                    emit=Mock(return_value=True), last_send=0., last_feedback=0.)
                now = 0.
                writes = []
                queries = []
                wrist = SimpleNamespace(connection_generation=0, latest_sample=(0, 0), last_frame=0.)
                side = SimpleNamespace(origin=0., latest_sample=(0, 0))
                video = SimpleNamespace(check=lambda: None, cameras={'wrist': wrist})

                def sleep(duration):
                    nonlocal now
                    now += duration
                    wrist.last_frame = now
                    side.latest_sample = (0, now)

                def feedback():
                    ctrl.last_feedback = now
                    return ctrl.goal.copy()

                def write(_, goal, measured, *, decision_current=None):
                    ctrl.goal = goal.copy()
                    ctrl.last_send = now
                    self.assertTrue(decision_current())
                    writes.append(goal['gripper'])
                    if len(writes) == 1:
                        wrist.connection_generation += 1

                def actor(poll):
                    queries.append(ctrl.goal['gripper'])
                    return dict(intent='close' if close_requested and not writes else 'hold', close_step=.25,
                                observation_time=now, camera_generations={'wrist': wrist.connection_generation})

                ctrl.clock = lambda: now
                with (patch.object(transfer, 'SQUARE_PHASES', [('clamp', '')]),
                      patch.object(transfer, 'plan_phase', return_value=route),
                      patch.object(transfer, 'send_raw', side_effect=write),
                      patch.object(transfer, 'time', monotonic=ctrl.clock, sleep=sleep)):
                    code = transfer.run(ctrl, video, Path('.'), dict(game_total=1, square_transfer=True), [],
                        {'calibration': {'gripper': {'range_min': 2000, 'range_max': 3600}}}, {},
                        feedback, aligned_pickup=True, act_close=actor, act_place=Mock(), side_camera=side)
                self.assertEqual(writes, ticks if close_requested else [])
                if close_requested:
                    # The initial ACT close spans two taps. The wrist reconnected
                    # after tap one, so obtaining a new decision precedes tap two.
                    self.assertEqual(queries[:2], [2100, 2098])
                self.assertEqual(code, transfer.JOGGER_HANDOFF if close_requested else 3)
                self.assertFalse(any(c.args[0] == 'automatic_clamp_detected' for c in ctrl.emit.call_args_list))

    def test_square_transfer_reissues_close_until_two_post_write_widths_match(self):
        actual = dict.fromkeys(JOINTS, 2108)
        keys = Mock()
        keys.event.return_value = None
        ctrl = SimpleNamespace(raw=dict, goal=actual.copy(), limits={}, feedback=Mock(),
                               elbow_tracking_ticks=8, shoulder_lift_tracking_ticks=8,
                               arm=SimpleNamespace(operator=keys, recovery=SimpleNamespace(drift_ticks=2)),
                               emit=Mock(return_value=True), last_send=0., last_feedback=0.)
        clock = [0.]
        ctrl.clock = lambda: clock[0]
        ctrl.arm.normalized_positions = dict
        def pose(raw):
            matrix = np.eye(4)
            matrix[2, 3] = (2108 - raw['shoulder_lift']) * .0025
            return matrix
        ctrl.ik = SimpleNamespace(pose=pose)

        holds = []
        repeated = []

        def actor(poll):
            if ctrl.goal['gripper'] > 2086:
                return {'intent': 'close', 'close_step': .5}
            holds.append(ctrl.goal['gripper'])
            return {'intent': 'hold'}

        def feedback():
            ctrl.last_feedback = clock[0]
            return actual.copy()

        def send(goal):
            ctrl.goal = goal.copy()
            ctrl.last_send = clock[0]
            actual.update(goal)
            actual['gripper'] = max(2096 if goal['gripper'] == 2086 else 2094, goal['gripper'])

        def repeat(goal):
            self.assertEqual(goal, ctrl.goal)
            before = actual['gripper']
            actual['gripper'] = 2095
            repeated.append((goal['gripper'], before, actual['gripper']))

        ctrl.arm.send = repeat
        phases = []

        def plan(request, directory, cycle, **options):
            phase = request['phase']
            phases.append(phase)
            if phase == 'carry':
                raise InterruptedError('End of offline check at carry planning')
            start = request['start']
            result = dict(start=start, clearance={'minima': {'arm_board': {'gap_mm': 4.}}})
            if phase == 'clamp':
                result['goals'] = [start | {'gripper': tick} for tick in range(2106, 2079, -2)]
            elif phase == 'test-lift-clearance':
                result['region'] = (start, {'path_rows_m': [[1., *[0.]*len(JOINTS)]]})
            else:
                cert = {'path_rows_m': [[1., *[0.]*len(JOINTS)]]}
                result.update(goals=[start | {'shoulder_lift': 2106}], lift_regions=[(start, cert)],
                              held_start=request['held'], board_from_base=np.eye(4), tip=[0, 0, 0, 1])
            return result

        def sleep(seconds):
            clock[0] += seconds

        with (patch.object(transfer, 'SQUARE_PHASES', [('clamp', ''), ('test-lift', ''), ('carry', '')]),
              patch.object(transfer, 'plan_phase', side_effect=plan),
              patch.object(transfer, 'send_raw', side_effect=lambda _, goal, __, **kw: send(goal)),
              patch.object(transfer, 'time', monotonic=ctrl.clock, sleep=sleep)):
            transfer.run(ctrl, Mock(), Path('.'), dict(game_total=1, square_transfer=True), [],
                         {'calibration': {'gripper': {'range_min': 2047, 'range_max': 3092}}}, {}, feedback,
                         aligned_pickup=True, act_close=actor, act_place=Mock())
        self.assertTrue(holds)
        self.assertEqual(repeated, [(2086, 2096, 2095), (2086, 2095, 2095)])
        detected, = [c.kwargs for c in ctrl.emit.call_args_list if c.args[0] == 'automatic_clamp_detected']
        self.assertEqual((detected['previous_ticks'], detected['raw']['gripper']), (2095, 2095))
        self.assertEqual(phases, ['clamp', 'test-lift', 'test-lift-clearance', 'carry'])
        keys.terminal.discard_pending.assert_not_called()
