"""Device-free checks for the staged transfer and its manual fallback."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from manipulation.controller import supervised_transfer as auto
from robot_calibration.collection.collect_robot_calibration import LeRobotArm
from manipulation.controller.visual_controller import JogController
from robot_calibration.records import ARM, JOINTS


class ElbowHoldCheck(TestCase):
    def exercise(self, event, elbow_drift=0):
        now = [0.]
        goal = auto.ELBOW_HOLD_REFERENCE
        keys = SimpleNamespace(terminal=SimpleNamespace(discard_pending=lambda: None),
                               notify=lambda _: None, event=lambda _: event if now[0] == 0 else None)
        arm = SimpleNamespace(operator=keys, recovery=SimpleNamespace(drift_ticks=2))
        controller = SimpleNamespace(arm=arm, goal=goal, raw=dict, feedback=lambda: None, emit=lambda *a, **kw: None)

        def sleep(seconds):
            now[0] += seconds

        def feedback():
            return goal | {'elbow_flex': goal['elbow_flex'] + (elbow_drift if now[0] > 1 else 0)}

        with (patch.object(auto.time, 'sleep', side_effect=sleep),
              patch.object(auto.time, 'monotonic', side_effect=lambda: now[0])):
            return auto.measure_elbow_hold(controller, feedback)

    def test_confirmed_hold_passes_at_two_ticks_and_fails_at_the_recorded_three(self):
        passed = self.exercise('next', elbow_drift=2)
        self.assertTrue(passed['hold_passed'])
        self.assertGreaterEqual(passed['samples_after_confirmation'], 50)
        failed = self.exercise('next', elbow_drift=3)
        self.assertFalse(failed['hold_passed'])
        self.assertIn('elbow_flex moved from 2390 to 2393 ticks', failed['reason'])

    def test_stopping_or_missing_confirmation_never_passes(self):
        for event in ('stop', None):
            result = self.exercise(event)
            self.assertFalse(result['hold_passed'])
            self.assertEqual(result['samples_after_confirmation'], 0)


class WristCheck(TestCase):
    def exercise(self, response, event='next', drift=0):
        start = auto.WRIST_CHECK_START.copy()
        keys = Mock()
        keys.event.side_effect = [event] + [None] * 25
        arm = SimpleNamespace(operator=keys, recovery=SimpleNamespace(drift_ticks=2))
        controller = SimpleNamespace(arm=arm, goal=start, raw=dict, raw_measured=start, emit=Mock(return_value=True))
        now = [0.]
        writes = []

        def feedback():
            controller.raw_measured = start if not writes else start | {
                'wrist_flex': response(writes[-1]['wrist_flex']), 'elbow_flex': start['elbow_flex'] + drift}

        def send(_controller, target, _actual):
            self.assertEqual({j for j in JOINTS if target[j] != controller.goal[j]}, {'wrist_flex'})
            writes.append(target)
            controller.goal = target

        def sleep(duration):
            now[0] += duration

        controller.feedback = feedback
        with (patch.object(auto, 'send_raw', side_effect=send), patch.object(auto.time, 'sleep', side_effect=sleep),
              patch.object(auto.time, 'monotonic', side_effect=lambda: now[0])):
            return auto.measure_wrist_check(controller)

    def test_wrist_check_reaches_goal_or_reproduces_the_recorded_stall(self):
        for response, passed in ((lambda target: target, True), (lambda _: 2789, False)):
            with self.subTest(passed=passed):
                result = self.exercise(response)
                self.assertEqual(result['commanded_wrist_ticks'], [2787, 2784])
                self.assertEqual(result['tracking_passed'], passed)
                self.assertEqual(result['reached_exact_target'], passed)
                self.assertEqual(result['final_error_ticks'], 0 if passed else 5)

    def test_wrist_check_stops_on_input_or_stationary_joint_drift(self):
        stopped = self.exercise(lambda n: n, event='stop')
        self.assertEqual(stopped['commanded_wrist_ticks'], [])
        drifted = self.exercise(lambda n: n, drift=3)
        self.assertEqual(drifted['commanded_wrist_ticks'], [2787])
        self.assertIn('stationary joint drifted', drifted['reason'])


class JoggerTap(TestCase):
    def test_expired_tap_refreshes_before_dispatch_only(self):
        raw = dict.fromkeys(JOINTS, 300)
        target = raw | {'elbow_flex': 297}
        for scenario in ('unchanged', 'moved', 'goal_changed', 'cancel', 'expired_again', 'policy_expired', 'uncertain_write'):
            with self.subTest(scenario=scenario):
                arm = Mock(spec=LeRobotArm)
                arm.recovery = SimpleNamespace(bounds=dict.fromkeys(JOINTS, (0, 4095)))
                arm.read.return_value = dict.fromkeys(JOINTS, 25.)
                arm.raw_positions.side_effect = lambda row: {j: round(12*v) for j, v in row.items()}
                arm.normalized_positions.side_effect = lambda row: {j: v/12 for j, v in row.items()}
                c = JogController(arm, dict.fromkeys(JOINTS, [0, 100]), Mock(), clock=lambda: .148)
                c.last_feedback = 0.
                c.raw_measured = raw
                if scenario == 'uncertain_write':
                    arm.send.side_effect = OSError('write failed')
                def refresh():
                    arm.send.assert_not_called()
                    if scenario == 'cancel':
                        raise InterruptedError
                    if scenario == 'goal_changed':
                        c.goal['wrist_roll'] += .25
                    if scenario != 'expired_again' or poll.call_count >= 4:
                        c.last_feedback = .148
                    if scenario == 'moved':
                        c.raw_measured = raw | {'shoulder_lift': 304}
                    return c.raw_measured, None
                poll = Mock(side_effect=refresh)
                clearance = Mock(return_value=True)
                def attempt():
                    auto.fresh_tap(c, target, raw, poll, contains=clearance,
                                   decision_current=lambda: scenario != 'policy_expired')
                if scenario in ('unchanged', 'expired_again'):
                    attempt()
                    clearance.assert_called_once_with(raw, raw, target)
                else:
                    error = {'moved': auto.RecheckTap, 'goal_changed': auto.JogFallback,
                             'cancel': InterruptedError,
                             'policy_expired': auto.RecheckTap, 'uncertain_write': OSError}[scenario]
                    with self.assertRaises(error):
                        attempt()
                self.assertEqual(poll.call_count, 4 if scenario == 'expired_again' else 1)
                self.assertEqual(arm.send.call_count, int(scenario in ('unchanged', 'expired_again', 'uncertain_write')))

    def test_clearance_check_can_expire_the_sample_before_the_write(self):
        raw = dict.fromkeys(JOINTS, 300)
        arm = Mock(spec=LeRobotArm)
        arm.recovery = SimpleNamespace(bounds=dict.fromkeys(JOINTS, (0, 4095)))
        arm.read.return_value = dict.fromkeys(JOINTS, 25.)
        arm.raw_positions.side_effect = lambda row: {j: round(12*v) for j, v in row.items()}
        arm.normalized_positions.side_effect = lambda row: {j: v/12 for j, v in row.items()}
        now = [0.]
        c = JogController(arm, dict.fromkeys(JOINTS, [0, 100]), Mock(), clock=lambda: now[0])
        c.raw_measured = raw
        for delay, expired_action in ((.15, False), (.251, False), (.02, True)):
            with self.subTest(delay=delay, expired_action=expired_action):
                now[0] = c.last_feedback = 0.
                c.goal = arm.normalized_positions(raw)
                arm.send.reset_mock()
                def clearance(*poses):
                    now[0] += delay
                    return True
                def refresh():
                    arm.send.assert_not_called()
                    c.last_feedback = now[0]
                    return raw, None
                poll = Mock(side_effect=refresh)
                def attempt():
                    auto.fresh_tap(c, raw | {'elbow_flex': 297}, raw, poll, contains=clearance,
                                   decision_current=lambda: not expired_action or now[0] == 0.)
                if expired_action:
                    with self.assertRaises(auto.RecheckTap):
                        attempt()
                    arm.send.assert_not_called()
                    poll.assert_not_called()
                else:
                    attempt()
                    poll.assert_called_once()
                    arm.send.assert_called_once()

    def test_planner_tap_matches_the_button_and_cannot_write_an_unchecked_pose(self):
        arm = Mock(spec=LeRobotArm)
        arm.recovery = SimpleNamespace(bounds=dict.fromkeys(JOINTS, (0, 4095)))
        arm.read.return_value = dict.fromkeys(JOINTS, 25.)
        arm.raw_positions.side_effect = lambda row: {j: round(12 * value) for j, value in row.items()}
        arm.normalized_positions.side_effect = lambda row: {j: ticks / 12 for j, ticks in row.items()}
        limits = {j: [-180, 180] for j in ARM} | {'gripper': [0, 100]}
        controller = JogController(arm, limits, Mock(), clock=lambda: 0.)
        previous = dict(controller.goal)
        actual = controller.raw(previous)
        controller.raw_measured = actual
        controller.feedback = Mock()
        controller.press('joint', 'elbow_flex', -1, .25)
        controller.release(finish_tap=True)
        controller.tick()
        manual = arm.send.call_args.args[0]
        controller.goal = previous
        arm.send.reset_mock()
        auto.send_raw(controller, actual | {'elbow_flex': 297}, actual)
        arm.send.assert_called_once_with(manual)
        self.assertIsNone(controller.input)
        with self.assertRaises(auto.JogFallback):
            auto.send_raw(controller, actual | {'elbow_flex': 294, 'shoulder_lift': 298}, actual)
        controller.raw_measured = actual | {'elbow_flex': 301}
        with self.assertRaisesRegex(auto.JogFallback, 'Position changed'):
            auto.send_raw(controller, actual | {'elbow_flex': 294}, actual)
        self.assertIsNone(controller.input)
        arm.send.assert_called_once()


class TransferGates(TestCase):
    def exercise(self, refuse_carry=False, slip=False, opening_deadband=0, arm_deadband=0, certify=True,
                 arm_axes=('shoulder_lift', 'wrist_flex'), certify_trim=False, arm_step=None,
                 descent_deadband=0, certify_descent=False, pause_choice=None, pause_drift=0,
                 narrow_last=False, game_demo=False, focused=False, stationary_drift=0,
                 pickup_wait=0, pickup_drift=0, elbow_releases_when_raised=False,
                 jaw_deadband=0, clamp_elbow_drift=0, stall_overshoot=0, pause_elbow_steps=(), pause_jaw_steps=(),
                 late_elbow_step=0, alignment_shift=None, descent_elbow_breakaway=0,
                 stall_shoulder_lift=False, partial_sweep_lift=False, sweep_clearance_joint=None,
                 review_test_lift=False, descent_overshoot=0, test_lift_deadband=0, descent_tail_unboxed=False):
        state = dict.fromkeys(JOINTS, 100)
        events = []
        wall = [0.]
        active = [None]
        consent = [game_demo or partial_sweep_lift or sweep_clearance_joint is not None]
        remaining = [2]
        paused = [False]
        elbow_steps = iter(pause_elbow_steps)
        jaw_steps = iter(pause_jaw_steps)
        stall_anchor = {}
        reads_after_elbow_lift = None

        class Keys:
            def __init__(self):
                self.terminal = SimpleNamespace(discard_pending=self.prompt)

            def prompt(self):
                remaining[0] = 2 + round(pickup_wait / auto.PERIOD)
                consent[0] = False

            def event(self, _):
                remaining[0] -= 1
                if remaining[0] != 0:
                    return None
                if active[0] == 'carry' and refuse_carry:
                    return 'setup_jog'
                if active[0] == 'test-lift' and review_test_lift and refuse_carry:
                    return 'stop'
                if paused[0] and pause_choice in ('setup_jog', 'stop'):
                    return pause_choice
                if game_demo and not consent[0]:
                    state['wrist_roll'] += pickup_drift
                consent[0] = True
                return 'next'

        def emit(name, **data):
            nonlocal reads_after_elbow_lift
            events.append((name, data))
            if name == 'automatic_stall_correction':
                stall_anchor.update(data['anchor'])
            if name == 'automatic_stall_lift':
                reads_after_elbow_lift = 0
            if name == 'automatic_tracking_paused':
                paused[0] = True
                state['shoulder_pan'] += pause_drift
            return True

        limits = {j: [-180, 180] for j in ARM} | {'gripper': [0, 100]}
        recovery = SimpleNamespace(drift_ticks=2, bounds=dict.fromkeys(JOINTS, (0, 4095)))
        arm = SimpleNamespace(operator=Keys(), recovery=recovery, normalized_positions=dict)
        ik = SimpleNamespace(pose=lambda row: {(2, 3): -row['shoulder_lift'] / 1000})
        controller = SimpleNamespace(arm=arm, ik=ik,
                                     elbow_tracking_ticks=None if sweep_clearance_joint == 'elbow_flex' else 8,
                                     shoulder_lift_tracking_ticks=None if sweep_clearance_joint == 'shoulder_lift' else 8,
                                     feedback=lambda: None,
                                     raw=dict, limits=limits, goal=dict(state), emit=emit, raw_measured=state)
        views = {view: SimpleNamespace(latest_sample=None) for view in ('fixed', 'wrist')}

        def camera_feedback():
            for view, camera in views.items():
                camera.latest_sample = (round(wall[0] / auto.PERIOD), wall[0], view)

        video = SimpleNamespace(check=camera_feedback, cameras=views)

        def send(_, goal, actual, *, decision_current=None):
            self.assertTrue(consent[0])
            self.assertEqual(actual, state)
            previous_goal = controller.goal
            changed = {j for j in JOINTS if goal[j] != previous_goal[j]}
            self.assertLessEqual(len(changed), 1)
            controller.goal = dict(goal)
            state.update(goal)
            if 'gripper' not in changed:
                state['gripper'] = actual['gripper']
            if active[0] == 'approach' and opening_deadband:
                if goal['gripper'] - actual['gripper'] < opening_deadband:
                    state['gripper'] = actual['gripper']
                self.assertLessEqual(goal['gripper'] - state['gripper'], auto.OPENING_TRACK_TICKS)
                events.append(('approach-write', dict(goal)))
            if active[0] == 'approach' and arm_deadband and not (paused[0] and pause_choice == 'next'):
                for axis in arm_axes:
                    error = goal[axis] - actual[axis]
                    raised_elbow = axis == 'elbow_flex' and elbow_releases_when_raised and actual['shoulder_lift'] < (
                        100 if partial_sweep_lift else 98)
                    if abs(error) < arm_deadband and not raised_elbow:
                        state[axis] = actual[axis]
                    elif arm_step is not None:
                        state[axis] = actual[axis] + max(-arm_step, min(arm_step, error))
                state['wrist_roll'] += stationary_drift
                if stall_overshoot and stall_anchor and changed == {'elbow_flex'} and goal['elbow_flex'] > stall_anchor['elbow_flex']:
                    state['elbow_flex'] = goal['elbow_flex'] + stall_overshoot
                    events.append(('stall-encoder', dict(state)))
                if (stall_overshoot and stall_anchor and changed == {'shoulder_lift'}
                        and goal['shoulder_lift'] < previous_goal['shoulder_lift']):
                    state['shoulder_lift'] = goal['shoulder_lift'] - stall_overshoot
                if partial_sweep_lift and 'shoulder_lift' in changed and goal['shoulder_lift'] < 100:
                    state['shoulder_lift'] = max(99, goal['shoulder_lift'])
                events.append(('approach-write', dict(goal)))
            if active[0] == 'descend' and descent_deadband:
                if abs(goal['wrist_flex'] - actual['wrist_flex']) < descent_deadband:
                    state['wrist_flex'] = actual['wrist_flex']
                state['wrist_flex'] -= descent_overshoot
                events.append(('descent-write', dict(goal)))
            if active[0] == 'descend' and descent_elbow_breakaway:
                error = actual['elbow_flex'] - goal['elbow_flex']
                self.assertLessEqual(abs(error), auto.APPROACH_TRIM_TICKS)
                if stall_shoulder_lift and stall_anchor and goal['shoulder_lift'] < stall_anchor['shoulder_lift']:
                    state['shoulder_lift'] = actual['shoulder_lift']
                if goal['elbow_flex'] == 98 and previous_goal['elbow_flex'] == 100:
                    state['elbow_flex'] = 102
                elif descent_elbow_breakaway >= 8 and changed == {'elbow_flex'} and goal['elbow_flex'] == 101:
                    state['elbow_flex'] = 104  # Recorded three-tick back-off overshoot.
                elif error >= descent_elbow_breakaway and changed == {'elbow_flex'}:
                    state['elbow_flex'] = actual['elbow_flex'] - 2
                else:
                    state['elbow_flex'] = actual['elbow_flex']
                events.append(('descent-write', dict(goal)))
            if active[0] == 'clamp' and 'gripper' in changed:
                state['gripper'] = max(90, goal['gripper'])
                if actual['gripper'] - goal['gripper'] < jaw_deadband:
                    state['gripper'] = actual['gripper']
                state['elbow_flex'] += clamp_elbow_drift
                events.append(('clamp-write', dict(goal)))
            if active[0] == 'test-lift':
                state['gripper'] = 84 if slip else 90
                if test_lift_deadband and abs(goal['elbow_flex'] - actual['elbow_flex']) < test_lift_deadband:
                    state['elbow_flex'] = actual['elbow_flex']
                if test_lift_deadband:
                    events.append(('test-lift-write', (goal['elbow_flex'], state['elbow_flex'])))
            if active[0] in ('carry', 'lower'):
                state['gripper'] = 90
            events.append(('write', active[0]))

        def planned(request, output, cycle):
            self.assertEqual(request['start'], state)
            phase = request['phase']
            active[0] = phase
            start = request['start']
            if phase == 'test-lift':
                events.append(('test-lift-plan', dict(start=start, held=controller.goal)))
            if phase == 'clamp':
                goals = [start | {'gripper': j} for j in range(start['gripper'] - 2, 77, -2)]
            elif phase == 'open':
                goals = [start | {'gripper': j} for j in range(start['gripper'] + 2, 101, 2)]
            elif phase == 'approach' and opening_deadband:
                goals = [start | {'gripper': j} for j in range(102, 113, 2)]
                goals.append(goals[-1] | {'shoulder_pan': start['shoulder_pan'] + 2})
            elif phase == 'approach' and arm_deadband:
                goals = []
                target = start
                ticks = (98, 96, 94, 92, 90, 88, 87) if narrow_last else range(98, 89, -2)
                for tick in ticks:
                    for joint in arm_axes:
                        target = target | {joint: tick}
                        goals.append(target)
                if narrow_last:
                    goals.append(target | {'wrist_flex': start['wrist_flex'] - 2})
            elif phase == 'descend' and alignment_shift is not None:
                if 'jaw_shift_mm' in request:
                    events.append(('aligned-plan', request['jaw_shift_mm']))
                moved = start | {'shoulder_pan': start['shoulder_pan'] + 2}
                upper = moved | {'shoulder_lift': start['shoulder_lift'] + 2}
                goals = [moved, upper, upper | {'wrist_flex': start['wrist_flex'] - 2}]
            elif phase == 'descend' and descent_deadband:
                goals = [start | {'wrist_flex': j} for j in (98, 96, 94)]
            elif phase == 'descend' and descent_elbow_breakaway:
                elbow = start | {'elbow_flex': 98}
                goals = [elbow, elbow | {'shoulder_lift': 103}]
            elif phase == 'test-lift' and test_lift_deadband:
                goals = [start | {'elbow_flex': start['elbow_flex'] - step} for step in (2, 4)]
            else:
                goals = [start | {'shoulder_pan': start['shoulder_pan'] + 2}]
            bounds = None
            if phase == 'approach' and arm_deadband:
                limit = auto.APPROACH_TRIM_TICKS if certify_trim else auto.APPROACH_TRACK_TICKS if certify else 0
                bounds = [limit] * len(goals)
                if focused:
                    bounds = [dict.fromkeys(ARM, auto.TRACK_TICKS) | {arm_axes[0]: auto.APPROACH_TRIM_TICKS}]
                    bounds *= len(goals)
                if narrow_last:
                    bounds[-1] = auto.APPROACH_TRACK_TICKS
            if phase == 'descend' and certify_descent:
                bounds = [auto.APPROACH_TRIM_TICKS] * len(goals)
                if descent_tail_unboxed:
                    bounds[-1] = 0
            if phase == 'descend' and descent_elbow_breakaway:
                bounds = [6, dict.fromkeys(ARM, 3) | {'shoulder_lift': 8}]
            if phase == 'descend' and alignment_shift is not None:
                bounds = [8, 6, 0]
            if phase == 'approach' and game_demo:
                goals.append(goals[-1] | {'wrist_flex': start['wrist_flex'] - 2})
                bounds = [auto.APPROACH_TRACK_TICKS, 0]
            return dict(start=start, goals=goals, approach_tracking_ticks=bounds,
                        clearance={'minima': {'arm_board': {'gap_mm': 2.0}}})

        def sleep(delay):
            wall[0] += delay

        def feedback():
            nonlocal reads_after_elbow_lift
            if reads_after_elbow_lift is not None:
                reads_after_elbow_lift += 1
                if reads_after_elbow_lift == 3:
                    state['elbow_flex'] += late_elbow_step
            if paused[0]:
                state['elbow_flex'] += next(elbow_steps, 0)
                state['gripper'] += next(jaw_steps, 0)
            return dict(state)

        def review(frames, _registration, poll, *, select_shift):
            self.assertEqual(frames, {'fixed': 'fixed', 'wrist': 'wrist'})
            events.append(('paired-review', (select_shift, state['wrist_flex'])))
            poll()
            return alignment_shift if select_shift else [0, 0]

        with (TemporaryDirectory() as temp, patch.object(auto, 'plan_phase', side_effect=planned),
              patch('manipulation.controller.pickup_alignment.review_open_jaws', side_effect=review),
              patch.object(auto, 'send_raw', side_effect=send),
              patch.object(auto.time, 'sleep', side_effect=sleep),
              patch.object(auto.time, 'monotonic', side_effect=lambda: wall[0]), patch('builtins.print')):
            trial = {'order': 1, 'game_total': 4} if game_demo else {'order': 1}
            sweep = None
            if partial_sweep_lift or sweep_clearance_joint is not None:
                sweep = planned(dict(start=dict(state), phase='approach'), Path(temp), None)
                if sweep_clearance_joint is not None:
                    sweep['goals'] = [state | {sweep_clearance_joint: tick} for tick in range(98, 81, -2)]
                    sweep['approach_tracking_ticks'] = [8] * len(sweep['goals'])
                sweep['visits'] = [dict(square='a8', index=len(sweep['goals']) - 1, height_mm=92)]
            code = auto.run(controller, video, Path(temp), trial, [], {'calibration': {}}, {}, feedback,
                            align_open_jaws=alignment_shift is not None, empty_sweep=sweep,
                            review_test_lift=review_test_lift)
        return code, events

    def test_only_confirmed_phases_write_and_all_can_finish(self):
        code, events = self.exercise()
        self.assertEqual(code, 0)
        self.assertEqual([detail['phase'] for event, detail in events if event == 'automatic_phase_complete'],
                         [phase for phase, _ in auto.PHASES])

    def test_jog_request_after_lift_prevents_carry(self):
        code, events = self.exercise(refuse_carry=True)
        self.assertEqual(code, 4)
        self.assertNotIn(('write', 'carry'), events)
        self.assertEqual(events[-1][1]['phase'], 'carry')

    def test_jaw_change_interrupts_the_lift_before_carry(self):
        code, events = self.exercise(slip=True)
        self.assertEqual(code, 4)
        self.assertNotIn(('write', 'carry'), events)
        self.assertEqual(events[-1][1]['phase'], 'test-lift')

    def test_clamp_takes_up_jaw_startup_lag_before_detecting_contact(self):
        code, events = self.exercise(game_demo=True, jaw_deadband=5, clamp_elbow_drift=3)
        self.assertEqual(code, 0)
        loaded, = [row for event, row in events if event == 'automatic_clamp_detected']
        self.assertEqual(loaded['travel_ticks'], 10)
        self.assertEqual(loaded['target']['gripper'], 82)
        lift, = [row for event, row in events if event == 'test-lift-plan']
        self.assertEqual(lift['held']['elbow_flex'], loaded['raw']['elbow_flex'])
        self.assertEqual(lift['start']['elbow_flex'], lift['held']['elbow_flex'])

    def test_jaw_without_travel_stops_before_any_lift_at_the_closing_limit(self):
        code, events = self.exercise(game_demo=True, jaw_deadband=9)
        self.assertEqual(code, 4)
        self.assertEqual(events[-1][1]['phase'], 'clamp')
        self.assertIn('Jaw stalled before closing', events[-1][1]['reason'])
        self.assertNotIn('automatic_clamp_detected', [event for event, _ in events])
        self.assertNotIn(('write', 'test-lift'), events)
        self.assertEqual([row['gripper'] for event, row in events if event == 'clamp-write'], [98, 96, 94, 92])

    def test_opening_takes_up_six_ticks_of_backlash_before_arm_travel(self):
        code, events = self.exercise(opening_deadband=6)
        self.assertEqual(code, 0)
        writes = [goal for event, goal in events if event == 'approach-write']
        self.assertTrue(all(row['shoulder_pan'] == 100 for row in writes[:-1]))
        self.assertEqual((writes[-1]['shoulder_pan'], writes[-1]['gripper']), (102, 112))

    def test_empty_opening_endpoint_pause_requires_settling_or_operator_jog(self):
        for choice, motion, expected in (('next', (1,), 0), ('setup_jog', (), auto.JOGGER_HANDOFF),
                                         ('next', (), 4), ('next', (-3,), 4)):
            with self.subTest(choice=choice, motion=motion):
                code, events = self.exercise(opening_deadband=7, pause_choice=choice, pause_jaw_steps=motion)
                self.assertEqual(code, expected)
                paused, = [r for e, r in events if e == 'automatic_tracking_paused']
                self.assertEqual((paused['raw']['gripper'], paused['goal']['gripper']), (108, 112))
                if code == 0:
                    resumed, = [r for e, r in events if e == 'automatic_tracking_resumed']
                    self.assertEqual(resumed['raw']['gripper'], 109)
                else:
                    self.assertFalse(any(r['shoulder_pan'] != 100 for e, r in events if e == 'approach-write'))

    def test_pinned_descent_elbow_keeps_the_operator_choice(self):
        code, events = self.exercise(game_demo=True, descent_elbow_breakaway=9, pause_choice='stop')
        self.assertEqual(code, 3)
        paused, = [r for e, r in events if e == 'automatic_tracking_paused']
        self.assertEqual(abs(paused['raw']['elbow_flex'] - paused['goal']['elbow_flex']), 8)
        self.assertNotIn('automatic_jogger_handoff', [e for e, _ in events])

    def test_persistent_opening_stall_stops_before_any_arm_waypoint(self):
        code, events = self.exercise(opening_deadband=9)
        self.assertEqual(code, 4)
        writes = [goal for event, goal in events if event == 'approach-write']
        self.assertTrue(all(goal['shoulder_pan'] == 100 for goal in writes))
        self.assertEqual(writes[-1]['gripper'], 108)

    def test_certified_approach_traverses_deadband_and_settles_before_descent(self):
        code, events = self.exercise(arm_deadband=6)
        self.assertEqual(code, 0)
        writes = list(dict.fromkeys(goal['shoulder_lift'] for event, goal in events
                                   if event == 'approach-write' and goal['shoulder_lift'] != 100))
        self.assertEqual(writes, [98, 96, 94, 92, 90, 88])
        last = next(detail for event, detail in events
                    if event == 'automatic_phase_complete' and detail['phase'] == 'approach')
        self.assertLessEqual(abs(last['raw']['shoulder_lift'] - 90), auto.TRACK_TICKS)

    def test_uncertified_approach_keeps_the_original_settle_limit(self):
        code, events = self.exercise(arm_deadband=6, certify=False)
        self.assertEqual(code, 4)
        self.assertNotIn(('write', 'descend'), events)
        self.assertIn('3 ticks', events[-1][1]['reason'])

    def test_certified_approach_will_not_write_past_its_tracking_box(self):
        code, events = self.exercise(arm_deadband=7)
        self.assertEqual(code, 4)
        writes = list(dict.fromkeys(goal['shoulder_lift'] for event, goal in events
                                   if event == 'approach-write' and goal['shoulder_lift'] != 100))
        self.assertEqual(writes, [98, 96, 94])
        self.assertNotIn(('write', 'descend'), events)

    def test_certified_approach_handles_pan_lag_as_well_as_wrist_lag(self):
        code, events = self.exercise(arm_deadband=6, arm_axes=ARM)
        self.assertEqual(code, 0)
        last = next(detail for event, detail in events
                    if event == 'automatic_phase_complete' and detail['phase'] == 'approach')
        self.assertTrue(all(abs(last['raw'][joint] - 90) <= auto.TRACK_TICKS for joint in ARM))

    def test_eight_tick_certified_box_allows_tap_without_a_six_tick_settle_gate(self):
        code, events = self.exercise(arm_deadband=8, arm_axes=('shoulder_pan',), certify_trim=True)
        self.assertEqual(code, 0)
        writes = [goal['shoulder_pan'] for event, goal in events if event == 'approach-write']
        self.assertEqual(writes[:4], [98, 96, 94, 92])

    def test_single_joint_clearance_allows_lag_only_on_that_axis(self):
        code, events = self.exercise(arm_deadband=8, arm_axes=('shoulder_pan',), focused=True)
        self.assertEqual(code, 0)
        code, events = self.exercise(arm_deadband=8, arm_axes=('shoulder_pan',), focused=True, stationary_drift=4)
        self.assertEqual(code, 4)
        self.assertEqual([phase for event, phase in events if event == 'write'], ['approach'])
        self.assertIn('wrist_roll 104', events[-1][1]['reason'])

    def test_lag_is_corrected_before_entering_the_narrower_box(self):
        code, events = self.exercise(arm_deadband=8, arm_axes=('shoulder_pan',), certify_trim=True,
                                     narrow_last=True)
        self.assertEqual(code, 0)
        trims = [row for event, row in events if event == 'automatic_approach_trim']
        self.assertTrue(any(row['target']['shoulder_pan'] == 84 and row['target']['wrist_flex'] == 100
                            for row in trims))

    def test_certified_trim_stops_if_the_pan_still_cannot_move_at_eight_ticks(self):
        code, events = self.exercise(arm_deadband=9, arm_axes=('shoulder_pan',), certify_trim=True)
        self.assertEqual(code, 4)
        writes = [goal['shoulder_pan'] for event, goal in events if event == 'approach-write']
        self.assertEqual(writes, [98, 96, 94, 92])
        self.assertIn('Approach correction did not settle', events[-1][1]['reason'])
        self.assertNotIn(('write', 'descend'), events)
        self.assertNotIn('automatic_tracking_resumed', [event for event, _ in events])

    def test_stable_certified_stall_can_handoff_without_rewriting_goals(self):
        code, events = self.exercise(arm_deadband=9, arm_axes=('shoulder_pan',), certify_trim=True,
                                     pause_choice='setup_jog')
        self.assertEqual(code, auto.JOGGER_HANDOFF)
        paused_at = next(i for i, (event, _) in enumerate(events) if event == 'automatic_tracking_paused')
        self.assertEqual(events[paused_at][1]['goal']['shoulder_pan'], 92)
        self.assertEqual(events[paused_at][1]['raw']['shoulder_pan'], 100)
        self.assertEqual([event for event, _ in events[paused_at + 1:]],
                         ['automatic_operator_confirmed', 'automatic_jogger_handoff'])

    def test_elbow_stall_can_unload_inside_the_checked_box_and_resume(self):
        code, events = self.exercise(arm_deadband=9, arm_axes=('elbow_flex',), certify_trim=True,
                                     elbow_releases_when_raised=True, stall_overshoot=3)
        self.assertEqual(code, 0)
        lift, = [row for event, row in events if event == 'automatic_stall_lift']
        self.assertEqual(lift['raw']['shoulder_lift'], lift['anchor']['shoulder_lift'] - auto.APPROACH_TRIM_TICKS)
        elbow_peak = max(row['elbow_flex'] for event, row in events if event == 'stall-encoder')
        self.assertEqual(elbow_peak, lift['anchor']['elbow_flex'] + auto.APPROACH_TRIM_TICKS)
        start = next(i for i, (event, _) in enumerate(events) if event == 'automatic_stall_correction')
        commands = [row for event, row in events[start:] if event == 'approach-write']
        self.assertEqual(min(row['shoulder_lift'] for row in commands), lift['raw']['shoulder_lift'] + 3)
        self.assertEqual(max(row['elbow_flex'] for row in commands), elbow_peak - 3)
        self.assertNotIn('automatic_tracking_paused', [event for event, _ in events])
        complete = next(row for event, row in events if event == 'automatic_phase_complete')
        self.assertEqual(complete['raw']['shoulder_lift'], 100)

    def test_larger_overshoot_still_trips_the_stall_correction_guard(self):
        code, events = self.exercise(arm_deadband=9, arm_axes=('elbow_flex',), certify_trim=True,
                                     elbow_releases_when_raised=True, stall_overshoot=4)
        self.assertEqual(code, 4)
        self.assertEqual(events[-1][1]['reason'], 'Feedback left the checked stall correction envelope')
        self.assertNotIn(('write', 'descend'), events)

    def test_sweep_can_retry_elbow_after_a_verified_partial_shoulder_lift(self):
        code, events = self.exercise(arm_deadband=9, arm_axes=('elbow_flex',), certify_trim=True,
                                     elbow_releases_when_raised=True, partial_sweep_lift=True)
        self.assertEqual(code, 0)
        lift, = [row for event, row in events if event == 'automatic_stall_lift']
        self.assertEqual(lift['raw']['shoulder_lift'] - lift['shoulder_goal'], 4)
        self.assertGreater(lift['wrist_lift_mm'], 0)
        self.assertIn('empty_sweep_arrival', [event for event, _ in events])

    def test_sweep_continues_until_the_checked_clearance_box_ends(self):
        for joint in ('elbow_flex', 'shoulder_lift'):
            with self.subTest(joint=joint):
                code, events = self.exercise(arm_deadband=99, arm_axes=(joint,), certify_trim=True,
                                             sweep_clearance_joint=joint)
                self.assertEqual(code, 4)
                advances = [row for event, row in events if event == 'empty_sweep_clearance_step']
                self.assertEqual([row['goal'][joint] for row in advances], [90, 88, 86, 84])
                self.assertTrue(all(row['raw'][joint] == 100 and row['clearance_anchor'][joint] == 92
                                    and row['lagging'] == [joint] for row in advances))
                self.assertFalse(any(row[joint] == 82 for event, row in events if event == 'approach-write'))

    def test_sweep_rechecks_feedback_against_certificates_selected_before_the_tap(self):
        base = dict.fromkeys(JOINTS, 100)
        start = base | {'elbow_flex': 99}
        goals = [base, base | {'shoulder_lift': 97},
                 base | {'shoulder_lift': 97, 'elbow_flex': 103},
                 base | {'shoulder_lift': 94, 'elbow_flex': 103},
                 base | {'shoulder_lift': 94, 'elbow_flex': 106}]
        sweep = dict(start=start, goals=goals, approach_tracking_ticks=[8] * 5,
                     visits=[dict(square='c8', height_mm=92, index=3),
                             dict(square='d8', height_mm=92, index=4)])
        for ending_elbow, endpoint_escape, expected in ((109, False, 0), (112, False, 4), (109, True, 4)):
            with self.subTest(ending_elbow=ending_elbow, endpoint_escape=endpoint_escape):
                raw = dict(start)
                writes, events = [], []

                def emit(event, **data):
                    events.append((event, data))
                    if endpoint_escape and event == 'empty_sweep_clearance_step' and data['waypoint_index'] == 3:
                        raw['elbow_flex'] = 112
                    return True

                controller = SimpleNamespace(arm=SimpleNamespace(operator=SimpleNamespace(event=lambda _: None)),
                    limits={}, goal=dict(start), raw=dict, raw_measured=raw, feedback=lambda: None,
                    elbow_tracking_ticks=None, shoulder_lift_tracking_ticks=None, emit=emit)
                response = iter([(106, 107), (106, 106), (107, 105), (ending_elbow, 105), (106, 94)])

                def send(_, goal, actual):
                    self.assertEqual(actual, raw)
                    self.assertEqual(goal, goals[len(writes)])
                    writes.append(goal)
                    controller.goal = goal
                    elbow, shoulder = next(response)
                    raw.update(goal, elbow_flex=elbow, shoulder_lift=shoulder)

                with (patch.object(auto, 'send_raw', side_effect=send),
                      patch.object(auto.time, 'sleep'), patch('builtins.print')):
                    code = auto.run(controller, SimpleNamespace(check=lambda: None), Path('.'), {}, [],
                                    {'calibration': {}}, {}, lambda: dict(raw), empty_sweep=sweep)
                self.assertEqual(code, expected)
                self.assertEqual(writes, goals if expected == 0 else goals[:4])
                if expected == 0:
                    transition = next(row for event, row in events
                                      if event == 'empty_sweep_clearance_step' and row['waypoint_index'] == 3)
                    self.assertEqual(transition['clearance_index'], 2)
                    misses = [row for event, row in events if event == 'empty_sweep_arrival_miss']
                    reached = [row['square'] for event, row in events if event == 'empty_sweep_arrival']
                    self.assertEqual([(row['square'], row['error_ticks']['shoulder_lift']) for row in misses],
                                     [('c8', -11)])
                    self.assertEqual(reached, ['d8'])
                else:
                    reason = 'Feedback left the checked sweep clearance box'
                    if endpoint_escape:
                        reason += ' at square endpoint'
                    self.assertEqual(events[-1][1]['reason'], reason)
                    self.assertFalse(any(event == 'empty_sweep_arrival_miss' for event, _ in events))

    def test_b8_elbow_tap_waits_for_shoulder_inside_a_certified_box(self):
        start = dict.fromkeys(JOINTS, 100)
        goals = [start | {'shoulder_lift': tick} for tick in (97, 94, 91)]
        goals.append(goals[-1] | {'elbow_flex': 103})
        sweep = dict(start=start, goals=goals, approach_tracking_ticks=[8] * len(goals),
                     visits=[dict(square='b8', height_mm=92, index=3)])
        for result in ('settled', 'stall', 'clearance exit'):
            with self.subTest(result=result):
                raw, events, writes = dict(start), [], []
                now = 0.

                def sleep(seconds):
                    nonlocal now
                    now += seconds

                def feedback():
                    if events and events[-1][0] == 'empty_sweep_elbow_wait':
                        self.assertEqual(writes, goals[:3])
                        if result == 'settled':
                            raw['shoulder_lift'] = 99
                        elif result == 'clearance exit':
                            raw['elbow_flex'] = 112

                controller = SimpleNamespace(arm=SimpleNamespace(operator=SimpleNamespace(event=lambda _: None)),
                    limits={}, goal=dict(start), raw=dict, raw_measured=raw, feedback=feedback,
                    elbow_tracking_ticks=None, shoulder_lift_tracking_ticks=None,
                    emit=lambda event, **data: events.append((event, data)) or True)

                def send(_, goal, actual):
                    self.assertEqual(goal, goals[len(writes)])
                    if goal['elbow_flex'] != start['elbow_flex']:
                        self.assertEqual(actual['shoulder_lift'], 99)
                        self.assertEqual(events[-1][0], 'empty_sweep_elbow_wait_complete')
                    writes.append(goal)
                    controller.goal = goal
                    raw.update(goal if len(writes) == 4 else goal | {'shoulder_lift': 103})

                with (patch.object(auto, 'send_raw', side_effect=send),
                      patch.object(auto.time, 'sleep', side_effect=sleep),
                      patch.object(auto.time, 'monotonic', side_effect=lambda: now), patch('builtins.print')):
                    code = auto.run(controller, SimpleNamespace(check=lambda: None), Path('.'), {}, [],
                                    {'calibration': {}}, {}, lambda: dict(raw), empty_sweep=sweep)
                wait, = [row for event, row in events if event == 'empty_sweep_elbow_wait']
                self.assertEqual(wait['raw']['shoulder_lift'] - wait['goal']['shoulder_lift'], 12)
                self.assertEqual(code, 0 if result == 'settled' else 4)
                self.assertEqual(writes, goals if result == 'settled' else goals[:3])
                if result == 'stall':
                    self.assertIn('did not settle before elbow tap', events[-1][1]['reason'])
                    self.assertIn('empty_sweep_shoulder_tap_blocked', [event for event, _ in events])
                elif result == 'clearance exit':
                    self.assertIn('left the checked sweep clearance box', events[-1][1]['reason'])

    def test_b8_shoulder_assist_taps_once_and_restores_the_planned_goal_before_elbow(self):
        start = dict.fromkeys(JOINTS, 100)
        cases = ((-1, 3, 'settled'), (1, 3, 'settled'), (-1, 2, 'settled'), (-1, 2, 'stall'), (-1, 3, 'overshoot'))
        for direction, size, result in cases:
            with self.subTest(direction=direction, size=size, result=result):
                first = start | {'shoulder_lift': 100 + 3 * direction}
                held = start | {'shoulder_lift': 100 + (8 - size) * direction}
                bumped = start | {'shoulder_lift': 100 + 8 * direction}
                elbow = held | {'elbow_flex': 103}
                sweep = dict(start=start, goals=[first, held, elbow], approach_tracking_ticks=[8] * 3,
                             visits=[dict(square='b8', height_mm=92, index=2)])
                raw, events, writes = dict(start), [], []
                now = 0.

                def sleep(seconds):
                    nonlocal now
                    now += seconds

                controller = SimpleNamespace(arm=SimpleNamespace(operator=SimpleNamespace(event=lambda _: None)),
                    limits={}, goal=dict(start), raw=dict, raw_measured=raw, feedback=lambda: None,
                    elbow_tracking_ticks=None, shoulder_lift_tracking_ticks=None,
                    emit=lambda event, **data: events.append((event, data)) or True)

                def send(_, goal, actual):
                    self.assertEqual(raw, actual)
                    writes.append(goal)
                    controller.goal = goal
                    if goal == elbow:
                        self.assertEqual(events[-1][0], 'empty_sweep_elbow_wait_complete')
                        raw.update(goal)
                    elif goal == bumped and result == 'overshoot':
                        raw['shoulder_lift'] = 100 + 12 * direction
                    elif len(writes) >= 3 and result == 'settled':
                        raw['shoulder_lift'] = 100 - 2 * direction
                    else:
                        raw['shoulder_lift'] = held['shoulder_lift'] - 9 * direction

                with (patch.object(auto, 'send_raw', side_effect=send),
                      patch.object(auto.time, 'sleep', side_effect=sleep),
                      patch.object(auto.time, 'monotonic', side_effect=lambda: now), patch('builtins.print')):
                    code = auto.run(controller, SimpleNamespace(check=lambda: None), Path('.'), {}, [],
                                    {'calibration': {}}, {}, lambda: dict(raw), empty_sweep=sweep)
                self.assertEqual(code, 0 if result == 'settled' else 4)
                expected = [first, held, bumped]
                if result == 'settled':
                    expected.extend((held, elbow))
                self.assertEqual(writes, expected)
                self.assertEqual([row['goal'] for event, row in events if event == 'empty_sweep_shoulder_tap'], [bumped])
                self.assertEqual([row['tap_ticks'] for event, row in events if event == 'empty_sweep_shoulder_tap'],
                                 [direction * size])
                if result != 'settled':
                    self.assertEqual(events[-1][0], 'automatic_check_failed')
                    self.assertIn('did not settle' if result == 'stall' else 'left the checked sweep clearance box',
                                  events[-1][1]['reason'])

    def test_coarse_sweep_uses_overlapping_boxes_and_preserves_the_endpoint(self):
        start = dict.fromkeys(JOINTS, 100)
        original = [('wrist_flex', 101), ('elbow_flex', 102), ('shoulder_lift', 103),
                    ('shoulder_pan', 102), ('shoulder_lift', 106), ('wrist_flex', 102)]
        goals = []
        for joint, tick in original:
            goals.append((goals[-1] if goals else start) | {joint: tick})
        sweep = dict(start=start, goals=goals, approach_tracking_ticks=[8] * len(goals),
                     visits=[dict(square='b8', height_mm=92, index=len(goals) - 1)])
        writes, events = [], []
        raw = dict(start)
        controller = SimpleNamespace(arm=SimpleNamespace(operator=SimpleNamespace(event=lambda _: None)),
            limits={}, goal=dict(start), raw=dict, raw_measured=raw, feedback=lambda: None,
            elbow_tracking_ticks=None, shoulder_lift_tracking_ticks=None,
            emit=lambda event, **data: events.append((event, data)) or True)

        def send(_, goal, actual):
            self.assertEqual(actual, raw)
            joint, = [joint for joint in ARM if goal[joint] != controller.goal[joint]]
            writes.append((joint, goal[joint]))
            controller.goal = goal
            raw.update(goal)
            if (joint, goal[joint]) == ('shoulder_lift', 106):
                raw[joint] = 109  # Outside the planning box, inside the prechecked overlap.

        with (patch.object(auto, 'send_raw', side_effect=send), patch.object(auto.time, 'sleep'),
              patch('builtins.print')):
            code = auto.run(controller, SimpleNamespace(check=lambda: None), Path('.'), {}, [],
                            {'calibration': {}}, {}, lambda: dict(raw), empty_sweep=sweep, coarse_joint_order=True)
        self.assertEqual(code, 0)
        self.assertEqual(writes, [original[0], original[3], original[2], original[4], original[1], original[5]])
        self.assertEqual(controller.goal, goals[-1])
        order, = [row for event, row in events if event == 'empty_sweep_coarse_order']
        self.assertEqual(order['clearance_index'], 0)
        overlap, = [row for event, row in events
                    if event == 'empty_sweep_clearance_step' and row['waypoint_index'] == 3]
        self.assertEqual(overlap['reorder_anchor_index'], 0)
        self.assertEqual(overlap['clearance_index'], 3)
        self.assertIn(3, overlap['clearance_candidates'])
        self.assertEqual(overlap['after']['shoulder_lift'], 109)

    def test_coarse_sweep_keeps_planner_order_when_observed_lead_would_exit_the_box(self):
        state = dict.fromkeys(JOINTS, 100)
        goal = state.copy()
        goals = []
        for joint, tick in [('shoulder_lift', 103), ('elbow_flex', 98), ('shoulder_pan', 99),
                            ('shoulder_lift', 106), ('elbow_flex', 95), ('shoulder_lift', 109)]:
            goal = goal | {joint: tick}
            goals.append(goal)
        sweep = dict(start=state.copy(), goals=goals, approach_tracking_ticks=[8] * len(goals),
                     visits=[dict(square='b8', height_mm=92, index=len(goals) - 1)])
        writes, events = [], []
        controller = SimpleNamespace(arm=SimpleNamespace(operator=SimpleNamespace(event=lambda _: None)),
            limits={}, goal=dict(state), raw=dict, raw_measured=state, feedback=lambda: None,
            elbow_tracking_ticks=None, shoulder_lift_tracking_ticks=None,
            emit=lambda event, **data: events.append((event, data)) or True)

        def send(_, target, actual):
            self.assertEqual(state, actual)
            joint, = [j for j in ARM if target[j] != controller.goal[j]]
            writes.append(joint)
            controller.goal = target
            state.update(target | {'shoulder_lift': target['shoulder_lift'] + 4,
                                   'elbow_flex': target['elbow_flex'] + 7})

        with (patch.object(auto, 'send_raw', side_effect=send), patch.object(auto.time, 'sleep'),
              patch('builtins.print')):
            code = auto.run(controller, SimpleNamespace(check=lambda: None), Path('.'), {}, [],
                            {'calibration': {}}, {}, lambda: dict(state), empty_sweep=sweep,
                            coarse_joint_order=True, settle_at_b8=True)
        self.assertEqual(code, 0)
        self.assertEqual(writes[:2], ['shoulder_lift', 'elbow_flex'])
        deferred = next(row for event, row in events if event == 'empty_sweep_coarse_order_deferred')
        self.assertEqual((deferred['joint'], deferred['observed_lead_ticks']), ('shoulder_lift', 4))
        self.assertEqual(events[-1][0], 'empty_sweep_b8_settled')

    def test_last_sweep_arrival_finishes_in_range_without_a_correction_tap(self):
        # The recorded h4 wrist tap left the elbow six ticks from its nominal goal.
        goal = dict(zip(JOINTS, (2344, 1724, 2324, 2864, 1901, 2272), strict=True))
        before = goal | {'wrist_flex': 2861}
        arrival = dict(zip(JOINTS, (2340, 1726, 2330, 2863, 1900, 2272), strict=True))
        sweep = dict(start=before, goals=[goal], approach_tracking_ticks=[8],
                     visits=[dict(square='h4', height_mm=60, index=0)])
        for offset, frames, change_goal, expected in ((6, True, False, 0), (8, True, False, 0),
                                                      (9, True, False, 4), (6, False, False, 4),
                                                      (6, True, True, 4)):
            with self.subTest(offset=offset, frames=frames, change_goal=change_goal):
                raw, writes, arrivals = before.copy(), [], []
                controller = SimpleNamespace(arm=SimpleNamespace(operator=SimpleNamespace(event=lambda _: None)),
                                             limits={}, goal=before.copy(), raw=dict, raw_measured=raw,
                                             elbow_tracking_ticks=None, shoulder_lift_tracking_ticks=None)
                def send(_, target, actual):
                    self.assertEqual(target, goal)
                    writes.append(target.copy())
                    controller.goal = target.copy()
                    raw.update(arrival)
                reads = 0
                def feedback():
                    nonlocal reads
                    if writes:
                        reads += 1
                        if reads == 2:
                            raw['elbow_flex'] = goal['elbow_flex'] + offset
                            if change_goal:
                                controller.goal['shoulder_pan'] += 1
                def emit(event, **data):
                    if event == 'empty_sweep_arrival':
                        arrivals.append(data)
                        return frames
                    return True
                controller.feedback, controller.emit = feedback, emit
                with (patch.object(auto, 'send_raw', side_effect=send), patch.object(auto.time, 'sleep'),
                      patch('builtins.print')):
                    code = auto.run(controller, SimpleNamespace(check=lambda: None), Path('.'), {}, [],
                                    {'calibration': {}}, {}, raw.copy, empty_sweep=sweep)
                self.assertEqual(code, expected)
                self.assertEqual(writes, [goal])
                if expected == 0:
                    self.assertEqual(len(arrivals), 1)
                    self.assertTrue(arrivals[0]['final_checkpoint'])
                    self.assertEqual(arrivals[0]['error_ticks']['elbow_flex'], -offset)

    def test_short_b8_check_settles_inside_arrival_box_without_another_tap(self):
        goal = dict.fromkeys(JOINTS, 100) | {'shoulder_lift': 103}
        start = goal | {'shoulder_lift': 100}
        sweep = dict(start=start, goals=[goal], approach_tracking_ticks=[8],
                     visits=[dict(square='b8', height_mm=92, index=0)])
        for final_error, fresh_frames, expected in ((7, True, 0), (9, True, 4), (7, False, 4)):
            with self.subTest(final_error=final_error, fresh_frames=fresh_frames):
                raw, writes, events = dict(start), [], []

                def feedback():
                    if events and events[-1][0] == 'empty_sweep_arrival':
                        raw['shoulder_lift'] = goal['shoulder_lift'] + final_error

                def emit(event, **data):
                    events.append((event, data))
                    return fresh_frames or event != 'empty_sweep_b8_settled'

                controller = SimpleNamespace(arm=SimpleNamespace(operator=SimpleNamespace(event=lambda _: None)),
                    limits={}, goal=dict(start), raw=dict, raw_measured=raw, feedback=feedback,
                    elbow_tracking_ticks=None, shoulder_lift_tracking_ticks=None, emit=emit)

                def send(_, target, actual):
                    self.assertEqual(actual, raw)
                    writes.append(target)
                    controller.goal = target
                    raw.update(target | {'shoulder_lift': 110})

                with (patch.object(auto, 'send_raw', side_effect=send), patch.object(auto.time, 'sleep'),
                      patch('builtins.print')):
                    code = auto.run(controller, SimpleNamespace(check=lambda: None), Path('.'), {}, [],
                                    {'calibration': {}}, {}, lambda: dict(raw), empty_sweep=sweep, settle_at_b8=True)
                self.assertEqual(code, expected)
                self.assertEqual(writes, [goal])
                if expected == 0:
                    self.assertEqual(events[-1][0], 'empty_sweep_b8_settled')
                    self.assertEqual(events[-1][1]['raw']['shoulder_lift'], 110)
                else:
                    self.assertEqual(events[-1][0], 'automatic_check_failed')

    def test_raised_elbow_retry_uses_late_encoder_progress_for_one_more_tap(self):
        code, events = self.exercise(arm_deadband=9, arm_axes=('elbow_flex',), certify_trim=True,
                                     late_elbow_step=-1, pause_choice='setup_jog')
        self.assertEqual(code, auto.JOGGER_HANDOFF)
        after_lift = next(i for i, (event, _) in enumerate(events) if event == 'automatic_stall_lift')
        retry = [row['elbow_flex'] for event, row in events[after_lift:] if event == 'approach-write']
        paused, = [row for event, row in events if event == 'automatic_tracking_paused']
        self.assertEqual(retry, [94, 92, 91])
        self.assertEqual(paused['raw']['elbow_flex'] - retry[-1], auto.APPROACH_TRIM_TICKS)

    def test_elbow_retry_restores_shoulder_at_certified_waypoint_tolerance(self):
        code, events = self.exercise(arm_deadband=9, arm_axes=('elbow_flex',), certify_trim=True,
                                     late_elbow_step=-2, pause_choice='setup_jog')
        self.assertEqual(code, auto.JOGGER_HANDOFF)
        paused, = [row for event, row in events if event == 'automatic_tracking_paused']
        self.assertEqual(paused['goal']['shoulder_lift'], 100)
        self.assertEqual(paused['raw']['shoulder_lift'], 100)
        self.assertEqual(paused['raw']['elbow_flex'] - paused['goal']['elbow_flex'], auto.APPROACH_TRIM_TICKS)

    def test_elbow_stall_lift_requires_clearance_and_only_tries_once(self):
        for focused in (False, True):
            with self.subTest(focused=focused):
                code, events = self.exercise(arm_deadband=9, arm_axes=('elbow_flex',), certify_trim=True, focused=focused)
                self.assertEqual(code, 4)
                self.assertNotIn(('write', 'descend'), events)
                lifts = [row for event, row in events if event == 'automatic_stall_lift']
                self.assertEqual(len(lifts), 0 if focused else 1)

    def test_game_demo_waits_at_pickup_and_confirms_only_before_closing(self):
        code, events = self.exercise(game_demo=True, pickup_wait=181, pickup_drift=2)
        self.assertEqual(code, 0)
        confirmed, = [row for event, row in events if event == 'automatic_operator_confirmed']
        self.assertEqual(confirmed['phase'], 'clamp')
        self.assertEqual(confirmed['raw']['wrist_roll'], 102)
        before = next(i for i, (event, _) in enumerate(events) if event == 'automatic_operator_confirmed')
        self.assertEqual([phase for event, phase in events[:before] if event == 'write'],
                         ['approach', 'approach', 'descend'])
        self.assertEqual([row['phase'] for event, row in events if event == 'automatic_phase_complete'],
                         [phase for phase, _ in auto.PHASES])

    def test_game_demo_requires_visual_lift_confirmation_when_enabled(self):
        stopped, events = self.exercise(game_demo=True, review_test_lift=True, refuse_carry=True)
        self.assertEqual(stopped, 3)
        self.assertNotIn(('write', 'carry'), events)
        code, events = self.exercise(game_demo=True, review_test_lift=True)
        self.assertEqual(code, 0)
        review = next(i for i, (event, row) in enumerate(events)
                      if event == 'automatic_operator_confirmed' and row['phase'] == 'lift-review')
        self.assertLess(review, events.index(('write', 'carry')))

    def test_game_demo_checks_both_views_before_low_descent_and_replans_the_shift(self):
        for shift in ([-1, 0], [0, 0]):
            with self.subTest(shift=shift):
                code, events = self.exercise(game_demo=True, alignment_shift=shift)
                self.assertEqual(code, 0)
                self.assertEqual([row for event, row in events if event == 'paired-review'], [(True, 98), (False, 98)])
                self.assertEqual([row for event, row in events if event == 'aligned-plan'], [shift] if any(shift) else [])
                clamp, = [row for event, row in events if event == 'automatic_operator_confirmed']
                self.assertEqual(clamp['raw']['wrist_flex'], 96)

    def test_stall_tap_separates_waypoint_clearance_from_motor_tracking(self):
        code, events = self.exercise(game_demo=True, descent_elbow_breakaway=7)
        self.assertEqual(code, 0)
        writes = [row for event, row in events if event == 'descent-write']
        self.assertEqual([row['elbow_flex'] for row in writes[:3]], [98, 96, 95])
        self.assertFalse(any(event == 'automatic_tracking_paused' for event, _ in events))

    def test_raised_elbow_can_follow_recorded_progress_within_eight_ticks(self):
        code, events = self.exercise(game_demo=True, descent_elbow_breakaway=8)
        self.assertEqual(code, 0)
        after_lift = next(i for i, (event, _) in enumerate(events) if event == 'automatic_stall_lift')
        retry = [row['elbow_flex'] for event, row in events[after_lift:] if event == 'descent-write']
        self.assertEqual(retry[:3], [98, 96, 94])
        self.assertFalse(any(event == 'automatic_tracking_paused' for event, _ in events))
        self.assertTrue(any(event == 'automatic_operator_confirmed' and row['phase'] == 'clamp'
                            for event, row in events))

    def test_stalled_shoulder_is_restored_before_bounded_elbow_retry(self):
        code, events = self.exercise(game_demo=True, descent_elbow_breakaway=8, stall_shoulder_lift=True)
        self.assertEqual(code, 0)
        after_restore = next(i for i, (event, _) in enumerate(events) if event == 'automatic_stall_lift_unavailable')
        commands = [row for event, row in events if event == 'descent-write']
        restore = next(i for i, row in enumerate(commands) if row['shoulder_lift'] == 97)
        self.assertEqual([row['shoulder_lift'] for row in commands[restore:restore + 3]], [97, 100, 100])
        retry = [row['elbow_flex'] for event, row in events[after_restore:] if event == 'descent-write']
        self.assertEqual(retry[:3], [98, 96, 94])
        self.assertTrue(any(event == 'automatic_operator_confirmed' and row['phase'] == 'clamp'
                            for event, row in events))

    def test_game_demo_stops_when_pickup_pose_drifts_or_the_jaw_changes_after_closing(self):
        code, events = self.exercise(game_demo=True, pickup_drift=3)
        self.assertEqual(code, 4)
        self.assertNotIn(('write', 'clamp'), events)
        code, events = self.exercise(game_demo=True, slip=True)
        self.assertEqual(code, 4)
        self.assertNotIn(('write', 'carry'), events)

    def test_stable_lag_can_resume_after_feedback_settles_and_enter_is_pressed(self):
        code, events = self.exercise(arm_deadband=9, arm_axes=('shoulder_pan',), certify_trim=True,
                                     pause_choice='next', pause_drift=-2)
        self.assertEqual(code, 0)
        resumed, = [data for event, data in events if event == 'automatic_tracking_resumed']
        self.assertEqual(resumed['raw']['shoulder_pan'], 98)

    def test_stalled_elbow_can_settle_gradually_during_pause(self):
        for steps, expected in (((-2, -1), 0), ((-3,), 4)):
            with self.subTest(steps=steps):
                code, events = self.exercise(arm_deadband=9, arm_axes=('elbow_flex',), certify_trim=True,
                                             pause_choice='next', pause_elbow_steps=steps)
                self.assertEqual(code, expected)
                if expected == 0:
                    resumed, = [data for event, data in events if event == 'automatic_tracking_resumed']
                    self.assertEqual(resumed['raw']['elbow_flex'], 97)
                else:
                    self.assertIn('could not maintain the checked pause hold', events[-1][1]['reason'])
                    self.assertNotIn(('write', 'descend'), events)

    def test_checked_pause_still_stops_for_a_drifting_arm_or_operator_stop(self):
        for choice, drift, expected, ending in (('setup_jog', 3, 4, 'automatic_check_failed'),
                                                ('stop', 0, 3, 'automatic_stopped')):
            with self.subTest(choice=choice, drift=drift):
                code, events = self.exercise(arm_deadband=9, arm_axes=('shoulder_pan',), certify_trim=True,
                                             pause_choice=choice, pause_drift=drift)
                self.assertEqual(code, expected)
                self.assertEqual(events[-1][0], ending)
                self.assertNotIn(('write', 'descend'), events)

    def test_certified_descent_accepts_lag_inside_the_waypoint_box(self):
        code, events = self.exercise(descent_deadband=5, certify_descent=True)
        self.assertEqual(code, 0)
        self.assertEqual([row['wrist_flex'] for event, row in events if event == 'descent-write'],
                         [98, 96, 94])
        self.assertNotIn('automatic_descent_trim', [event for event, _ in events])

    def test_game_descent_uses_checked_lag_and_settles_before_clamping(self):
        code, events = self.exercise(game_demo=True, descent_deadband=7, certify_descent=True)
        self.assertEqual(code, 0)
        self.assertNotIn('automatic_tracking_paused', [event for event, _ in events])
        confirmed, = [row for event, row in events if event == 'automatic_operator_confirmed']
        self.assertEqual(confirmed['phase'], 'clamp')
        self.assertLessEqual(abs(confirmed['raw']['wrist_flex'] - 94), auto.TRACK_TICKS)

    def test_uncertified_descent_advances_after_guarded_feedback_despite_lag(self):
        for game_demo in (False, True):
            with self.subTest(game_demo=game_demo):
                code, events = self.exercise(game_demo=game_demo, descent_deadband=5)
                self.assertEqual([row['wrist_flex'] for event, row in events if event == 'descent-write'],
                                 [98, 96, 94])
                self.assertIn('descend', [row['phase'] for event, row in events if event == 'automatic_phase_complete'])
                if game_demo:
                    self.assertEqual(code, 4)
                    self.assertEqual(events[-1], ('automatic_check_failed', {'phase': 'clamp',
                        'reason': 'The held goal differs from the checked start'}))
                    self.assertNotIn(('write', 'clamp'), events)
                else:
                    self.assertEqual(code, 0)
                    self.assertIn(('write', 'clamp'), events)

    def test_uncertified_test_lift_reaches_visual_review_despite_lag(self):
        code, events = self.exercise(game_demo=True, test_lift_deadband=7,
                                     review_test_lift=True, refuse_carry=True)
        self.assertEqual(code, 3)
        self.assertEqual([row for event, row in events if event == 'test-lift-write'], [(98, 100), (96, 100)])
        self.assertIn('test-lift', [row['phase'] for event, row in events if event == 'automatic_phase_complete'])
        self.assertNotIn(('write', 'carry'), events)
        self.assertEqual(events[-1][1]['phase'], 'lift-review')

    def test_descent_leaves_certified_box_for_unboxed_step_without_extra_settle(self):
        code, events = self.exercise(descent_deadband=5, certify_descent=True, descent_tail_unboxed=True)
        self.assertEqual(code, 0)
        self.assertEqual([row['wrist_flex'] for event, row in events if event == 'descent-write'], [98, 96, 94])

    def test_certified_descent_stops_before_the_next_tap_after_clearance_exit(self):
        code, events = self.exercise(descent_deadband=1, certify_descent=True, descent_overshoot=9)
        self.assertEqual(code, 4)
        self.assertEqual([row['wrist_flex'] for event, row in events if event == 'descent-write'], [98])
        self.assertIn('left the checked correction envelope', events[-1][1]['reason'])
        self.assertNotIn(('write', 'clamp'), events)

    def test_approach_reanchors_a_biased_goal_before_descent(self):
        code, events = self.exercise(arm_deadband=8, arm_axes=ARM, certify_trim=True, arm_step=2)
        self.assertEqual(code, 0)
        reanchored = [data for event, data in events if event == 'automatic_approach_reanchor']
        self.assertTrue(reanchored)
        self.assertTrue(all(abs(reanchored[-1]['target'][j] - reanchored[-1]['raw'][j]) <= auto.TRACK_TICKS
                            for j in ARM))
        self.assertIn(('write', 'descend'), events)
