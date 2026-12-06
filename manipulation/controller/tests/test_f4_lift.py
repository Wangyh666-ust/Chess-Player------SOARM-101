import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock, patch

from robot_calibration.collection.collect_robot_calibration import MockArm
try:
    import numpy as np
    from manipulation.controller.f4_lift import JogController, carry_and_place, level_return_hover, confirmed_pose_ticks, correct_hover, place_from_hover, pan_by_feedback, close_until_repeat, lift_by_feedback, tap_to
except ModuleNotFoundError as exc:
    if exc.name.split('.')[0] not in ('numpy', 'scipy', 'cv2'):
        raise
    raise unittest.SkipTest(f'Jog controller needs numpy/scipy: {exc}')


class F4LiftTest(unittest.TestCase):
    def test_empty_carry_waits_only_for_progress_with_a_goal_still_ahead(self):
        from manipulation.controller.d4_hover import TRACKED, feedback_goal, suppress_closing_corrections
        target = dict.fromkeys(TRACKED, 105)
        previous = dict.fromkeys(TRACKED, 100)
        actual = dict(zip(TRACKED, [101, 100, 99, 101]))
        written = dict(zip(TRACKED, [103, 103, 103, 100]))
        requested = feedback_goal(target, actual, written)
        self.assertEqual(suppress_closing_corrections(target, previous, actual, written, requested), ['shoulder_pan'])
        self.assertEqual(list(requested.values()), [103, 104, 104, 101])

    def test_setup_jog_hands_existing_hold_to_registered_test(self):
        from manipulation.controller import f4_lift as runner
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            profile = root/'profile.json'
            profile.write_text('{}')
            session = root/'session.json'
            session.write_text(json.dumps(dict(profile=str(profile), limits='', recovery='', hardware={})))
            def mock(name, **kw):
                return stack.enter_context(patch.object(runner, name, **kw))
            mock('SESSION', new=session)
            mock('PORT', new=str(session))
            stack.enter_context(patch.object(runner, 'require_unowned_port'))
            arm = mock('LeRobotArm').return_value
            arm.connect.return_value = {}
            arm.bus.sync_read.return_value = dict.fromkeys(self.jog.goal, 2000)
            arm.read.return_value = dict(self.jog.goal)
            arm.enabled = True
            keys = mock('StepKeys').return_value
            keys.event.side_effect = lambda timeout: 'setup_jog' if timeout else None
            mock('WristIK')
            mock('read_limits', return_value=self.jog.limits)
            mock('StereoRecorder')
            controller = mock('JogController', return_value=self.jog)
            seed = stack.enter_context(patch.object(runner.guards, 'seed_and_verify'))
            def position(jog, **kwargs):
                self.assertTrue(kwargs['setup'])
                seed.assert_called_once()
                jog.press('joint', 'shoulder_pan', 1, .25)
                jog.tick()
                jog.release()
                return 'next'
            mock('panel', side_effect=position)
            def register(camera, refs, output, check):
                check()
                self.assertEqual(self.jog.goal['shoulder_pan'], .25)
                keys.event.side_effect = lambda timeout: 'next'
                self.assertEqual(refs, [])
                return {}
            mock('capture_registration', side_effect=register)
            mock('joint_offsets', return_value={})
            # Already open, so this mode needs only feedback and operator confirmation.
            self.jog.raw = lambda goal: {'gripper': runner.PLACEMENT['f4'][5]}
            self.jog.gripper_ticks = runner.PLACEMENT['f4'][5]
            runner.run(root/'trial', open_f4_only=True)
            seed.assert_called_once()
            controller.assert_called_once()
            self.assertEqual(self.jog.goal['shoulder_pan'], .25)
            events = [json.loads(line) for line in (root/'trial/samples.jsonl').read_text().splitlines()]
            self.assertIn('setup_jog_finished', [r['event'] for r in events if r.get('phase') == 'setup_jog'])
            self.assertIn('f4_open_only_result', [r['event'] for r in events if 'phase' not in r])

    def test_confirmed_pose_accepts_latest_jogged_pose(self):
        raw = dict(shoulder_pan=2088, shoulder_lift=1858, elbow_flex=2405,
                   wrist_flex=2852, wrist_roll=2069, gripper=2147)
        bus = Mock()
        bus.sync_read.return_value = raw
        self.assertEqual(confirmed_pose_ticks(bus), raw)
        del raw['shoulder_pan']
        with self.assertRaisesRegex(RuntimeError, 'Incomplete confirmed-pose'):
            confirmed_pose_ticks(bus)

    def test_lift_waits_for_measured_travel_despite_goal_deadband(self):
        # Last run reached goal 1753 with measured shoulder still at 1757.
        regs = [1757, 1757]
        moves = []
        def move(joint, goal):
            moves.append(goal)
            regs[1] = goal
        def cycle():
            if regs[1] == 1751:
                regs[0] = 1753
        log = Mock()
        lift_by_feedback(move, cycle, lambda: tuple(regs), 1753, 1750, log)
        self.assertEqual(moves, list(range(1756, 1750, -1)))
        log.assert_called_with('act_encoder_lift_reached', dict(start_ticks=1757, target_ticks=1753,
                                                                measured_ticks=1753, travel_ticks=4))

    def test_stalled_lift_cannot_finish_at_command_limit(self):
        regs = [1757, 1757]
        def move(joint, goal):
            regs[1] = goal
        with self.assertRaisesRegex(RuntimeError, 'lift stalled'):
            lift_by_feedback(move, lambda: None, lambda: tuple(regs), 1753, 1750, Mock())
        self.assertEqual(regs, [1757, 1750])

    def setUp(self):
        arm = MockArm()
        arm.enable(arm.read())
        self.jog = JogController(arm, {j: [-90, 90] for j in arm.goal}, Mock())
        self.jog.ik.pose.return_value = np.eye(4)

    def test_close_and_lift_with_app_taps(self):
        start = dict(self.jog.goal)
        tap_to(self.jog, 'gripper', 48.47, self.jog.tick)
        tap_to(self.jog, 'shoulder_lift', -.44, self.jog.tick)
        for j, value in (start | {'gripper': 48.47, 'shoulder_lift': -.44}).items():
            self.assertAlmostEqual(self.jog.goal[j], value)

    def test_blocked_close_never_accumulates_taps(self):
        self.jog.close_blocked = True
        tap_to(self.jog, 'gripper', 48.47, self.jog.tick)
        self.assertEqual(self.jog.goal['gripper'], 50)

    def test_close_compares_distinct_settled_taps(self):
        controller = Mock(goal={'gripper': 3.6}, limits={'gripper': [0, 100]},
                          close_blocked=False, last_send=0., last_feedback=0.)
        controller.raw.return_value = {'gripper': 2082}
        controller.arm.recovery.bounds = {'gripper': [2047, 3092]}
        readings = iter([2100, 2100, 2086, 2084, 2084])
        def tap(jog, joint, target, cycle):
            jog.goal[joint] = target
            jog.last_send = jog.last_feedback
            jog.gripper_ticks = next(readings)
        def cycle():
            controller.last_feedback += .1
        with patch('manipulation.controller.f4_lift.tap_to', side_effect=tap) as taps:
            log = Mock()
            close_until_repeat(controller, cycle, log, start_ticks=2100)
        log.assert_called_with('close_result', dict(start_ticks=2100, end_ticks=2084, closed_ticks=16))
        self.assertEqual(taps.call_count, 5)
        self.assertAlmostEqual(controller.goal['gripper'], 2.6)

    def test_act_keeps_closing_after_open_jaw_plateau(self):
        jog = Mock(goal={'gripper': 11.8}, limits={'gripper': [0, 100]},
                   close_blocked=False, last_send=0., last_feedback=1.)
        jog.raw.return_value = {'gripper': 2160}
        jog.arm.recovery.bounds = {'gripper': [2047, 3092]}
        readings = iter([2168, 2168, 2168, 2165, 2165, 2109, 2109, 2086, 2086, 2085, 2085])
        def tap(controller, joint, target, cycle):
            controller.goal[joint] = target
            controller.gripper_ticks = next(readings)
        checked_ticks = []
        def decision():
            checked_ticks.append(jog.gripper_ticks)
            return -20. if jog.gripper_ticks == 2085 else None
        with patch('manipulation.controller.f4_lift.tap_to', side_effect=tap):
            self.assertEqual(close_until_repeat(jog, Mock(), Mock(), 2168, decision, close_step=lambda: .5), -20.)
        self.assertEqual(checked_ticks, [2168, 2168, 2168, 2165, 2165, 2109, 2109, 2086, 2086, 2085, 2085])

    def test_loaded_hold_repeats_close_and_requires_fresh_agreement(self):
        for first_hold, new_ticks, second_hold, succeeds in (
                (-18., 2093, -19., True), (-18., 2092, -19., False), (-18., 2093, None, False),
                (None, 2093, -19., True), (None, 2093, None, False)):
            with self.subTest(new_ticks=new_ticks, second_hold=second_hold):
                jog = Mock(goal={'gripper':4.}, limits={'gripper':[0,100]},
                           last_feedback=1., last_send=0., close_blocked=False)
                jog.clock.return_value = 1.
                jog.raw.return_value = {'gripper':2084}
                jog.arm.recovery.bounds = {'gripper':[2047,3092]}
                def tap(controller, joint, target, cycle):
                    controller.goal[joint] = target
                    controller.gripper_ticks = 2093
                    controller.close_blocked = True
                def cycle():
                    jog.last_feedback += .1
                    jog.gripper_ticks = new_ticks
                decide = Mock(side_effect=[first_hold, second_hold])
                with patch('manipulation.controller.f4_lift.tap_to', side_effect=tap):
                    if succeeds:
                        self.assertEqual(close_until_repeat(jog,cycle,Mock(),2168,decide),second_hold)
                    else:
                        with self.assertRaisesRegex(RuntimeError,'Loaded close confirmation'):
                            close_until_repeat(jog,cycle,Mock(),2168,decide)
                jog.arm.send.assert_called_once_with(jog.goal)

    def test_staged_confirmation_accepts_final_close_from_e4_recording(self):
        # The loaded command in the recording settled at 2085 with a goal of 2076.
        # Cover both a stationary jaw and one that travels on the additional tap.
        for after in (2085, 2083):
            goal = dict(self.jog.goal, gripper=3.1160287081339764)
            jog = Mock(goal=goal, limits=self.jog.limits | {'gripper': [0, 100]},
                       last_feedback=1., last_send=0., close_blocked=False)
            jog.clock.side_effect = lambda: jog.last_feedback
            jog.raw.side_effect = lambda g: {'gripper': 2047 + int(g['gripper'] * 10.45)}
            jog.arm.recovery.bounds = {'gripper': [2047, 3092]}
            def tap(controller, joint, target, cycle):
                controller.goal[joint] = target
                controller.gripper_ticks = 2085
                controller.close_blocked = True
            def cycle():
                jog.last_feedback += .1
                jog.gripper_ticks = after
            log = Mock()
            with patch('manipulation.controller.f4_lift.tap_to', side_effect=tap):
                target = close_until_repeat(jog, cycle, log, 2171, lambda: None, close_step=lambda: .25,
                                            confirmed_close_target=lambda: -16.87258654518513)
            self.assertEqual(target, -16.87258654518513)
            self.assertEqual(jog.arm.send.call_count, 1 if after == 2085 else 2)
            for call in jog.arm.send.call_args_list:
                self.assertAlmostEqual(call.args[0]['gripper'], 2.6160287081339764)
            log.assert_any_call('close_result', dict(start_ticks=2171, end_ticks=after,
                                closed_ticks=2171-after, confirmation='accepted_act_confirmation_close'))

    def test_equal_readings_without_jaw_travel_cancel_pickup(self):
        controller = Mock(goal={'gripper': 3.6}, limits={'gripper': [0, 100]},
                          gripper_ticks=2085, close_blocked=False, last_send=0., last_feedback=1.)
        controller.raw.return_value = {'gripper': 2080}
        controller.arm.recovery.bounds = {'gripper': [2047, 3092]}
        def tap(jog, joint, target, cycle):
            jog.goal[joint] = target
        with patch('manipulation.controller.f4_lift.tap_to', side_effect=tap):
            with self.assertRaisesRegex(RuntimeError, 'Jaw did not close'):
                close_until_repeat(controller, Mock(), Mock(), start_ticks=2085)

    def test_opening_limit_without_repeat_stops_before_lift(self):
        controller = Mock(goal={'gripper': 0.}, limits={'gripper': [0, 100]}, close_blocked=False)
        with self.assertRaisesRegex(RuntimeError, 'without two matching'):
            close_until_repeat(controller, Mock(), Mock(), start_ticks=2085)

    def test_carry_waits_for_center_and_support(self):
        events = []
        carry_and_place(lambda j, t: events.append((j, t)), lambda stage, _: events.append(stage), 'f4',
                        lambda ticks: events.append(('encoder_center', ticks)))
        self.assertEqual(events, ['f4_clear', ('shoulder_lift', 1765), ('shoulder_pan', 2095),
                                  ('wrist_flex', 2771), ('wrist_roll', 2024), ('encoder_center', 2100), 'e4_centered',
                                  ('shoulder_lift', 1771), 'e4_supported', ('gripper', 2171)])

    def test_two_tick_pan_correction_is_sent(self):
        start = self.jog.goal['shoulder_pan']
        target = start - 2 * 360 / 4095
        tap_to(self.jog, 'shoulder_pan', target, self.jog.tick)
        self.assertAlmostEqual(self.jog.arm.goal['shoulder_pan'], target)

    def test_pan_continues_after_deadband_until_measured_travel(self):
        jog = Mock(pan_ticks=2206)
        jog.raw.return_value = {'shoulder_pan': 2206}
        commands = []
        def move(joint, ticks):
            self.assertEqual(joint, 'shoulder_pan')
            commands.append(ticks)
        def cycle():
            if commands:
                jog.pan_ticks = min(2206, commands[-1] + 2)
        pan_by_feedback(jog, move, cycle, Mock())
        self.assertEqual(commands, list(range(2205, 2197, -1)))
        self.assertEqual(jog.pan_ticks, 2200)

    def test_resume_from_2203_crosses_old_command_floor(self):
        jog = Mock(pan_ticks=2203)
        jog.raw.return_value = {'shoulder_pan': 2203}
        goals = []
        def cycle():
            if goals:
                jog.pan_ticks = min(2203, goals[-1] + 5)
        pan_by_feedback(jog, lambda _, t: goals.append(t), cycle, Mock())
        self.assertEqual(goals, list(range(2202, 2194, -1)))
        self.assertEqual(jog.pan_ticks, 2200)

    def test_passing_target_is_not_an_exact_arrival(self):
        jog = Mock(pan_ticks=2203)
        jog.raw.return_value = {'shoulder_pan': 2203}
        def jump(joint, ticks):
            jog.pan_ticks = 2199
        with self.assertRaisesRegex(RuntimeError, 'passed 2200'):
            pan_by_feedback(jog, jump, lambda: None, Mock())

    def test_normal_f4_approach_waits_for_measured_2199(self):
        jog = Mock(pan_ticks=2192)
        jog.raw.return_value = {'shoulder_pan': 2197}
        goals = []
        def cycle():
            if goals:
                jog.pan_ticks = goals[-1] - 5
        pan_by_feedback(jog, lambda _, t: goals.append(t), cycle, Mock(), target=2199)
        self.assertEqual(goals[-1], 2204)
        self.assertEqual(jog.pan_ticks, 2199)

    def test_e4_encoder_settles_past_target_for_visual_inspection(self):
        jog = Mock(pan_ticks=2098)
        jog.raw.return_value = {'shoulder_pan': 2103}
        def move(joint, ticks):
            self.assertEqual(ticks, 2104)
            jog.pan_ticks = 2100
        def cycle():
            if jog.pan_ticks == 2100:
                jog.pan_ticks = 2102
        log = Mock()
        pan_by_feedback(jog, move, cycle, log, target=2100, inspection_window=2)
        self.assertEqual(log.call_args.args[0], 'pan_passed_target_for_inspection')

    def test_stuck_pan_never_reports_arrival(self):
        jog = Mock(pan_ticks=2206)
        jog.raw.return_value = {'shoulder_pan': 2206}
        move = Mock()
        with self.assertRaisesRegex(RuntimeError, 'did not reach'):
            pan_by_feedback(jog, move, lambda: None, Mock())
        self.assertEqual(move.call_count, 8)

    def test_place_only_lowers_two_ticks_and_waits_before_opening(self):
        start = dict(self.jog.goal)
        def move(joint, ticks):
            self.assertEqual((joint, ticks), ('shoulder_lift', 1774))
            tap_to(self.jog, joint, start[joint] + 2 * 360 / 4095, self.jog.tick)
        def confirm(stage, prompt):
            if stage == 'f4_supported':
                raise RuntimeError('operator stopped')
        with self.assertRaisesRegex(RuntimeError, 'operator stopped'):
            place_from_hover('f4', move, confirm)
        self.assertEqual(self.jog.goal, start | {'shoulder_lift': start['shoulder_lift'] + 2 * 360 / 4095})

    def test_f4_correction_only_pans_before_inspection(self):
        events = []
        correct_hover('f4', 2200, lambda j, t: events.append((j, t)), lambda stage, _: events.append(stage),
                   lambda: events.append('measured_pan'))
        self.assertEqual(events, ['f4_hover_verified', 'measured_pan', 'f4_corrected',
                                  ('shoulder_lift', 1774), 'f4_supported', ('gripper', 2104)])

    def test_e4_hover_restart_waits_before_lower_and_release(self):
        events = []
        correct_hover('e4', 2097, lambda j, t: events.append((j, t)),
                      lambda stage, _: events.append(stage), lambda: events.append('pan'))
        self.assertEqual(events, ['e4_hover_verified', 'pan', 'e4_corrected',
                                  ('shoulder_lift', 1771), 'e4_supported', ('gripper', 2171)])

    def test_e4_to_f4_keeps_lift_through_pan(self):
        events = []
        carry_and_place(lambda j, t: events.append((j, t)), lambda stage, _: events.append(stage), 'e4',
                        lambda ticks: events.append(('encoder_center', ticks)))
        self.assertEqual(events, ['e4_clear', ('shoulder_pan', 2197), ('wrist_flex', 2751),
                                  ('wrist_roll', 2024), ('shoulder_lift', 1769), ('encoder_center', 2199), 'f4_centered',
                                  ('shoulder_lift', 1774), 'f4_supported', ('gripper', 2104)])

    def test_recenter_e4_sequence(self):
        events = []
        carry_and_place(lambda j, t: events.append((j, t)), lambda stage, _: events.append(stage),
                        'e4', lambda ticks: events.append(('center', ticks)), recenter_e4=True)
        self.assertEqual(events, ['e4_clear', ('wrist_flex', 2771), ('wrist_roll', 2024),
                                  ('center', 2097), 'e4_centered', ('shoulder_lift', 1771),
                                  'e4_supported', ('gripper', 2171)])


    def test_wrist_trial_stops_at_inspection_without_pan(self):
        goals = dict(self.jog.goal)
        def inspect(stage, prompt):
            if stage == 'e4_wrist_inspection':
                raise RuntimeError('operator stopped')
        move = Mock()
        with self.assertRaisesRegex(RuntimeError, 'operator stopped'):
            level_return_hover(self.jog, inspect, self.jog.tick, move, Mock())
        self.assertEqual(self.jog.goal, goals | {'wrist_flex': goals['wrist_flex'] - .5})
        move.assert_not_called()

    def test_off_center_stops_before_lower_or_release(self):
        moves = []
        def inspect(stage, prompt):
            if stage == 'e4_centered':
                raise RuntimeError('operator stopped')
        with self.assertRaises(RuntimeError):
            carry_and_place(lambda j, t: moves.append((j, t)), inspect, 'f4', Mock())
        self.assertNotIn(('shoulder_lift', 1771), moves)
        self.assertFalse(any(j == 'gripper' for j, _ in moves))

    def test_positive_taps_lower_and_open(self):
        for joint, target in [('shoulder_lift', .528), ('gripper', 55.)]:
            tap_to(self.jog, joint, target, self.jog.tick)
            self.assertAlmostEqual(self.jog.goal[joint], target)

    def test_operator_keys_at_a_real_terminal(self):
        import os
        import pty
        import termios
        from manipulation.controller.f4_lift import StepKeys
        from robot_calibration.collection.stop_recovery import TerminalOperator

        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, slave)
        terminal = TerminalOperator.__new__(TerminalOperator)
        terminal.fd = os.dup(slave)
        original = termios.tcgetattr(slave)
        keys = StepKeys(terminal)
        try:
            for key, expected in [(b'\r', 'next'), (b'S', 'stop'), (b'G', 'already_gripped'), (b'p', None)]:
                os.write(master, key)
                self.assertEqual(keys.event(.2), expected)
            os.write(master, b'p')
            keys.recovering = True
            keys.notify('Trajectory stopped.')
            self.assertIsNone(keys.event(.01))
            os.write(master, b'\r')
            self.assertIsNone(keys.event(.2))
            os.write(master, b'P')
            self.assertEqual(keys.event(.2), 'power-off-supported')
        finally:
            keys.close()
        self.assertEqual(termios.tcgetattr(slave), original)
