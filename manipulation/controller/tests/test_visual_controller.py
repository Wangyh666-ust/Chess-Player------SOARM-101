"""Hardware-free input lifecycle and real URDF IK checks."""
import threading
import unittest
try:
    import numpy as np
    from robot_calibration.collection.collect_robot_calibration import MockArm
    from manipulation.controller.visual_controller import JogController, WristIK, ARM, JOINTS
except ModuleNotFoundError as exc:
    raise unittest.SkipTest(f'Controller tests need numpy/scipy: {exc}')


class VisualControllerTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.
        self.profile = dict(joint_order=list(ARM), joint_mapping=dict(joints={
            j: dict(sign=1, scale=1, offset_deg=0) for j in ARM}))
        self.arm = MockArm()
        self.arm.enable(self.arm.read())
        self.events = []
        self.controller = JogController(self.arm, {j: [-80, 80] for j in ARM} | {'gripper': [0, 100]},
            WristIK(self.profile), lambda event, **data: self.events.append((event, data)), lambda: self.now)

    def advance(self, heartbeat=True):
        self.now += .1
        if heartbeat:
            self.controller.pulse()
        self.controller.tick()

    def test_unreadable_motor_reply_waits_for_a_complete_feedback_poll(self):
        from unittest.mock import patch

        c = self.controller
        error = ConnectionError("Failed to sync read 'Operating_Mode' from motor IDs "
                                "[1, 2, 3, 4, 5, 6] after 1 tries. motor 1: Parsing error")
        with (patch.object(c, '_read_feedback', side_effect=[
                error, error, None, error, RuntimeError('Operating_Mode changed')]),
              patch.object(c, 'apply_jog_input') as apply):
            c.tick()
            c.tick()
            apply.assert_not_called()
            c.tick()
            apply.assert_called_once_with()
            c.tick()
            with self.assertRaisesRegex(RuntimeError, 'Operating_Mode changed'):
                c.tick()
            apply.assert_called_once_with()
        self.assertEqual([event for event, _ in self.events],
                         ['motor_feedback_wait', 'motor_feedback_resumed', 'motor_feedback_wait'])

    def test_partial_mode_or_lock_read_waits_unless_a_reported_value_changed(self):
        from unittest.mock import Mock
        from manipulation.controller.placement_guards import FeedbackPending
        c = self.controller
        c.arm = Mock()
        c.raw = dict
        for name, value in [('Operating_Mode', 0), ('Lock', 1)]:
            replies = dict.fromkeys(JOINTS[:-1], value)
            c.arm.bus.sync_read.side_effect = lambda reg, **kw: replies if reg == name else dict.fromkeys(JOINTS, 0)
            with self.assertRaises(FeedbackPending):
                c.feedback()
            replies[JOINTS[0]] = 1 - value
            with self.assertRaisesRegex(RuntimeError, f'{name} changed'):
                c.feedback()
        c.arm.send.assert_not_called()

    def test_checked_tap_uses_confirmed_jaw_feedback_only(self):
        from unittest.mock import Mock
        from manipulation.controller import placement_guards as guards
        c = self.controller
        c.arm = Mock()
        c.raw = dict
        c.goal = {j: int(v) for j, v in c.goal.items()}
        c.arm.normalized_positions = dict
        c.arm.recovery.bounds = dict.fromkeys(JOINTS, (-80, 100))
        c.gripper_from = 50
        c.raw_measured = c.goal.copy()
        proved = []
        def contains(*poses):
            proved.append(poses)
            return all(40 <= p['gripper'] <= 60 for p in poses)
        c.path_contains = contains
        def readings(widths, statuses=(0, 0)):
            positions, faults = iter(widths), iter(statuses)
            def read(register, **_):
                if register == 'Present_Position':
                    return c.goal | {'gripper': next(positions)}
                if register == 'Goal_Position':
                    return c.goal.copy()
                if register == 'Status':
                    return dict.fromkeys(JOINTS, next(faults))
                defaults = dict(Operating_Mode=0, Lock=1, Torque_Enable=1,
                                Present_Temperature=32, Present_Current=0, Present_Load=0)
                return dict.fromkeys(JOINTS, defaults[register])
            c.arm.bus.sync_read.side_effect = read
        for widths, status, error in [([59, 60], [0, 0], guards.FeedbackPending),
                                      ([59, 61], [0, 0], guards.CheckedPathDeparture),
                                      ([59, 59], [0, 1], RuntimeError)]:
            readings(widths, status)
            with self.assertRaises(error):
                c.feedback()
            self.assertFalse(c.confirmed_jaw_hold)
            c.arm.send.assert_not_called()
        for width in (40, 60):
            readings([width, width])
            c.feedback()
            self.assertTrue(c.confirmed_jaw_hold)
            self.assertEqual(len(proved[-1]), 4)
        c.press('joint', 'gripper', -1, .25)
        with self.assertRaises(guards.ExpiredTapFeedback):
            c.apply_jog_input(check_tap=Mock())
        c.arm.send.assert_not_called()
        c.release()
        c.press('joint', 'shoulder_pan', 1, .25)
        check = Mock()
        c.apply_jog_input(check_tap=check)
        check.assert_called_once()
        c.arm.send.assert_called_once_with(c.goal)
        self.assertEqual(c.goal['gripper'], 50)
        self.assertFalse(c.confirmed_jaw_hold)

    def test_passive_discovery_rechecks_ownership_and_preserves_faults_and_stop(self):
        from unittest.mock import Mock, patch
        from manipulation.controller import visual_controller as jog
        empty = RuntimeError('Missing motor IDs:\n  - 1\nFull found motor list (id: model_number):\n{}')
        arm = Mock(enabled=False)
        arm.bus.is_connected = False
        with (patch.object(jog, 'TerminalOperator'), patch.object(jog, 'StepKeys') as reader,
              patch.object(jog, 'require_unowned_port') as owner):
            keys = reader.return_value
            keys.event.return_value = None
            arm.connect.side_effect = [empty, empty, 'all six verified']
            result = jog.connect_square_transfer(arm, 'bench', Mock())
            self.assertEqual(result, 'all six verified')
            self.assertEqual(owner.call_count, 2)
            keys.close.assert_called_once()
            keys.event.return_value = 'stop'
            arm.connect.side_effect = [empty]
            with self.assertRaises(InterruptedError):
                jog.connect_square_transfer(arm, 'bench', Mock())
            arm.connect.side_effect = RuntimeError('Wrong motor model')
            with self.assertRaisesRegex(RuntimeError, 'Wrong motor model'):
                jog.connect_square_transfer(arm, 'bench', Mock())
            self.assertEqual(owner.call_count, 2)
        arm.enable.assert_not_called()
        arm.send.assert_not_called()

    def test_tap_hold_release_and_immediate_second_tap(self):
        c = self.controller
        c.press('joint', 'shoulder_pan', 1, .25)
        c.tick()
        self.assertEqual(c.goal['shoulder_pan'], .25)
        for ticks in [1]*3 + [2]*7:
            previous = c.goal['shoulder_pan']
            self.advance()
            self.assertAlmostEqual(c.goal['shoulder_pan'] - previous, ticks*360/4095)
        c.release()
        held = dict(c.goal)
        for _ in range(10):
            self.advance()
        self.assertEqual(c.goal, held)
        c.press('joint', 'shoulder_pan', -1, .25)
        c.tick()
        self.assertAlmostEqual(c.goal['shoulder_pan'], held['shoulder_pan'] - .25)

    def test_enter_after_handoff_holds_until_explicit_stop(self):
        from unittest.mock import Mock
        from robot_calibration.collection.collect_robot_calibration import LeRobotArm

        c = self.controller
        c.arm = Mock(spec=LeRobotArm)
        c.arm.operator = Mock()
        c.arm.operator.event.side_effect = ['next', 'stop']
        c.arm.enabled = True
        c.jogger_handoff = True
        c.tick = Mock()
        c.run()
        self.assertEqual(c.tick.call_count, 2)
        c.arm.send.assert_not_called()
        c.arm.recover.assert_called_once()

    def test_takeover_jog_preserves_elbow_goal_and_rejects_extra_tracking_error(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from robot_calibration.collection.collect_robot_calibration import LeRobotArm

        c = self.controller
        c.arm = Mock(spec=LeRobotArm)
        c.arm.recovery = SimpleNamespace(bounds=dict.fromkeys(JOINTS, (-1000, 1000)))
        c.raw = lambda values: {j: round(v * 10) for j, v in values.items()}
        c.feedback = Mock()
        c.jogger_handoff = True
        for direction, blocked, backoff in ((-1, '−', '+'), (1, '+', '−')):
            with self.subTest(direction=direction):
                c.raw_measured = c.raw(c.goal) | {'elbow_flex': -8 * direction}
                c.press('joint', 'elbow_flex', direction, .25)
                c.tick()
                c.arm.send.assert_not_called()
                self.assertIn(f'elbow_flex tracking limit blocks {blocked}', c.status)
                self.assertIn(f'{backoff} backs the goal toward the encoder', c.status)
        c.press('joint', 'shoulder_pan', 1, .25)
        c.tick()
        c.arm.send.assert_called_once()
        self.assertEqual(c.raw(c.arm.send.call_args.args[0])['elbow_flex'], 0)

    def test_takeover_elbow_tap_uses_remaining_tracking_allowance(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from robot_calibration.collection.collect_robot_calibration import LeRobotArm

        c = self.controller
        c.arm = Mock(spec=LeRobotArm)
        c.arm.recovery = SimpleNamespace(bounds=dict.fromkeys(JOINTS, (0, 4095)))
        c.arm.raw_positions.side_effect = lambda row: {j: round(v * 12) + 2464 for j, v in row.items()}
        c.arm.normalized_positions.side_effect = lambda row: {j: (v - 2464) / 12 for j, v in row.items()}
        c.raw_measured = c.raw(c.goal) | {'elbow_flex': 2470}
        c.feedback = Mock()
        c.jogger_handoff = True

        def tap(direction):
            c.press('joint', 'elbow_flex', direction, .25)
            c.release(finish_tap=True)
            c.tick()

        tap(-1)
        c.arm.send.assert_called_once()
        self.assertEqual(c.raw(c.goal)['elbow_flex'], 2462)
        tap(-1)
        c.arm.send.assert_called_once()
        self.assertIn('blocks −: measured 2470, goal 2462, allowance 8 ticks', c.status)
        tap(1)
        self.assertEqual(c.arm.send.call_count, 2)
        self.assertEqual(c.raw(c.goal)['elbow_flex'], 2465)

    def test_withdrawal_jog_checks_cartesian_corridor_instead_of_shoulder_lag(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from robot_calibration.collection.collect_robot_calibration import LeRobotArm

        c = self.controller
        c.arm = Mock(spec=LeRobotArm)
        c.arm.recovery = SimpleNamespace(bounds=dict.fromkeys(JOINTS, (-1000, 1000)))
        c.raw = lambda q: {j: round(v * 12) for j, v in q.items()}
        c.raw_measured = c.raw(c.goal) | {'shoulder_lift': 8}
        c.feedback = Mock()
        c.jogger_handoff = True
        c.path_contains = Mock(return_value=True)
        c.press('joint', 'shoulder_lift', -1, .25)
        c.tick()
        c.arm.send.assert_called_once()
        self.assertEqual(c.raw(c.goal)['shoulder_lift'], -3)
        c.path_contains.assert_called_once()
        c.path_contains.return_value = False
        c.press('joint', 'shoulder_lift', -1, .25)
        c.tick()
        c.arm.send.assert_called_once()
        self.assertIn('10 mm free-travel corridor', c.status)

        c.withdrawal_clearance = Mock()
        c.withdrawal_clearance.permits_tap.return_value = False
        c.press('joint', 'shoulder_lift', -1, .25)
        c.tick()
        c.release(finish_tap=True)
        c.withdrawal_clearance.permits_tap.return_value = True
        c.tick()
        self.assertEqual(c.arm.send.call_count, 1)
        c.press('joint', 'shoulder_lift', -1, .25)
        c.release(finish_tap=True)
        c.tick()
        self.assertEqual(c.arm.send.call_count, 2)

    def test_held_elbow_wait_cancels_on_release_and_uses_only_new_encoder_headroom(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from robot_calibration.collection.collect_robot_calibration import LeRobotArm

        c = self.controller
        c.arm = Mock(spec=LeRobotArm)
        c.arm.recovery = SimpleNamespace(bounds=dict.fromkeys(JOINTS, (0, 4095)))
        c.arm.raw_positions.side_effect = lambda row: {j: round(v * 12) + 2493 for j, v in row.items()}
        c.arm.normalized_positions.side_effect = lambda row: {j: (v - 2493) / 12 for j, v in row.items()}
        c.raw_measured = c.raw(c.goal) | {'elbow_flex': 2501}
        c.feedback = lambda: setattr(c, 'last_feedback', c.clock())
        c.jogger_handoff = True
        c.press('joint', 'elbow_flex', -1, .25)
        c.tick()
        c.release(finish_tap=True)
        self.advance()
        self.assertIsNone(c.input)
        c.press('joint', 'elbow_flex', -1, .25)
        self.advance()
        self.advance()
        c.arm.send.assert_not_called()
        self.assertIn('Waiting for encoder', c.status)
        c.raw_measured['elbow_flex'] -= 1
        self.advance()
        c.arm.send.assert_called_once()
        self.assertEqual(c.raw(c.goal)['elbow_flex'], 2492)
        c.release()
        c.raw_measured['elbow_flex'] -= 3
        self.advance()
        c.arm.send.assert_called_once()

    def test_panel_mouse_keyboard_modes_and_focus(self):
        import tkinter as tk
        from unittest.mock import patch
        from manipulation.controller.visual_controller import panel
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f'No display: {exc}')
        errors = []
        def exercise():
            try:
                root.update()
                def descendants(widget):
                    return [item for child in widget.winfo_children()
                            for item in [child, *descendants(child)]]
                def find(text):
                    return next(w for w in descendants(root)
                                if 'text' in w.keys() and w.cget('text') == text)
                plus = find('+')
                plus.event_generate('<ButtonPress-1>', x=10, y=10)
                self.controller.tick()
                plus.event_generate('<ButtonRelease-1>', x=10, y=10)
                self.assertEqual(self.controller.goal['shoulder_pan'], .25)
                self.assertIsNone(self.controller.input)
                find('Wrist mode').invoke()
                up = find('Up +Z')
                up.event_generate('<ButtonPress-1>', x=10, y=10)
                self.assertEqual(self.controller.input['mode'], 'wrist')
                root.event_generate('<FocusOut>')
                self.assertIsNone(self.controller.input)
                find('Joint mode').invoke()
                plus = find('+')
                plus.focus_force()
                root.update()
                plus.event_generate('<KeyPress-space>')
                self.controller.tick()
                plus.event_generate('<KeyRelease-space>')
                self.assertEqual(self.controller.goal['shoulder_pan'], .5)
                root.update()
                plus.event_generate('<KeyPress-w>')
                self.controller.tick()
                plus.event_generate('<KeyRelease-w>')
                plus.event_generate('<KeyPress-w>')  # X11 repeat pair
                self.controller.tick()
                self.assertEqual(self.controller.goal['shoulder_lift'], .25)
                self.advance()
                plus.event_generate('<KeyRelease-w>')
                root.update()
                self.advance()
                self.assertEqual(self.controller.goal['shoulder_lift'], .5)
                self.assertIsNone(self.controller.input)
                plus.event_generate('<KeyPress-w>')
                plus.event_generate('<KeyPress-Escape>')
                plus.event_generate('<KeyRelease-w>')
                plus.event_generate('<KeyPress-w>')  # Still held; ignore repeat.
                self.advance()
                self.assertIsNone(self.controller.input)
                self.assertEqual(self.controller.goal['shoulder_lift'], .5)
                plus.event_generate('<KeyRelease-w>')
                root.update()
                plus.event_generate('<KeyPress-w>')
                self.controller.tick()
                self.assertAlmostEqual(self.controller.goal['shoulder_lift'], .75)
                plus.event_generate('<KeyRelease-w>')
                root.update()
                for box, key, joint in zip(
                        (w for w in descendants(root) if w.winfo_class() == 'TSpinbox'),
                        ('w', 'y'), ('shoulder_lift', 'gripper')):
                    box.focus_force()
                    root.update()
                    box.delete(0, 'end')
                    for char in ('0', 'period', '2', '5'):
                        box.event_generate(f'<KeyPress-{char}>')
                    before = self.controller.goal[joint]
                    box.event_generate(f'<KeyPress-{key}>')
                    self.controller.tick()
                    box.event_generate(f'<KeyRelease-{key}>')
                    root.update()
                    self.assertEqual(box.get(), '0.25')
                    self.assertEqual(self.controller.goal[joint], before + .25)
                find('STOP — End session').invoke()
                self.assertTrue(self.controller.exit)
            except BaseException as exc:
                errors.append(exc)
            finally:
                root.destroy()
        root.after(100, exercise)
        with patch('tkinter.Tk', return_value=root):
            panel(self.controller)
        if errors:
            raise errors[0]

    def test_short_click_is_exactly_one_increment(self):
        c = self.controller
        c.press('joint', 'shoulder_pan', 1, .25)
        c.release(finish_tap=True)
        c.tick()
        for _ in range(10):
            self.advance()
        self.assertEqual(c.goal['shoulder_pan'], .25)
        self.assertIsNone(c.input)

    def test_stale_input_no_replay_on_heartbeat(self):
        c = self.controller
        c.press('joint', 'wrist_roll', 1, .5)
        c.tick()
        self.now += .3
        c.tick()
        held = dict(c.goal)
        self.advance()
        self.assertEqual(c.goal, held)
        self.assertIsNone(c.input)
        self.assertTrue(self.arm.enabled)

    def test_pending_release_focus_and_stop_cancel(self):
        c = self.controller
        for reason in ('Released', 'Focus lost', 'Disconnected'):
            c.press('joint', 'elbow_flex', 1, .5)
            c.release(reason)
            c.tick()
            self.assertEqual(c.goal['elbow_flex'], 0)
        c.stop()
        c.press('joint', 'elbow_flex', 1, .5)
        c.tick()
        self.assertEqual(c.goal['elbow_flex'], 0)

    def test_release_while_ik_running(self):
        c = self.controller
        begun, resume = threading.Event(), threading.Event()
        def slow(*args):
            begun.set()
            resume.wait(2)
            return dict(c.goal, shoulder_pan=.5)
        c.ik.move = slow
        c.press('wrist', 0, 1, .5)
        worker = threading.Thread(target=c.tick)
        worker.start()
        self.assertTrue(begun.wait(2))
        c.release()
        resume.set()
        worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertEqual(c.goal['shoulder_pan'], 0)

    def test_gripper_units_limits_and_invalid_input(self):
        c = self.controller
        c.press('joint', 'gripper', -1, .5)
        c.tick()
        self.assertEqual(c.goal['gripper'], 49.5)
        c.limits['gripper'] = [49.5, 100]
        self.advance()
        self.assertEqual(c.goal['gripper'], 49.5)
        self.assertIn('Rejected', c.status)
        for step in (float('nan'), float('inf'), -1, 2):
            with self.assertRaises(ValueError):
                c.press('joint', 'gripper', 1, step)

    def test_ik_from_measured_pose_and_infeasible(self):
        c = self.controller
        measured = dict(c.measured)
        pose = c.ik.pose(measured)
        accepted = 0
        for axis in range(3):
            for sign in (-1, 1):
                try:
                    target = c.ik.move(measured, axis, sign * .5, pose[:3, :3])
                except ValueError:
                    continue
                delta = (c.ik.pose(target)[:3, 3] - pose[:3, 3]) * 1000
                expected = np.zeros(3)
                expected[axis] = sign * .5
                self.assertLess(np.linalg.norm(delta - expected), .1)
                accepted += 1
        self.assertGreaterEqual(accepted, 2)
        with self.assertRaises(ValueError):
            c.ik.move(measured, 0, 10000, pose[:3, :3])
        # Use feedback as the IK seed and the latched command as the target origin.
        c.goal['shoulder_pan'] = .2
        seen = []
        def capture(measurement, axis, distance, orientation, reference):
            seen.append((dict(measurement), dict(reference)))
            return dict(c.goal)
        c.ik.move = capture
        c.press('wrist', 0, 1, .5)
        c.tick()
        self.assertEqual(seen[0], (c.measured, c.goal))

    def test_wrist_taps_accumulate_within_measured_tracking_limit(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from robot_calibration.collection.collect_robot_calibration import LeRobotArm

        for axis, sign in ((0, 1), (2, -1)):
            with self.subTest(axis=axis):
                arm = Mock(spec=LeRobotArm)
                arm.read.return_value = self.arm.read()
                arm.raw_positions.side_effect = lambda goal: {j: round(v * 4095 / 360) for j, v in goal.items()}
                arm.normalized_positions.side_effect = lambda ticks: {j: v * 360 / 4095 for j, v in ticks.items()}
                arm.recovery = SimpleNamespace(bounds=dict.fromkeys(JOINTS, (-2048, 2048)))
                c = JogController(arm, self.controller.limits, self.controller.ik, clock=lambda: self.now)
                c.raw_measured = c.raw(c.measured)
                origin = c.ik.pose(c.goal)[:3, 3].copy()
                for _ in range(20):
                    c.press('wrist', axis, sign, .25)
                    c.release(finish_tap=True)
                    c.apply_jog_input()
                self.assertGreater(arm.send.call_count, 1)
                self.assertLess(arm.send.call_count, 20)
                self.assertIn('tracking limit', c.status)
                reference = c.horizontal_reference['goal'] if c.horizontal_reference else c.goal
                self.assertGreater(sign * (c.ik.pose(reference)[axis, 3] - origin[axis]) * 1000, .4)
                for call in arm.send.call_args_list:
                    goal = call.args[0]
                    self.assertEqual(goal['gripper'], c.measured['gripper'])
                    self.assertLessEqual(max(abs(c.raw(goal)[j] - c.raw_measured[j]) for j in ARM), 8)

    def test_horizontal_shoulder_waits_for_measured_height(self):
        from unittest.mock import Mock
        c = self.controller
        c.raw = lambda angles: {j: round(v * 10) for j, v in angles.items()}
        c.arm.normalized_positions = lambda ticks: {j: v / 10 for j, v in ticks.items()}
        c.arm.raw_positions = c.raw
        c.ik = Mock()
        def pose(angles):
            transform = np.eye(4)
            transform[2, 3] = (angles['elbow_flex'] - angles['shoulder_lift']) / 1000
            return transform
        c.ik.pose.side_effect = pose
        target = c.goal | {'elbow_flex': .5, 'shoulder_lift': .5}
        self.assertEqual(c.level_shoulder_goal(c.measured, c.goal, target, 0), target | {'shoulder_lift': 0})
        self.assertEqual(c.level_shoulder_goal(c.measured | {'elbow_flex': .2}, c.goal, target, 0),
                         target | {'shoulder_lift': .2})
        self.assertEqual(c.level_shoulder_goal(c.measured | {'elbow_flex': .5}, c.goal, target, 0), target)

    def test_real_worker_hold_cadence_and_release(self):
        import time
        c = self.controller
        c.clock = time.monotonic
        c.heartbeat = time.monotonic()
        worker = threading.Thread(target=c.run)
        c.press('joint', 'shoulder_pan', 1, .5)
        worker.start()
        try:
            until = time.monotonic() + .36
            while time.monotonic() < until:
                c.pulse()
                time.sleep(.02)
            c.release()
            held = dict(c.goal)
            time.sleep(.15)
            self.assertEqual(c.goal, held)
            self.assertGreaterEqual(c.goal['shoulder_pan'], .5 + 1.99*360/4095)
            self.assertLessEqual(c.goal['shoulder_pan'], .5 + 3.01*360/4095)
        finally:
            c.stop()
            worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertFalse(c.fault)

    def test_wrist_temperature_spike_requires_three_fresh_addressed_reads(self):
        from unittest.mock import Mock, call
        from manipulation.controller.placement_guards import validate_motion_temperatures

        for wrist, elbow, replies, fault in (
                (45, 35, [43, 36, 36], None),
                (45, 35, [43, 45], RuntimeError),
                (45, 35, [None], RuntimeError),
                (45, 35, [TimeoutError()], TimeoutError),
                (60, 35, [], RuntimeError),
                (45, 45, [], RuntimeError)):
            with self.subTest(wrist=wrist, elbow=elbow, replies=replies):
                bus = Mock()
                bus.read.side_effect = replies
                temperatures = dict.fromkeys(JOINTS, 36) | {'wrist_roll': wrist, 'elbow_flex': elbow}
                evidence = []
                def check():
                    validate_motion_temperatures(temperatures, bus, evidence, clock=lambda: 0., sleep=lambda _: None)
                if fault:
                    with self.assertRaises(fault):
                        check()
                else:
                    check()
                    self.assertEqual([(r['joint'], r['temperature']) for r in evidence],
                                     [('wrist_roll', value) for value in replies])
                self.assertEqual(bus.mock_calls, [call.read('Present_Temperature', 'wrist_roll',
                                                            normalize=False, num_retry=0)] * len(replies))

    def test_move_waits_for_stable_cool_feedback_before_dispatch(self):
        from unittest.mock import Mock, patch
        c = self.controller
        c.arm = Mock()
        c.raw = dict
        c.wait_for_cooling = True
        c.arm.recovery.bounds = dict.fromkeys(JOINTS, (0, 100))
        c.goal = dict.fromkeys(JOINTS, 20)
        c.arm.normalized_positions = dict
        registers = {name: dict.fromkeys(JOINTS, value) for name, value in (
            ('Operating_Mode', 0), ('Lock', 1), ('Torque_Enable', 1), ('Goal_Position', 20),
            ('Present_Position', 20), ('Status', 0), ('Present_Load', 0), ('Present_Current', 0),
            ('Present_Temperature', 36))}
        c.arm.bus.sync_read.side_effect = lambda name, **_: registers[name]
        c.arm.bus.read.side_effect = [39, 52, 48, 61]

        with patch.object(c, 'apply_jog_input') as dispatch:
            for temperature in (46, 51, 42, 42, 43, 41, 41):
                registers['Present_Temperature']['gripper'] = temperature
                c.tick()
                dispatch.assert_not_called()
            registers['Operating_Mode'].pop('gripper')
            c.tick()
            registers['Operating_Mode']['gripper'] = 0
            for temperature in (39, 39):
                registers['Present_Temperature']['gripper'] = temperature
                c.tick()
                dispatch.assert_not_called()
            registers['Present_Position']['elbow_flex'] += 1
            c.tick()
            dispatch.assert_called_once_with()
            self.assertEqual(c.raw_measured, registers['Present_Position'])
            self.assertEqual(c.last_feedback, self.now)
            self.assertEqual([name for name, _ in self.events if name.startswith('motor_temperature')],
                             ['motor_temperature_hold', 'motor_temperature_resumed'])

            registers['Present_Temperature']['gripper'] = 46
            with self.assertRaisesRegex(RuntimeError, 'immediate stop'):
                c.tick()
            c.arm.bus.read.side_effect = [49]
            c.tick()
            registers['Status']['gripper'] = 1
            with self.assertRaisesRegex(RuntimeError, 'motor fault'):
                c.tick()
            dispatch.assert_called_once_with()
        c.arm.send.assert_not_called()
        c.arm.bus.sync_write.assert_not_called()

    def test_all_joint_feedback_guards_keep_default_placement_behavior(self):
        from unittest.mock import Mock
        from manipulation.controller.placement_guards import check_feedback
        bus = Mock()
        start = dict.fromkeys(JOINTS, 1000)
        goal = dict(start, wrist_roll=1010, gripper=1010)
        actual = dict(goal)
        def read(name, **kwargs):
            return dict({'Present_Position': actual, 'Goal_Position': goal,
                'Torque_Enable': dict.fromkeys(JOINTS, 1),
                'Status': dict.fromkeys(JOINTS, 0),
                'Present_Temperature': dict.fromkeys(JOINTS, 25),
                'Present_Load': dict.fromkeys(JOINTS, 0),
                'Present_Current': dict.fromkeys(JOINTS, 0)}[name])
        bus.sync_read.side_effect = read
        bounds = dict.fromkeys(JOINTS, (900, 1100))
        actual['wrist_roll'] -= 12
        def inside_path(sample, expected):
            return abs(sample['wrist_roll'] - expected['wrist_roll']) * .0005 <= .010
        check_feedback(bus, start, goal, bounds, active=JOINTS, path_contains=inside_path)
        actual['wrist_roll'] -= 9
        with self.assertRaisesRegex(RuntimeError, 'checked path'):
            check_feedback(bus, start, goal, bounds, active=JOINTS, path_contains=inside_path)
        actual['wrist_roll'] = goal['wrist_roll']
        with self.assertRaisesRegex(RuntimeError, 'drift'):
            check_feedback(bus, start, goal, bounds)
        check_feedback(bus, start, goal, bounds, active=JOINTS, tracking_ticks=8)
        actual['gripper'] -= 9
        with self.assertRaisesRegex(RuntimeError, 'tracking'):
            check_feedback(bus, start, goal, bounds, active=JOINTS, tracking_ticks=8)
        actual['gripper'] = goal['gripper']
        actual['shoulder_lift'] = goal['shoulder_lift'] + 8
        check_feedback(bus, start, goal, bounds, active=JOINTS, tracking_ticks=8)
        actual['shoulder_lift'] += 1
        with self.assertRaisesRegex(RuntimeError, 'shoulder_lift: measured 1009, goal 1000'):
            check_feedback(bus, start, goal, bounds, active=JOINTS, tracking_ticks=8)
        actual['shoulder_lift'] = goal['shoulder_lift']
        actual['elbow_flex'] = 1012
        with self.assertRaisesRegex(RuntimeError, '8-tick elbow tracking'):
            check_feedback(bus, start, goal, bounds, active=JOINTS, tracking_ticks=8)
        check_feedback(bus, start, goal, bounds, active=JOINTS, tracking_ticks=None)
        actual['wrist_flex'] += 9
        with self.assertRaisesRegex(RuntimeError, 'wrist_flex: measured 1009, goal 1000'):
            check_feedback(bus, start, goal, bounds, active=JOINTS, tracking_ticks=None)
        actual['wrist_flex'] = goal['wrist_flex']
        actual['elbow_flex'] = 1101
        with self.assertRaisesRegex(RuntimeError, 'Actual-position envelope exceeded'):
            check_feedback(bus, start, goal, bounds, active=JOINTS, tracking_ticks=None)
        actual['elbow_flex'] = 1012
        actual['shoulder_lift'] = 1012
        with self.assertRaisesRegex(RuntimeError, 'shoulder_lift: measured 1012, goal 1000'):
            check_feedback(bus, start, goal, bounds, active=JOINTS, tracking_ticks=None)
        check_feedback(bus, start, goal, bounds, active=JOINTS, tracking_ticks=None,
                       shoulder_lift_tracking_ticks=None)
        actual['wrist_flex'] = 1009
        with self.assertRaisesRegex(RuntimeError, 'wrist_flex: measured 1009, goal 1000'):
            check_feedback(bus, start, goal, bounds, active=JOINTS, tracking_ticks=None,
                           shoulder_lift_tracking_ticks=None)

    def test_gripper_settling_pauses_writes_until_encoders_catch_up(self):
        from unittest.mock import Mock
        from types import SimpleNamespace
        from robot_calibration.collection.collect_robot_calibration import LeRobotArm
        c = self.controller
        arm = Mock(spec=LeRobotArm)
        c.arm = arm
        bus = arm.bus = Mock()
        bus.calibration = {j: SimpleNamespace(id=i) for i, j in enumerate(JOINTS)}
        arm.normalized_positions.side_effect = lambda values: LeRobotArm.normalized_positions(arm, values)
        bus._normalize.side_effect = lambda d: {i: x / 10 for i, x in d.items()}
        c.raw = lambda values: {j: round(v * 10) for j, v in values.items()}
        arm.recovery = SimpleNamespace(bounds=dict.fromkeys(JOINTS, (-1000, 1000)))
        actual = c.raw(c.goal)
        def read(name, **kwargs):
            if name == 'Present_Position':
                return dict(actual)
            if name == 'Goal_Position':
                return c.raw(c.goal)
            return dict.fromkeys(JOINTS, int(name in ('Torque_Enable', 'Lock')))
        bus.sync_read.side_effect = read
        c.press('joint', 'gripper', -1, 1)
        c.tick()
        self.now = .0065
        actual['gripper'] -= 1  # Nine ticks behind the new goal.
        c.tick()
        arm.send.assert_called_once()
        self.now = .12
        actual['gripper'] -= 8
        c.release()
        c.tick()
        self.assertIsNone(c.gripper_from)
        arm.send.assert_called_once()
        c.press('joint', 'gripper', -1, 1)
        c.tick()
        self.now += .31
        c.tick()
        self.assertTrue(c.close_blocked)
        self.assertEqual(arm.send.call_count, 2)
        # A late encoder catch-up releases only an automatic close request.
        actual['gripper'] = c.raw(c.goal)['gripper']
        c.feedback()
        c.press('joint', 'gripper', -1, .2)
        c.apply_jog_input()
        self.assertEqual(arm.send.call_count, 2)
        c.press('joint', 'gripper', -1, .2)
        c.apply_jog_input(check_tap=Mock())
        self.assertEqual(arm.send.call_count, 3)
        self.assertFalse(c.close_blocked)
        actual['gripper'] = c.raw(c.goal)['gripper']
        c.feedback()
        held = c.goal['gripper']
        c.press('joint', 'shoulder_pan', 1, .5)
        c.tick()
        self.assertEqual(c.goal['gripper'], held)
        c.press('joint', 'gripper', 1, 1)
        c.tick()
        self.assertGreater(c.goal['gripper'], held)
        c.tick()  # Reopening is confirmed by the next encoder sample.
        self.assertFalse(c.close_blocked)
        c.press('joint', 'gripper', 1, 1)
        c.tick()
        self.now += .31
        sent = arm.send.call_count
        c.tick()
        self.assertEqual(arm.send.call_count, sent)
        actual['gripper'] = c.raw(c.goal)['gripper']
        c.tick()
        self.assertIsNone(c.gripper_from)

    def test_stale_during_ik_discards_target(self):
        c = self.controller
        def slow(*args):
            self.now += .3
            return dict(c.goal, shoulder_pan=.5)
        c.ik.move = slow
        c.press('wrist', 0, 1, .5)
        c.tick()
        self.assertEqual(c.goal['shoulder_pan'], 0)

    def test_feedback_failure_latches_and_prevents_writes(self):
        c = self.controller
        def failed():
            raise ConnectionError('lost bus')
        c.feedback = failed
        c.press('joint', 'shoulder_pan', 1, .5)
        c.run()
        self.assertTrue(c.fault)
        self.assertFalse(any(e == 'command' for e, _ in self.events))


if __name__ == '__main__':
    unittest.main()
