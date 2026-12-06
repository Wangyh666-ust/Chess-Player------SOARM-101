"""Device-free checks for the supervised trial preview and confirmation gate."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import unittest
from unittest.mock import Mock, call, patch

import numpy as np

from robot_calibration.collection import start_registration as registration
from manipulation.controller import transfer_preflight as preflight
from manipulation.controller import visual_controller as jog
from manipulation.controller import powered_placement, supervised_transfer
from robot_calibration.records import read_json, write_json


class SupervisedTransferTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.sheet = self.root/'trials.csv'
        self.sheet.write_text(
            'order,role,piece,color,source,destination,layout,neighbors,'
            'source_offset_x_mm,source_offset_y_mm,yaw_deg,simulated_loaded_ticks\n'
            '10,challenge,bishop,white,c4,g4,combined,c5 king g5 queen e4 king,2.44,-1.19,0,2139\n'
        )

    def test_planner_keeps_polling_after_five_minutes_and_can_be_stopped(self):
        request = dict(phase='carry', start={'shoulder_pan': 1792}, trial={'square_transfer': True})
        plan = dict(phase='carry', start=request['start'], clearance={'clear': True})
        for stop in (False, True):
            with self.subTest(stop=stop):
                folder = self.root / str(stop)
                child = Mock(returncode=0)
                now = 0.
                def poll():
                    nonlocal now
                    now += 100.
                    if now >= 300 and stop:
                        raise InterruptedError('Operator stop')
                child.poll.side_effect = lambda: None if stop or now < 300 else 0
                with (patch.object(supervised_transfer.subprocess, 'Popen', return_value=child),
                      patch.object(supervised_transfer.time, 'monotonic', side_effect=lambda: now),
                      patch.object(supervised_transfer, 'read_json', return_value=plan)):
                    if stop:
                        with self.assertRaises(InterruptedError):
                            supervised_transfer.plan_phase(request, folder, poll)
                        child.kill.assert_called_once()
                    else:
                        self.assertEqual(supervised_transfer.plan_phase(request, folder, poll), plan)
                        child.kill.assert_not_called()
                self.assertEqual(now, 300.)
                child.wait.assert_called_once()

    def test_descent_worker_discards_an_unfinished_query_on_timeout_or_stop(self):
        for stop in (True, False):
            with self.subTest(stop=stop):
                worker = supervised_transfer.DescentPlanner()
                child = Mock()
                child.poll.return_value = None
                folder = self.root / str(stop)
                def poll():
                    if stop:
                        raise InterruptedError('Operator stop')
                with patch.object(supervised_transfer.subprocess, 'Popen', return_value=child):
                    request = dict(phase='grasp-correction', start={'shoulder_pan': 1792})
                    if stop:
                        with self.assertRaises(InterruptedError):
                            supervised_transfer.plan_phase(request, folder, poll, descent_planner=worker)
                    else:
                        self.assertIsNone(supervised_transfer.plan_phase(
                            request, folder, poll, descent_planner=worker, optional_route=True, optional_seconds=0))
                        self.assertFalse(read_json(folder / 'plan.json')['clearance']['clear'])
                child.kill.assert_called_once()
                child.wait.assert_called_once()
                self.assertIsNone(worker.child)

    def test_planner_session_reuses_registered_scene_and_updates_each_phase_request(self):
        try:
            from manipulation.controller import supervised_transfer_plan as planner
        except ModuleNotFoundError as exc:
            if exc.name == 'pybullet':
                self.skipTest('simulation runtime required')
            raise
        model = SimpleNamespace(geo=SimpleNamespace(command=dict), pitch=0., world=SimpleNamespace(client=1))
        new_model = SimpleNamespace(geo=model.geo, pitch=0., world=SimpleNamespace(client=2))
        first = dict(trial={'source': 'c6'}, phase='descend', start={'shoulder_lift': 2118})
        second = first | dict(phase='grasp-correction', start={'shoulder_lift': 2117}, held=first['start'])
        carry = second | dict(phase='carry', clamped_at=second['start'])
        lower = carry | dict(phase='lower', held={'shoulder_lift': 2140})
        opening = lower | dict(phase='open', start={'shoulder_lift': 2155})
        withdrawal = opening | dict(phase='withdraw', before_open=opening['start'])
        folders = []
        changed_scene = withdrawal | dict(registration=[{'different': True}])
        requests = [first, second, carry, lower, opening, withdrawal, changed_scene]
        for i, request in enumerate(requests):
            folder = self.root / str(i)
            folder.mkdir()
            write_json(folder / 'request.json', request)
            folders.append(folder)
        def plan(model, trial, phase, request, *, neighbors):
            self.assertEqual(model.goal, request['start'])
            self.assertEqual(model.pitch, 0.)
            model.pitch = 1.
            return request
        stream = StringIO(''.join(json.dumps(str(p)) + '\n' for p in folders))
        with (patch.object(planner.sys, 'stdin', stream), patch.object(planner, 'setup_model', side_effect=[model, new_model]) as setup,
              patch.object(planner, 'spawn_trial_neighbors') as neighbors, patch.object(planner, 'plan_route', side_effect=plan),
              patch.object(planner.planner.pb, 'disconnect') as disconnect):
            self.assertEqual(planner.phase_session(), 0)
        self.assertEqual(setup.call_args_list, [call(first), call(changed_scene)])
        self.assertEqual(neighbors.call_args_list, [call(model, first['trial']), call(new_model, changed_scene['trial'])])
        self.assertEqual(disconnect.call_args_list, [call(1), call(2)])
        self.assertEqual([read_json(folder / 'plan.json') for folder in folders], requests)

    def test_nested_feedback_proofs_reuse_a_separate_worker(self):
        worker = supervised_transfer.PhasePlanner()
        nested_workers = []
        def query(session, output, cycle, optional_seconds):
            if output == 'outer':
                cycle()
            else:
                self.assertTrue(worker.in_query)
                self.assertIsNot(session, worker)
                nested_workers.append(session)
            return 0, False
        with patch.object(supervised_transfer.PhasePlanner, '_query', query):
            for _ in range(2):
                worker.query('outer', lambda: worker.query('feedback', None, None), None)
        self.assertIs(nested_workers[0], nested_workers[1])
        self.assertFalse(worker.in_query)
        worker.close()
        self.assertIsNone(worker.feedback_planner)

    def test_preview_selects_one_setup_without_opening_devices(self):
        args = ['jog', '--preview-transfer-trial', str(self.sheet), '10']
        with (patch('sys.argv', args), redirect_stdout(StringIO()) as output,
              patch.object(jog, 'require_unowned_port') as ownership, patch.object(jog, 'LeRobotArm') as arm):
            jog.main()
        self.assertIn('white bishop · c4 → g4', output.getvalue())
        self.assertIn('queen on g5', output.getvalue())
        self.assertNotIn('2139', output.getvalue())
        ownership.assert_not_called()
        arm.assert_not_called()
        with self.assertRaises(ValueError):
            jog.load_transfer_trial(self.sheet, 11)

    def test_declining_local_confirmation_never_constructs_arm(self):
        args = ['jog', '--backend', 'lerobot', '--record-transfer-trial', str(self.sheet), '10',
                '--session', 'unused.json', '--port', 'unused-port', '--robot-id', 'unused-id',
                '--fixed-camera', 'unused-fixed', '--wrist-camera', 'unused-wrist',
                '--output', str(self.root/'declined')]
        session = dict(initial={}, profile='unused-profile', limits='unused-limits')
        with (patch('sys.argv', args), patch.object(jog, 'read_json', side_effect=[session, {}]),
              patch.object(jog, 'WristIK'), patch.object(jog, 'read_limits', return_value={}),
              patch.object(jog, 'require_unowned_port'), patch.object(jog, 'LeRobotArm') as arm,
              patch('tkinter.Tk'), patch('tkinter.messagebox.askokcancel', return_value=False) as confirm):
            jog.main()
        self.assertIn('Trial 10/12', confirm.call_args.args[1])
        self.assertIn('authorizes energizing', confirm.call_args.args[1])
        arm.assert_not_called()

    def test_declining_console_confirmation_never_constructs_arm(self):
        args = ['jog', '--backend', 'lerobot', '--record-transfer-trial', str(self.sheet), '10',
                '--console-transfer', '--session', 'unused.json', '--port', 'unused-port',
                '--robot-id', 'unused-id', '--fixed-camera', 'unused-fixed',
                '--wrist-camera', 'unused-wrist', '--output', str(self.root / 'declined')]
        session = dict(initial={}, profile='unused-profile', limits='unused-limits')
        with (patch('sys.argv', args), patch.object(jog, 'read_json', side_effect=[session, {}]),
              patch.object(jog, 'WristIK'), patch.object(jog, 'read_limits', return_value={}),
              patch.object(jog, 'require_unowned_port'), patch.object(jog, 'LeRobotArm') as arm,
              patch('tkinter.Tk'), patch.object(jog, 'TerminalOperator') as terminal,
              patch.object(jog, 'StepKeys') as keys):
            keys.return_value.event.return_value = 'stop'
            self.assertEqual(jog.main(), 3)
        self.assertIn('Enter authorizes energizing', keys.return_value.notify.call_args.args[0])
        terminal.return_value.discard_pending.assert_called_once()
        keys.return_value.close.assert_called_once()
        arm.assert_not_called()

    def test_fresh_low_start_blocks_seed_even_with_passing_preflight(self):
        self.exercise_automatic_start(handoff=False)

    def test_compact_start_accepts_extended_elbow_after_live_checks(self):
        self.exercise_automatic_start(handoff=True, compact_start=True)

    def test_game_readiness_runs_live_preflight_before_opening_the_powered_session(self):
        self.sheet.write_text(self.sheet.read_text().splitlines()[0] + ',game_total,notation\n'
                              '1,reference,knight,white,d4,b5,clear,,0,0,0,2100,4,1.Nb5\n')
        args = ['jog', '--backend', 'lerobot', '--record-transfer-trial', str(self.sheet), '1',
                '--console-transfer', '--automatic-transfer', str(self.root/'preflight'),
                '--capture-automatic-preflight', '--session', 'unused.json', '--port', 'unused-port',
                '--robot-id', 'unused-id', '--fixed-camera', 'fixed', '--wrist-camera', 'wrist',
                '--output', str(self.root/'attempt')]
        session = dict(initial={}, profile='unused-profile', limits='unused-limits')
        with (patch('sys.argv', args), patch.object(jog, 'read_json', side_effect=[session, {}]),
              patch.object(jog, 'WristIK'), patch.object(jog, 'read_limits', return_value={}),
              patch.object(jog, 'require_unowned_port'), patch.object(jog, 'LeRobotArm') as arm,
              patch('tkinter.Tk'), patch.object(jog, 'TerminalOperator'), patch.object(jog, 'StepKeys') as keys,
              patch.object(jog, 'capture_game_preflight', side_effect=ValueError('clearance blocked')) as preflight,
              redirect_stdout(StringIO())):
            keys.return_value.event.return_value = 'next'
            self.assertEqual(jog.main(), 4)
        preflight.assert_called_once()
        keys.return_value.notify.assert_called_once()
        self.assertIn('motor supply is on with torque off', keys.return_value.notify.call_args.args[0])
        arm.assert_not_called()

    def test_jogger_takes_over_without_another_seed_or_recovery(self):
        self.exercise_automatic_start(handoff=True)

    def exercise_automatic_start(self, handoff, compact_start=False):
        output = self.root / 'attempt'
        screened = self.root / 'preflight'
        screened.mkdir()
        write_json(screened / 'clearance.json', dict(trial=1, simulation_passed=True, automatic_start_ready=True))
        write_json(screened / 'registration.json', dict(observations=[]))
        self.sheet.write_text(self.sheet.read_text().splitlines()[0] + '\n'
                              '1,reference,pawn,white,c4,g4,clear,,0,0,0,2100\n')
        session_path = self.root / 'session.json'
        profile_path = self.root / 'profile.json'
        write_json(profile_path, {})
        raw = dict.fromkeys(jog.JOINTS, 2048)
        hardware = dict(calibration={})
        write_json(session_path, dict(hardware=hardware, initial={}, profile=str(profile_path),
                                      limits='unused-limits', recovery='unused-recovery'))
        args = ['jog', '--backend', 'lerobot', '--record-transfer-trial', str(self.sheet), '1',
                '--console-transfer', '--automatic-transfer', str(screened), '--session', str(session_path),
                '--port', 'unused-port', '--robot-id', 'unused-id', '--fixed-camera', 'unused-fixed',
                '--wrist-camera', 'unused-wrist', '--output', str(output)]

        if compact_start:
            self.sheet.write_text(self.sheet.read_text().splitlines()[0] + ',game_total,notation\n'
                                  '1,reference,knight,white,d4,b5,clear,,0,0,0,2100,4,1.Nb5\n')
            args += ['--capture-automatic-preflight', '--compact-start']
            raw['elbow_flex'] = 2697

        class Arm:
            bus = SimpleNamespace(is_connected=True)
            operator = Mock()
            enabled = False
            connect = Mock(return_value=hardware)
            read = Mock(return_value=dict.fromkeys(jog.JOINTS, 50.))
            normalized_positions = Mock(return_value=read.return_value)
            prepare_recovery = Mock()
            recover = Mock()
            close = Mock()

            def __init__(self, *_):
                pass

        def capture(_camera, _keys, directory, **_):
            write_json(directory / 'registration.json', dict(observations=[]))

        def seed_arm(arm, *_):
            arm.enabled = True

        def open_panel(controller, *_, **kwargs):
            self.assertTrue(kwargs['jogger_handoff'])
            self.assertTrue(controller.jogger_handoff)
            self.assertIs(controller, automatic.call_args.args[0])
            self.assertIs(controller.arm, seed.call_args.args[0])
            Arm.recover.assert_not_called()
            Arm.close.assert_not_called()
            origin = stereo.return_value.start.call_args.args[1]
            for camera in stereo.return_value.cameras.values():
                camera.latest_sample = (0, jog.time.monotonic() - origin, None)
            controller.emit('feedback', registers={'Present_Position': raw})
            self.assertTrue(controller.emit('supervised_transfer_stage', stage='withdrawn'))
            controller.stop('Trial ended — supervise recovery')

        measured = dict(tip_board_mm=[93.8, 93.6, 92. if handoff else 52.1], elbow_raw=2583,
                        reference_height_mm=92., minimum_height_mm=75., automatic_start_ready=handoff or compact_start)
        with (patch('sys.argv', args), patch.object(jog, 'WristIK'),
              patch.object(jog, 'read_limits', return_value=None), patch.object(jog, 'require_unowned_port'),
              patch.object(jog, 'confirm_jog', return_value=True), patch.object(jog, 'LeRobotArm', Arm),
              patch.object(jog, 'StepKeys'), patch.object(jog.signal, 'signal'),
              patch.object(jog, 'confirmed_pose_ticks', return_value=raw),
              patch.object(jog.guards, 'seed_and_verify', side_effect=seed_arm) as seed,
              patch.object(supervised_transfer, 'run', return_value=supervised_transfer.JOGGER_HANDOFF) as automatic,
              patch.object(jog, 'panel', side_effect=open_panel) as panel,
              patch.object(jog.JogController, 'tick'),
              patch.object(powered_placement, 'StereoRecorder') as stereo,
              patch.object(registration, 'capture_registration', side_effect=capture),
              patch.object(registration, 'median_fit'),
              patch.object(registration, 'displacement', return_value=(np.zeros(3), 0.)),
              patch.object(registration, 'transfer_start_setup', return_value=measured), redirect_stdout(StringIO())):
            stereo.return_value.close.return_value = {}
            stereo.return_value.cameras = {view: Mock(latest_sample=(0, 0., None)) for view in ('fixed', 'wrist')}
            self.assertEqual(jog.main(), None if handoff else 4)
        if handoff:
            seed.assert_called_once()
            panel.assert_called_once()
            Arm.recover.assert_called_once()
        else:
            seed.assert_not_called()
            panel.assert_not_called()
            Arm.recover.assert_not_called()
        Arm.close.assert_called_once()
        self.assertEqual((output / 'completed-by-jogger').is_file(), handoff)

    def test_passive_capture_reads_and_disconnects_without_motor_writes(self):
        self.sheet.write_text(self.sheet.read_text().splitlines()[0] + '\n'
                              '2,reference,knight,black,c4,g4,clear,,0,0,0,2140\n')
        args = SimpleNamespace(sheet=self.sheet, trial=2, session=self.root / 'session.json',
                               output=self.root / 'capture', port='mock-port',
                               robot_id='mock-id', fixed_camera='fixed', wrist_camera='wrist')
        raw = dict.fromkeys(jog.JOINTS, 2048)
        torque = dict.fromkeys(jog.JOINTS, 0)
        hardware = dict(registers={'Torque_Enable': torque})
        profile = self.root / 'profile.json'
        write_json(profile, {})
        write_json(args.session, dict(hardware=hardware, profile=str(profile), limits='mock-limits'))
        with (patch.object(preflight, 'require_unowned_port'), patch.object(preflight, 'read_limits', return_value=None),
              patch.object(preflight, 'LeRobotArm') as arm_type, patch.object(preflight, 'StereoRecorder') as stereo,
              patch.object(preflight, 'capture_registration') as register, redirect_stdout(StringIO())):
            arm = arm_type.return_value
            arm.connect.return_value = hardware
            arm.bus.sync_read.side_effect = [raw, raw, torque]
            arm.normalized_positions.return_value = dict.fromkeys(jog.JOINTS, 50.)
            preflight.capture(args)
        camera = stereo.return_value
        self.assertEqual(arm.method_calls, [call.connect(), call.bus.sync_read('Present_Position', normalize=False, num_retry=0),
                                           call.normalized_positions(raw), call.bus.sync_read('Present_Position', normalize=False, num_retry=0),
                                           call.normalized_positions(raw), call.bus.sync_read('Torque_Enable', normalize=False, num_retry=0),
                                           call.close()])
        register.assert_called_once_with(camera.cameras['fixed'], [], args.output, check_session=camera.check)
        snapshot = read_json(args.output / 'passive-snapshot.json')
        self.assertEqual(snapshot['trial']['order'], 2)
        self.assertFalse(snapshot['motion_ready'])


if __name__ == '__main__':
    unittest.main()
