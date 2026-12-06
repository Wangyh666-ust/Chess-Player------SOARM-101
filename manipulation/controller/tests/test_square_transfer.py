"""Square-transfer contract and device-free dispatch through the bench entry."""
import io
import math
import json
import time
import threading
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from manipulation.controller import pick_and_place as moves
from manipulation.controller import supervised_transfer as transfer
from manipulation.controller import visual_controller as visual
from manipulation.controller.tests.session_fixture import write_mock_session
from robot_calibration.records import JOINTS, read_json, write_json
from types import SimpleNamespace


class SquareTransfer(unittest.TestCase):
    def test_startup_reports_rank_one_edge_along_registered_board_axis(self):
        pose = dict(torque=dict.fromkeys(JOINTS, 0), final=dict.fromkeys(JOINTS, 0))
        # With the board rotated 90 degrees, moving toward rank 8 decreases base X.
        for base_x, distance in [(-.114, '114.0'), (-.154, '154.0')]:
            samples = [dict(q=[base_x, .080, math.pi / 2], residuals_m=[]) for _ in range(14)]
            with self.subTest(base_x=base_x), patch.object(moves, 'screen_from_encoders') as screen:
                with redirect_stdout(io.StringIO()) as output:
                    moves.screen_move({}, pose, samples, {}, {}, {}, None, None)
                self.assertIn(f'{distance} mm', output.getvalue())
                screen.assert_called_once_with({}, pose['final'], samples, {}, {}, {}, None, None)

    def test_move_uses_callers_scene_and_observed_orientation(self):
        board = {'d5': 'N', 'a8': 'k', 'g2': 'P'}
        trial = moves.move_trial('d5', 'b6', board, 90, (1., -2.))
        self.assertEqual(trial['neighbors'], [['a8', 'king'], ['g2', 'pawn']])
        self.assertEqual(trial['offset_mm'], [1., -2.])
        for destination, source_piece, yaw in [('a8', 'N', 90), ('b6', 'n', 90),
                                               ('b6', 'N', 0)]:
            with self.subTest(destination=destination, piece=source_piece, yaw=yaw), self.assertRaises(ValueError):
                moves.move_trial('d5', destination, board | {'d5': source_piece}, yaw, (0., 0.))

    def test_profiled_pieces_enter_supervised_preflight_from_square_cli(self):
        for symbol in 'PBRQK':
            with self.subTest(symbol=symbol), tempfile.TemporaryDirectory() as directory:
                def confirm(trial, limits, **options):
                    self.assertTrue(trial['profiled_square_transfer'])
                    self.assertEqual(trial['piece'], moves.KINDS[symbol.lower()])
                    self.assertEqual((trial['source'], trial['destination']), ('d3', 'c4'))
                    self.assertEqual((trial['neighbors'], trial['offset_mm'], trial['yaw_deg']),
                                     ([['h7', 'pawn']], [1., -2.], 0))
                    self.assertNotIn('aligned_pickup', options)
                    return False

                with patch.object(visual, 'require_unowned_port'), patch.object(visual, 'confirm_jog', side_effect=confirm) as ready, \
                        patch.object(visual, 'LeRobotArm') as arm:
                    self.assertEqual(moves.main(['d3', 'c4', '--occupants', f'd3={symbol}', 'h7=p',
                                                 '--yaw-deg', '0', '--offset-mm', '1', '-2', '--output',
                                                 str(Path(directory) / 'trial'), '--session',
                                                 str(write_mock_session(Path(directory))), '--execute']), 3)
                    ready.assert_called_once()
                    arm.assert_not_called()

    @unittest.skipUnless(moves.SESSION.exists(), 'local bench archives required')
    def test_registered_start_dispatches_to_both_policies(self):
        self.exercise_powered_runner(mixed=False)

    @unittest.skipUnless(moves.SESSION.exists(), 'local bench archives required')
    def test_stockfish_games_switch_profiles_with_one_powered_owner(self):
        self.exercise_powered_runner(mixed=True)

    @unittest.skipUnless(moves.SESSION.exists(), 'local bench archives required')
    def test_preflight_replaces_first_and_later_moves_before_dispatch(self):
        self.exercise_powered_runner(mixed=True, alternate=True)

    @unittest.skipUnless(moves.SESSION.exists(), 'local bench archives required')
    def test_interrupted_transfer_never_dispatches_a_replacement(self):
        self.exercise_powered_runner(mixed=True, interrupted=True)

    @unittest.skipUnless(moves.SESSION.exists(), 'local bench archives required')
    def test_bishop_waits_for_http_camera_in_square_runner(self):
        self.exercise_powered_runner(mixed=False, bishop=True)

    def exercise_powered_runner(self, *, mixed, bishop=False, alternate=False, interrupted=False):
        # Exercise the live branch with the R36 passive capture at the device
        # boundaries. The separate replay CLI exercises the actual eight screens.
        try:
            from manipulation.controller import e4_act
        except ModuleNotFoundError as exc:
            if exc.name == 'torch':
                self.skipTest('archived ACT dispatch requires the controller policy runtime')
            raise
        from manipulation.controller import pickup_trial, powered_placement
        from robot_calibration.collection import start_registration

        archive = Path('runs/robot-calibration/d4-b5-passive-r55')
        pose = read_json(archive / 'pose.json')
        registration = read_json(archive / 'registration.json')
        session = read_json(moves.SESSION)
        order = []

        class Arm:
            def __init__(self, port, robot_id):
                self.bus = Mock()
                self.bus.sync_read.side_effect = lambda name, **_: (
                    pose['final'] if name == 'Present_Position' else pose['torque'])
                self.operator = Mock()
                self.enabled = False

            def connect(self):
                order.append('connect')
                return session['hardware']

            def read(self):
                return session['initial']

            def normalized_positions(self, raw):
                return session['initial']

            def prepare_recovery(self, *args, shoulder_settle_ticks):
                self.shoulder_settle_ticks = shoulder_settle_ticks

            def recover(self, reason):
                self.enabled = False
                order.append('recover')

            def close(self):
                order.append('close')

        def seed(arm, *args, poll):
            poll()
            self.assertFalse(arm.enabled)
            arm.enabled = True
            order.append('seed')

        def register(camera, keys, output, **kwargs):
            if not mixed:
                self.assertIn(kwargs['square'], ('d5', 'b6', 'd3'))
            self.assertTrue(kwargs['wait_for_markers'])
            write_json(output / 'registration.json', registration)
            order.append('register')

        def screen(trial, observed, markers, *args):
            self.assertEqual(observed, pose)
            self.assertEqual(markers, registration['observations'])
            self.assertEqual(trial['neighbors'], [['a8', 'king']])
            order.append('screen')

        def run(controller, cameras, output, trial, markers, hardware, profile, feedback, **policies):
            self.assertTrue(controller.arm.enabled)
            self.assertEqual(controller.arm.shoulder_settle_ticks, 4)
            self.assertIn(trial['destination'], ('b6', 'd5'))
            self.assertEqual(markers, registration['observations'])
            self.assertFalse(policies['review_b5_wrist'])
            self.assertIsNotNone(policies['release_head'])
            self.assertTrue(callable(policies['act_close']) and callable(policies['act_place']))
            order.append('run')
            if 'after_withdraw' in policies:
                expected_hold = None if trial['source'] == 'd5' else 'observation-corridor'
                self.assertEqual(policies['initial_hold'], expected_hold)
                policies['after_withdraw'](lambda: (pose['final'], None), 'observation-corridor')
            return 0

        video = Mock()
        camera = Mock(latest_sample=(0, 0., None))
        video.cameras = {'fixed': camera, 'wrist': camera}
        video.close.return_value = {}
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            for obj, attr, replacement in (
                (visual, 'LeRobotArm', Arm), (visual, 'StepKeys', Mock()),
                (visual.signal, 'signal', Mock()), (visual, 'require_unowned_port', Mock()),
                (visual, 'confirm_jog', Mock(side_effect=AssertionError('unexpected approval'))),
                (powered_placement, 'StereoRecorder', Mock(return_value=video)),
                (pickup_trial, 'VideoRecorder', Mock(return_value=camera)),
                (start_registration, 'capture_registration', register), (moves, 'screen_move', screen),
                (visual.guards, 'encode_raw', Mock(return_value=session['initial'])),
                (visual.guards, 'seed_and_verify', seed),
                (e4_act, 'GraspACT', Mock()), (e4_act, 'HeightAwareRelease', Mock()), (transfer, 'run', run),
            ):
                stack.enter_context(patch.object(obj, attr, replacement))
            if bishop:
                import cv2
                import numpy as np
                from manipulation.controller.powered_placement import VideoRecorder
                fixed = VideoRecorder('http://offline/fixed', 15, (8, 6))
                video.cameras['fixed'] = fixed
                output = Path(tmp) / 'bishop'
                def start(directory, origin, *, poll):
                    fixed.directory = directory / 'fixed'
                    fixed.directory.mkdir()
                    fixed.origin = origin
                    def restored(previous, cv):
                        fixed.stop.set()
                        return np.zeros((6, 8, 3), dtype=np.uint8), 3, time.monotonic() - origin
                    attempts = iter([(None, None, 0.), OSError('camera disconnected'), restored])
                    def next_frame(previous, cv):
                        result = next(attempts)
                        if isinstance(result, Exception):
                            raise result
                        return result(previous, cv) if callable(result) else result
                    with (patch.object(fixed, '_recognition_frame', side_effect=next_frame),
                          patch.object(cv2, 'VideoWriter', return_value=Mock()),
                          patch.object(fixed.stop, 'wait')):
                        fixed._capture()
                        fixed.check()
                    self.assertTrue(fixed.ready.is_set())
                    poll()
                video.start.side_effect = start
                def run_bishop(controller, cameras, directory, trial, *args, **policies):
                    self.assertEqual(trial['piece'], 'bishop')
                    self.assertTrue(controller.arm.enabled)
                    self.assertIs(policies['side_camera'], video.cameras['angetube'])
                    self.assertNotIn('act_close', policies)
                    return 0
                with (patch.object(visual, 'confirm_jog', return_value=True),
                      patch.object(transfer, 'run', run_bishop)):
                    code = moves.run_move('d3', 'c4', position={'d3': 'B', 'a8': 'k'}, yaw_deg=0,
                                          output=output, replay_from=None, offset_mm=(0, 0),
                                          session=moves.SESSION, **moves.BENCH)
                self.assertEqual(code, 0)
                self.assertEqual(order, ['connect', 'register', 'screen', 'register', 'seed', 'recover', 'close'])
                events = [json.loads(line) for line in (output / 'samples.jsonl').read_text().splitlines()]
                self.assertEqual([(e['event'], e['view']) for e in events if 'next_frame' in e],
                                 [('camera_disconnected', 'fixed'), ('camera_reconnected', 'fixed')])
                return
            if mixed:
                import chess
                from gameplay import chess_game
                from gameplay.tests.test_chess_game import snapshot
                if not chess_game.BUNDLED_ENGINE.is_file():
                    self.skipTest('bundled Stockfish required')
                ready = stack.enter_context(patch.object(visual, 'confirm_jog', return_value=True))
                if alternate:
                    def stream(directory, origin, **kwargs):
                        def refresh():
                            for cam in video.cameras.values():
                                cam.latest_sample = (0, time.monotonic() - origin, None)
                        video.check.side_effect = refresh
                    video.start.side_effect = stream
                for fen, line, pieces in (
                    ('1R6/4N3/8/8/k7/8/2K5/8 w - - 0 1', ('e7c6','a4a3','b8a8'), ('knight','rook')),
                    ('1N1KR3/k7/8/8/8/8/8/8 w - - 0 1', ('d8c7','a7a8','b8c6'), ('king','knight')),
                ):
                    ready.reset_mock()
                    board = chess.Board(fen)
                    votes = [snapshot(board), snapshot(board)]
                    for move in line:
                        board.push_uci(move)
                        votes.append(snapshot(board))
                    votes.insert(-1, votes[-2])  # Reconfirm second pickup after its route screen.
                    self.assertTrue(board.is_checkmate())
                    observed = Mock(side_effect=votes)
                    readings = []
                    attempted = []
                    stockfish = chess_game.stockfish_move
                    rejected_positions = set()
                    def select(engine, position, candidates):
                        fen = position.fen()
                        if alternate and fen not in rejected_positions:
                            rejected_positions.add(fen)
                            expected = chess.Move.from_uci(line[0] if not position.move_stack else line[-1])
                            other = [m for m in candidates if not position.is_capture(m)
                                     and position.piece_type_at(m.from_square) != position.piece_type_at(expected.from_square)]
                            return next((m for m in other if position.piece_type_at(m.from_square) == chess.KNIGHT), other[0])
                        return stockfish(engine, position, candidates)

                    def screen_turn(trial, encoders, observations, *args):
                        attempted.append(trial['notation'])
                        if alternate and trial['notation'] not in line:
                            raise moves.PreflightRejected('injected blocked route')
                        readings.append(trial['piece'])
                        self.assertEqual(observations, registration['observations'])
                    def run_turn(controller, cameras, output, trial, markers, *args, **policies):
                        kind = trial['piece']
                        self.assertTrue(controller.arm.enabled)
                        self.assertTrue(all(callable(cam.on_connection) for cam in cameras.cameras.values()))
                        self.assertIs(policies['side_camera'], cameras.cameras['angetube'])
                        self.assertTrue(callable(cameras.start.call_args.kwargs['poll']))
                        for key in ('aligned_pickup', 'act_close', 'act_place', 'release_head'):
                            self.assertEqual(key in policies, kind == 'knight')
                        self.assertEqual(bool(trial.get('profiled_square_transfer')), kind != 'knight')
                        self.assertEqual(policies['initial_hold'], None if kind == pieces[0] else 'held')
                        order.append(kind)
                        if interrupted:
                            return 4
                        policies['after_withdraw'](lambda: (pose['final'], None), 'held')
                        return 0
                    order.clear()
                    with (patch.object(chess_game, 'live_observer', return_value=observed),
                          patch.object(chess_game, 'stockfish_move', select),
                          patch.object(moves, 'screen_move', screen_turn),
                          patch.object(moves, 'screen_from_encoders', screen_turn),
                          patch.object(transfer, 'run', run_turn)):
                        code = chess_game.main(['--execute', '--fen', fen, '--output', str(Path(tmp) / line[0])])
                    if interrupted:
                        self.assertEqual(code, 4)
                        self.assertEqual(readings, [pieces[0]])
                        self.assertEqual([x for x in order if x != 'register'],
                                         ['connect', 'seed', pieces[0], 'recover', 'close'])
                        continue
                    self.assertEqual(code, 0)
                    self.assertEqual(readings, list(pieces))
                    if alternate:
                        ready.assert_called_once()
                        self.assertEqual(len(attempted), 4)
                        self.assertEqual(attempted[1::2], [line[0], line[-1]])
                    self.assertEqual([x for x in order if x != 'register'],
                                     ['connect', 'seed', *pieces, 'recover', 'close'])
                    self.assertEqual(observed.call_count, len(votes))
                return
            # Run the dispatched CLI in this process so device doubles stay in scope.
            def invoke(argv):
                self.assertEqual(argv[1:3], ['-m', 'manipulation.controller.pick_and_place'])
                return SimpleNamespace(returncode=moves.main(argv[3:]))
            # Isolate the launch boundary without replacing visual_controller's git invocation.
            stack.enter_context(patch.object(moves, 'subprocess', SimpleNamespace(run=invoke)))
            code = moves.pick_and_place('d5', 'b6', position={'d5': 'N', 'a8': 'k'}, yaw_deg=90,
                                        output=Path(tmp) / 'run')
            self.assertEqual(code, 0)
            self.assertEqual(order, ['connect', 'register', 'screen', 'register', 'seed', 'run', 'recover', 'close'])
            order.clear()
            first = moves.move_trial('d5', 'b6', {'a8': 'k', 'd5': 'N'}, 90, (0, 0))
            second = moves.move_trial('b6', 'd5', {'a7': 'k', 'b6': 'N'}, 90, (0, 0))
            game = Mock()
            game.following.side_effect = [second, None]
            game.turn_dir.return_value = Path(tmp) / 'game' / 'turn-002-b6d5'
            game.while_holding.side_effect = lambda operation, poll: operation(threading.Event())
            game.verify_before_start.side_effect = lambda poll: order.append('board')
            def screen_next(trial, encoders, observations, *args):
                self.assertEqual(trial, second)
                self.assertEqual(encoders, pose['final'])
                self.assertEqual(observations, registration['observations'])
                order.append('screen-next')
            stack.enter_context(patch.object(moves, 'screen_from_encoders', screen_next))
            code = moves.run_move(first['source'], first['destination'], position={'a8': 'k', 'd5': 'N'},
                                  yaw_deg=90, output=Path(tmp) / 'game' / 'turn-001-d5b6',
                                  replay_from=None, offset_mm=(0, 0), session=moves.SESSION, game=game,
                                  **moves.BENCH)
            self.assertEqual(code, 0)
            self.assertEqual(order, ['connect', 'register', 'screen', 'board', 'register', 'seed', 'run',
                                     'register', 'screen-next', 'board', 'register', 'run', 'recover', 'close'])
