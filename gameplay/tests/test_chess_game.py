"""Offline checks for wiring board recognition and legal engine choices to the arm."""
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

try:
    import chess
except ModuleNotFoundError as exc:
    raise unittest.SkipTest('Game tests require the controller chess dependency') from exc

from gameplay import chess_game as game
from manipulation.controller.tests.session_fixture import write_mock_session


def snapshot(board):
    labels = dict.fromkeys(game.vision.SQUARES, 'empty')
    for square, piece in board.piece_map().items():
        labels[chess.square_name(square)] = ('w' if piece.color else 'b') + piece.symbol().upper()
    return {'local': labels}


class VisionGame(unittest.TestCase):
    def test_five_fresh_voting_windows_feed_the_square_controller(self):
        board = chess.Board('7k/8/2b5/8/K2N4/8/8/8 w - - 0 1')
        now = [0.]
        leases = set()
        rows = [dict(square=s, final={'class_id': game.vision.LABELS.index(label)} if label != 'empty' else None)
                for s, label in snapshot(board)['local'].items()]

        def get(path):
            if path != '/status':
                leases.add(path)
                return b'', {}
            start = 2 * int(now[0] // 2)
            # The first collection gets an empty expected window. The next
            # collection must acquire five fresh windows before engine dispatch.
            window = dict(window_start=start, window_end=start + 2, frames=0 if start == 4 else 12)
            cameras = [dict(camera_index=i, seq=int(now[0]*15), fresh=True, grid_valid=True) for i in range(2)]
            grid = dict(voting=dict(publish_period_s=2, last_completed_window=window), squares=rows,
                        cameras=cameras, pair_skew_ms=1)
            return json.dumps({'collection': {'grid_pipeline': grid}}).encode(), {}

        def sleep(seconds):
            now[0] += seconds

        observations = []
        def observe():
            observed = game.vision.collect('', None, get=get, clock=lambda: now[0], sleep=sleep,
                                           window_count=5, use_qwen=False)
            observations.append(observed)
            return observed
        uci = chess.Move.from_uci('d4b5')
        engine = Mock(return_value=uci)
        session = game.Game(observe, engine, None)
        trial, occupants = session.first(None)
        self.assertEqual(len(observations[0]['windows']), 5)
        self.assertGreater(observations[0]['windows'][0]['window_start'], 4)
        self.assertEqual(leases, set(game.vision.LEASE))
        self.assertCountEqual(engine.call_args.args[1], list(board.legal_moves))
        self.assertEqual(trial['notation'], 'd4b5')
        self.assertEqual(occupants, {'d4':'N', 'a4':'K', 'c6':'b', 'h8':'k'})

    def test_retries_incomplete_camera_vote_and_engine_timeout_before_dispatch(self):
        board = chess.Board('7k/8/2b5/8/K2N4/8/8/8 w - - 0 1')
        observe = Mock(side_effect=[game.vision.IncompleteVote('4/5 windows'), snapshot(board)])
        engine = Mock(side_effect=[TimeoutError(), chess.Move.from_uci('d4b5')])
        trial, _ = game.Game(observe, engine, None).first(None)
        self.assertEqual(trial['notation'], 'd4b5')
        self.assertEqual(observe.call_count, 2)
        self.assertEqual(engine.call_args_list[0], engine.call_args_list[1])

    def test_capture_handoff_on_first_and_later_turns(self):
        board = chess.Board('7k/8/1r2b3/3N4/8/8/8/7K w - - 0 1')
        first_clear = snapshot(board)
        first_clear['local']['b6'] = 'empty'
        first = board.copy()
        first.push_san('Nxb6')
        black = first.copy()
        black.push_san('Bd5+')
        second_clear = snapshot(black)
        second_clear['local']['d5'] = 'empty'
        wrong = snapshot(black)
        wrong['local']['b6'] = 'empty'
        unsure = snapshot(black)
        unsure['local']['d5'] = 'unsure'
        end = black.copy()
        end.push_san('Nxd5')
        observations = [snapshot(board), snapshot(board), first_clear, unsure, first_clear, unsure, snapshot(first),
                        snapshot(black), wrong, unsure, second_clear, snapshot(black), second_clear, snapshot(end)]
        engine = Mock(side_effect=[chess.Move.from_uci(m) for m in ['d5b6', 'b6d5']])
        with tempfile.TemporaryDirectory() as tmp:
            session = game.Game(Mock(side_effect=observations), engine, Path(tmp))
            trial, position = session.first(None)
            self.assertEqual(trial['notation'], 'd5b6')
            self.assertNotIn('b6', position)
            self.assertEqual(session.board.fen(), board.fen())
            session.verify_before_start(lambda: None)
            trial = session.following(threading.Event())
            self.assertEqual(trial['notation'], 'b6d5')
            self.assertEqual(trial['neighbors'], [['h1', 'king'], ['h8', 'king']])
            self.assertEqual(session.board.fen(), black.fen())
            session.verify_before_start(lambda: None)
            self.assertIsNone(session.following(threading.Event()))
            self.assertEqual(session.board.fen(), end.fen())
            self.assertEqual(session.observe.call_count, len(observations))

    def test_snapshot_without_capture_removal_stops_before_arm_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            board = chess.Board('7k/8/2b5/1q6/K2N4/8/8/8 w - - 0 1')
            saved = Path(tmp) / 'board.json'
            saved.write_text(json.dumps(snapshot(board)))
            # The capture is screened with the victim removed in the model.
            # The physical board must then confirm removal before any dispatch.
            (Path(tmp) / 'pose.json').write_text('{}')
            (Path(tmp) / 'registration.json').write_text('{"observations":[]}')
            with (patch.object(game, 'stockfish_move', return_value=chess.Move.from_uci('d4b5')),
                  patch.object(game, 'SESSION', write_mock_session(Path(tmp))),
                  patch('manipulation.controller.pick_and_place.screen_move') as screen,
                  patch('manipulation.controller.visual_controller.main') as powered,
                  self.assertRaises(SystemExit) as stopped):
                game.main(['--snapshot', str(saved), '--replay-from', tmp, '--output', str(Path(tmp) / 'run')])
            self.assertEqual(stopped.exception.code, 2)
            screen.assert_called_once()
            powered.assert_not_called()

    def test_rejected_capture_does_not_change_board_or_turn(self):
        board = chess.Board('7k/8/2b5/1q6/K2N4/8/8/8 w - - 0 1')
        capture, quiet = map(chess.Move.from_uci, ('d4b5', 'a4a3'))
        with tempfile.TemporaryDirectory() as tmp:
            observer = Mock(return_value=snapshot(board))
            engine = Mock(side_effect=[capture, quiet])
            session = game.StockfishGame(observer, engine, Path(tmp))
            trial, _ = session.first(board.fen())
            proof = object()
            screen = Mock(side_effect=[game.PreflightRejected('route blocked'), proof])
            replacement, result = session.screen_candidates(trial, screen, lambda: time.sleep(.001))
            self.assertIs(result, proof)
            self.assertEqual(replacement['notation'], quiet.uci())
            self.assertIn(['b5', 'queen'], replacement['neighbors'])
            self.assertEqual(session.board.fen(), board.fen())
            self.assertEqual(session.turn_count, 1)
            self.assertNotIn(capture, engine.call_args_list[1].args[1])
            self.assertEqual(observer.call_count, 1)
            self.assertFalse(session.rejected)

    def test_preflight_fault_does_not_select_another_move(self):
        board = chess.Board()
        with tempfile.TemporaryDirectory() as tmp:
            engine = Mock(return_value=chess.Move.from_uci('e2e4'))
            session = game.StockfishGame(lambda: snapshot(board), engine, Path(tmp))
            trial, _ = session.first(board.fen())
            for error in (ValueError('calibration changed'), RuntimeError('motor fault'), InterruptedError('stop')):
                with self.subTest(error=error), self.assertRaises(type(error)):
                    session.screen_candidates(trial, Mock(side_effect=error), lambda: None)
            engine.assert_called_once()
            self.assertFalse(session.rejected)

    def test_all_rejected_roots_are_tried_once(self):
        board = chess.Board('7k/8/8/8/8/8/8/K7 w - - 0 1')
        # Include enough material for a live game while keeping the king in check.
        board.set_piece_at(chess.A3, chess.Piece(chess.ROOK, chess.BLACK))
        with tempfile.TemporaryDirectory() as tmp:
            session = game.StockfishGame(lambda: snapshot(board), lambda _, moves: moves[0], Path(tmp))
            trial, _ = session.first(board.fen())
            screen = Mock(side_effect=game.PreflightRejected('blocked'))
            with self.assertRaisesRegex(ValueError, 'Every eligible move'):
                session.screen_candidates(trial, screen, lambda: time.sleep(.001))
            self.assertEqual(screen.call_count, len(list(board.legal_moves)))
            self.assertEqual(session.board.fen(), board.fen())
            self.assertEqual(session.turn_count, 1)


    def test_uncertain_board_resolves_before_selecting_a_pawn(self):
        board = chess.Board('7k/8/8/8/K7/8/P7/8 w - - 0 1')
        engine = Mock(return_value=chess.Move.from_uci('a2a3'))
        observed = snapshot(board)
        observed['local']['a2'] = 'unsure'
        observe = Mock(side_effect=[observed, snapshot(board)])
        trial, _ = game.Game(observe, engine, None).first(None)
        self.assertTrue(trial['profiled_square_transfer'])
        self.assertEqual(observe.call_count, 2)
        engine.assert_called_once()

    def test_each_piece_reaches_the_correct_physical_profile(self):
        board = chess.Board('4k3/P7/8/8/2B5/2N5/3P4/R2QK2R w KQ - 0 1')
        for kind in chess.PIECE_TYPES:
            engine = Mock(return_value=next(m for m in board.legal_moves if not m.promotion and
                                             not board.is_castling(m) and board.piece_type_at(m.from_square) == kind))
            trial, _ = game.Game(lambda: snapshot(board), engine, None).first(board.fen())
            self.assertEqual(trial['piece'], chess.piece_name(kind))
            self.assertEqual(trial['square_transfer'], kind == chess.KNIGHT)
            self.assertEqual(bool(trial.get('profiled_square_transfer')), kind != chess.KNIGHT)
            self.assertTrue(all(not board.is_castling(m) and not m.promotion for m in engine.call_args.args[1]))

    def test_white_en_passant_confirms_removal_from_the_captured_pawns_square(self):
        board = chess.Board('7k/8/8/3pP3/8/8/8/K7 w - d6 0 2')
        cleared = board.copy()
        cleared.remove_piece_at(chess.D5)
        session = game.Game(Mock(side_effect=[snapshot(board), snapshot(cleared)]),
                            Mock(return_value=chess.Move.from_uci('e5d6')), None)
        trial, position = session.first(board.fen())
        self.assertEqual((trial['piece'], trial['source'], trial['destination']), ('pawn', 'e5', 'd6'))
        self.assertNotIn('d5', position)

    def test_opponent_reply_preserves_castling_en_passant_and_promotion(self):
        for fen, uci in [('r3k2r/8/8/8/8/8/8/4K3 b kq - 0 1', 'e8g8'),
                         ('7k/8/8/8/3pP3/8/8/K7 b - e3 0 1', 'd4e3'),
                         ('7k/8/8/8/8/8/1p6/7K b - - 0 1', 'b2b1q')]:
            board = chess.Board(fen)
            with self.subTest(uci=uci):
                expected = board.copy()
                expected.push_uci(uci)
                lifted = snapshot(board)
                lifted['local'][uci[:2]] = 'empty'
                unsure = snapshot(board)
                unsure['local'][uci[:2]] = 'unsure'
                session = game.Game(Mock(side_effect=[snapshot(board), unsure, lifted, snapshot(expected)]), None, None)
                session.board = game.initial_board(game.piece_map(snapshot(board)), fen)
                session.wait_for_black()
                self.assertEqual(session.board.fen(), expected.fen())
                self.assertEqual([m.uci() for m in session.board.move_stack], [uci])

    def test_two_white_turns_with_delayed_and_fast_black_reply(self):
        opening = chess.Board()
        white = opening.copy()
        white.push_uci('g1f3')
        black = white.copy()
        black.push_uci('e7e5')
        for responses in ([white, white, black], [black]):
            with self.subTest(count=len(responses)), tempfile.TemporaryDirectory() as tmp:
                observer = Mock(side_effect=[snapshot(b) for b in [opening, *responses]])
                engine = Mock(side_effect=[chess.Move.from_uci(m) for m in ['g1f3', 'b1c3']])
                session = game.Game(observer, engine, Path(tmp))
                session.first(None)
                trial = session.following(threading.Event())
                self.assertEqual((trial['notation'], session.turn_dir().name), ('b1c3', 'turn-002-b1c3'))
                self.assertEqual(session.board.fen(), black.fen())

    def test_unconfirmed_robot_move_never_commits_or_reissues(self):
        observed = snapshot(chess.Board())
        chooser = Mock(return_value=chess.Move.from_uci('g1f3'))
        session = game.Game(Mock(return_value=observed), chooser, None)
        session.first(None)
        cancel = threading.Event()
        def stop_after_mismatch(event):
            if session.observe.call_count == 2:
                event.set()
            return observed
        session.observe.reset_mock()
        session.observe.side_effect = stop_after_mismatch
        with self.assertRaises(InterruptedError):
            session.following(cancel)
        self.assertEqual(session.observe.call_count, 2)
        self.assertEqual(session.board.fen(), chess.STARTING_FEN)
        chooser.assert_called_once()

    def test_http_frames_have_native_resolution_and_exposure_age(self):
        import cv2
        import numpy as np
        from manipulation.controller import pickup_trial
        with patch.object(sys, 'path', [str(Path('recognition/vision_eval').resolve()), *sys.path]):
            import data_collection_preview_v15 as service
            from async_capture_worker_v3 import CameraWorker
        worker = CameraWorker('/dev/fake', 'fixed')
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        worker._native_bgr, worker._raw_seq = frame, 17
        worker._raw_captured_mono = time.monotonic()
        handler_type = service._make_handler([None, worker], None)
        handler = object.__new__(handler_type)
        handler.path, handler.command = '/arm-frame/1.jpg', 'GET'
        handler._send = Mock()
        handler._route()
        status, body, _ = handler._send.call_args.args
        self.assertEqual(status, 200)
        reply = Mock()
        reply.headers = handler._send.call_args.kwargs['extra_headers']
        reply.read.return_value = body
        response = Mock()
        response.__enter__ = Mock(return_value=reply)
        response.__exit__ = Mock(return_value=False)
        recorder = pickup_trial.VideoRecorder('http://fixture/arm-frame/1.jpg', 15)
        recorder.origin = worker._raw_captured_mono
        with patch.object(pickup_trial, 'urlopen', return_value=response):
            image, seq, stamp = recorder._recognition_frame(None, cv2)
            self.assertEqual((image.shape, seq), (frame.shape, 17))
            self.assertLessEqual(stamp, time.monotonic() - recorder.origin)
            reply.headers['X-Frame-Age'] = .31
            self.assertIsNone(recorder._recognition_frame(None, cv2)[0])
            reply.headers['X-Frame-Age'] = 0.
            with patch.object(recorder.stop, 'wait', side_effect=lambda _: recorder.stop.set()):
                self.assertIsNone(recorder._recognition_frame(seq, cv2)[0])
