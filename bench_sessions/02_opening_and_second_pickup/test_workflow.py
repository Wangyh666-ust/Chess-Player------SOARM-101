"""Device-free regression for the scripted game and the two independent jaw widths."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

import chess

from robot_calibration.records import JOINTS
from . import fixture, run
from .fixture import position_before, surveyed_trial, write_json
from .run import BenchGame


def snapshot(board):
    labels = {}
    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        labels[chess.square_name(sq)] = ('empty' if piece is None else
                                        ('w' if piece.color else 'b') + piece.symbol().upper())
    return {'local': labels}


def staged():
    return dict(move='g1f3', posture='raised', poses_mm_deg={'g1': [-1, 0, 90], 'f1': [-5, 0, 0], 'h1': [4, 0, 0]},
                remaining_poses_verified=True, jaw=dict(ticks=[2159, 2160], gaps_mm=[14.0, 14.1],
                depth_mm=5, uncertainty_mm=.2, target_mm=14.1))


class Workflow(unittest.TestCase):
    def setUp(self):
        candidates = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(fixture, 'STAGED', candidates))
        write_json(candidates / 'raised-jaw2160-bishop5-rook4-left1.json',
                   dict(candidate=dict(offset_mm=[0, 0], pitch_deg=0, roll_deg=0, height_mm=0)))

    def test_operator_entry_passes_survey_into_normal_startup(self):
        # Replace the device owner and the observer before invoking the runner.
        with TemporaryDirectory() as out:
            root = Path(out)
            observation = snapshot(chess.Board())
            write_json(root / 'snapshot.json', observation)
            write_json(root / 'survey.json', staged() | dict(ruler_edge_mm=153.8, evidence=['snapshot.json']))
            with (patch.object(run.sys.stdin, 'isatty', return_value=True),
                  patch.object(run.game, 'live_observer', return_value=lambda _: observation),
                  patch('manipulation.controller.visual_controller.main', return_value=4) as owner):
                result = run.main(['bench', '--execute', '--survey', str(root / 'survey.json'),
                                   '--output', str(root / 'bench')])
            self.assertEqual(result, 4)
            flags = owner.call_args.args[0]
            self.assertIn('--console-transfer', flags)
            self.assertIn('--automatic-transfer', flags)
            self.assertIn('http://127.0.0.1:8765/arm-frame/1.jpg', flags)
            trial = owner.call_args.kwargs['square_trial']
            self.assertEqual(trial['offset_mm'], [-1, 0])
            self.assertEqual(trial['pickup_geometry']['opening_window_ticks'], [2159, 2160])
            self.assertIsInstance(owner.call_args.kwargs['game'], BenchGame)

    def test_public_screen_uses_measured_hold_and_validates_snapshot(self):
        # Deliberately different from any withdrawal goal. Test only the entry
        # boundary here; the archive command exercises the actual phase workers.
        with TemporaryDirectory() as out:
            root = Path(out)
            capture = root / 'turn-002-f3d4/preflight'
            (capture / 'approach').mkdir(parents=True)
            reg = dict(observations=[dict(q=[0, 0, 0], residuals_m=[]) for _ in range(14)])
            write_json(capture / 'registration.json', reg)
            ticks = dict.fromkeys(JOINTS, 0) | {'wrist_flex': 2840}
            write_json(capture / 'approach/request.json', dict(start=ticks, registration=reg['observations'],
                       trial={'notation': 'f3d4'}, phase='approach'))
            snap = root / 'snapshot.json'
            write_json(snap, snapshot(position_before('f3d4')))
            survey = dict(move='f3d4', ruler_edge_mm=154.2, posture='normal', evidence=[str(snap)])
            write_json(root / 'survey.json', survey)
            target = root / 'out'
            target.mkdir()
            args = ['screen', '--snapshot', str(snap), '--survey', str(root / 'survey.json'),
                    '--capture', str(capture), '--output', str(target)]
            with patch.object(run, 'screen', return_value={'status': 'stopped'}) as planner:
                self.assertEqual(run.main(args), 2)
            self.assertEqual(planner.call_args.args[3]['final'], ticks)
            self.assertTrue(planner.call_args.kwargs['hold'])
            (capture / 'observe-start').mkdir()
            observed = ticks | {'elbow_flex': ticks['elbow_flex'] + 4}
            write_json(capture / 'observe-start/request.json', dict(start=observed, registration=reg['observations'],
                       trial={'notation': 'f3d4'}, phase='observe-start'))
            with patch.object(run, 'screen', return_value={'status': 'stopped'}) as planner:
                self.assertEqual(run.main(args), 2)
            self.assertEqual(planner.call_args.args[3]['final'], observed)
            write_json(snap, snapshot(chess.Board()))
            with self.assertRaises(SystemExit), patch.object(run, 'screen') as planner:
                run.main(args)
            planner.assert_not_called()

    def test_exact_line_and_fresh_as_landed_pose(self):
        board = chess.Board()
        with TemporaryDirectory() as out:
            folder = Path(out)
            opening = staged()
            session = BenchGame(lambda _: snapshot(board), opening, folder)
            trial, _ = session.first(board.fen())
            session.record_choice(trial)
            self.assertEqual(trial['pickup_geometry']['opening_window_ticks'], [2159, 2160])
            self.assertEqual(trial['neighbor_poses_mm_deg']['f1'], [-5, 0, 0])
            board.push_uci('g1f3')
            board.push_uci('e7e5')
            # Supply a survey in response to the invitation while "poll" owns
            # the hold. The observed board already includes a quick Black reply.
            landing = dict(move='f3d4', posture='normal', ruler_edge_mm=154.2, remaining_poses_verified=True,
                           poses_mm_deg={'f3': [1.7, -.5, 90], 'f1': [-5, 0, 0],
                                         'h1': [4, 0, 0], 'e5': [-1, 1, 20]}, evidence=['before-2.json'])
            class Publish(threading.Event):
                def wait(self, timeout=None):
                    (folder / 'landing.json').write_text(json.dumps(landing))
                    return False
            second = session.following(Publish())
            self.assertEqual(second['offset_mm'], [1.7, -.5])
            self.assertEqual(second['neighbor_poses_mm_deg']['e5'], [-1, 1, 20])
            self.assertNotIn('pickup_geometry', second)
            board.push_uci('f3d4')
            self.assertIsNone(session.following(threading.Event()))
            self.assertEqual(board.fen(), session.board.fen())
            events = [json.loads(l)['move'] for l in (folder / 'moves.jsonl').read_text().splitlines()]
            self.assertEqual(events, ['g1f3', 'g1f3', 'f3d4', 'f3d4'])

    def test_fresh_survey_and_expected_reply_required(self):
        for reply, message in [('e7e5', 'already present'), ('e7e6', 'Expected the observed human reply')]:
            with self.subTest(reply=reply), TemporaryDirectory() as out:
                folder = Path(out)
                board = chess.Board()
                session = BenchGame(lambda _: snapshot(board), staged(), folder)
                session.first(board.fen())
                board.push_uci('g1f3')
                board.push_uci(reply)
                (folder / 'landing.json').touch()
                with self.assertRaisesRegex(ValueError, message):
                    session.following(threading.Event())

    def test_separate_b1_ends_at_its_verified_landing(self):
        with TemporaryDirectory() as out:
            board = chess.Board()
            survey = dict(move='b1c3', posture='normal', remaining_poses_verified=True,
                          poses_mm_deg={s: [0, 0, 90 if s == 'b1' else 0] for s in ('b1', 'a1', 'b2', 'c1')})
            game = BenchGame(lambda _: snapshot(board), survey, Path(out))
            trial, _ = game.first(board.fen())
            self.assertEqual(len(trial['neighbors']), 31)
            board.push_uci('b1c3')
            self.assertIsNone(game.following(threading.Event()))

    def test_reject_unsupported_heading_and_archive_only_width(self):
        survey = staged()
        survey['jaw']['ticks'] = [2160, 2160]
        with self.assertRaisesRegex(ValueError, 'single ticks are archive-only'):
            surveyed_trial(chess.Board(), survey)
        self.assertIn('pickup_geometry', surveyed_trial(chess.Board(), survey, archive=True))
        survey = dict(move='f3d4', posture='normal', remaining_poses_verified=True,
                      poses_mm_deg={'f3': [1.5, 0, 85], 'f1': [-5, 0, 0], 'h1': [4, 0, 0], 'e5': [0, 0, 0]})
        with self.assertRaisesRegex(ValueError, 'knight facing rank 8'):
            surveyed_trial(position_before('f3d4'), survey)
