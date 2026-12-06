"""Desk tests for mixed-piece bench dispatch, capture removal and stopping at the first fault."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from final_demo import queen_sacrifice as demo
from manipulation.controller.visual_controller import load_transfer_trial


class RehearsalTests(unittest.TestCase):
    def setUp(self):
        self.base = tempfile.TemporaryDirectory()
        self.addCleanup(self.base.cleanup)
        self.root = Path(self.base.name) / 'game'
        self.line = demo.read_line(demo.PGN)
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def test_isolated_queen_dispatch_and_five_window_handoff(self):
        single = demo.select_turn(self.line, 3)
        opening, landed = [demo.snapshot(b) for _, b in demo.positions(single)]
        snapshots = iter([opening, opening, landed])
        with (patch.object(demo, 'live_observer', return_value=lambda *a: next(snapshots)),
              patch.object(demo.subprocess, 'run') as controller):
            controller.return_value.returncode = 0
            self.assertEqual(demo.run_line(self.line, self.root, vision_url='http://test', supervise=True, only_turn=3), 0)
        cmd, = controller.call_args.args
        self.assertIn('--capture-automatic-preflight', cmd)
        self.assertNotIn('--aligned-d4-pickup', cmd)
        sheet = load_transfer_trial(self.root / 'turn-003-e7e8.csv', 3)
        self.assertEqual((sheet['piece'], sheet['source'], sheet['destination']), ('queen','e7','e8'))
        report = json.loads((self.root / 'line.json').read_text())
        self.assertEqual(report['final_fen'], list(demo.positions(single))[-1][1].fen())

    def test_failed_live_controller_never_advances(self):
        opening = demo.snapshot(self.line.board())
        with (patch.object(demo, 'live_observer', return_value=lambda *a: opening),
              patch.object(demo, 'supervised_turn', return_value=4) as dispatch):
            self.assertEqual(demo.run_line(self.line, self.root, vision_url='http://test', supervise=True), 4)
        self.assertEqual(dispatch.call_count, 1)
        self.assertNotIn('final_fen', json.loads((self.root / 'line.json').read_text()))

    def test_capture_handoffs_and_actual_mate(self):
        snapshots = iter(demo.snapshot(b) for _, b in demo.positions(self.line))
        with patch.object(demo, 'live_observer', return_value=lambda *a: next(snapshots)):
            self.assertEqual(demo.run_line(self.line, self.root, vision_url='http://test'), 0)
        report = json.loads((self.root / 'line.json').read_text())
        self.assertEqual([r['piece'] for r in report['transfers']], ['bishop', 'bishop', 'queen', 'rook'])
        self.assertNotIn('d5', report['transfers'][1]['occupants'])
        self.assertNotIn('e8', report['transfers'][3]['occupants'])
        self.assertTrue(report['checkmate'])

    def test_setup_reports_wrong_square_and_registration_failure_independently(self):
        opening = demo.snapshot(self.line.board())
        opening['local']['e1'] = 'unsure'
        with (patch.object(demo, 'live_observer', return_value=lambda: opening),
              patch('manipulation.controller.pickup_trial.VideoRecorder') as camera,
              patch('robot_calibration.collection.start_registration.capture_registration', side_effect=ValueError('missing d1'))):
            self.assertEqual(demo.check_setup(self.line, 1, 'http://test', self.root), 1)
        result = json.loads((self.root / 'setup.json').read_text())
        self.assertEqual(result['mismatches'], {'e1': ['wR', 'unsure']})
        self.assertEqual(result['registration_error'], 'missing d1')
        camera.return_value.close.assert_called_once()

    def test_divergent_legal_reply_stops_before_next_dispatch(self):
        board = self.line.board()
        first = next(iter(self.line.mainline_moves()))
        board.push(first)
        reply = next(m for m in board.legal_moves if m.uci() != 'b7d5')
        board.push(reply)
        with (patch.object(demo, 'live_observer',
                           return_value=iter_observer([demo.snapshot(self.line.board()), demo.snapshot(board)])),
              self.assertRaisesRegex(ValueError, 'differs from the selected PGN')):
            demo.run_line(self.line, self.root, vision_url='http://test')


def iter_observer(votes):
    it = iter(votes)
    return lambda *_: next(it)
