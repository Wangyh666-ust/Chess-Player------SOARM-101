import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from final_demo import play_knight_rook as demo


class OperatorBoardTest(unittest.TestCase):
    def test_confirmed_line_keeps_preflight_and_capture_removal(self):
        turns = []

        def controller(trial, *, game, **kwargs):
            def poll(*, prompt=False):
                time.sleep(.001)
                return None, 'next' if prompt else None

            while trial is not None:
                trial, _ = game.screen_candidates(trial, lambda t: turns.append(t['notation']), poll)
                game.verify_before_start(poll)
                trial = game.while_holding(game.following, poll)
            return 0

        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            with (patch('builtins.input', return_value=''), patch.object(demo, 'live_observer') as vision,
                  patch.object(demo, 'run_trial', side_effect=controller)):
                self.assertEqual(demo.play('http://bench', output, skip_board_recognition=True), 0)
            vision.assert_not_called()
            checks = [json.loads(row) for row in (output / 'operator-boards.jsonl').read_text().splitlines()]
            self.assertEqual(turns, ['g4g8', 'd4b5', 'b5c3', 'g8a8'])
            self.assertEqual([r['stage'] for r in checks], [
                'opening', 'before-motion', 'after-withdrawal', 'black-reply',
                'before-motion', 'after-withdrawal', 'black-reply', 'before-motion',
                'after-withdrawal', 'black-reply', 'capture-removal', 'before-motion', 'after-withdrawal'])
            self.assertEqual(checks[-4]['pieces']['a8'], 'r')
            self.assertNotIn('a8', checks[-3]['pieces'])
            self.assertEqual(checks[-1]['pieces']['a8'], 'R')
            self.assertTrue(all(r['source'] == 'local_operator' for r in checks))

    def test_declined_opening_never_dispatches(self):
        with (TemporaryDirectory() as tmp,
              patch('builtins.input', return_value='S'), patch.object(demo, 'run_trial') as run):
            with self.assertRaises(InterruptedError):
                demo.play('http://bench', Path(tmp), skip_board_recognition=True)
            run.assert_not_called()
