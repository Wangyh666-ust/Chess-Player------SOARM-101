"""Verify the manual board checkpoints through the ordinary demo runner."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import chess

from . import run


class OperatorDemoTest(unittest.TestCase):
    def test_operator_confirmations_advance_both_turns_without_camera_votes(self):
        args = SimpleNamespace(part='demo', replay=False, vision_url='http://127.0.0.1:8765',
                               operator_confirmed_demo=True)
        white_turns = []
        prompts = []

        def verify_transfer(*squares, game, **kwargs):
            self.assertTrue(kwargs['bench_knight_act'])
            def poll(*, prompt=False):
                time.sleep(.001)
                if prompt:
                    prompts.append(game.confirmation)
                    return None, 'next'
                return None, None

            white_turns.append(squares)
            game.verify_before_start(poll)
            second = game.while_holding(game.following, poll)
            white_turns.append((second['source'], second['destination']))
            game.verify_before_start(poll)
            self.assertIsNone(game.while_holding(game.following, poll))
            return 0

        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            with (patch('builtins.input', return_value='') as unpowered,
                  patch.object(run.game, 'live_observer') as vision,
                  patch.object(run, 'staged_engine', side_effect=map(chess.Move.from_uci, run.LINE[::2])),
                  patch.object(run.transfer, 'run_move', side_effect=verify_transfer)):
                code, result = run.run(args, output)
            self.assertEqual(code, 0)
            self.assertIn('1/2-1/2 by insufficient material', result)
            self.assertEqual(unpowered.call_count, 2)
            vision.assert_not_called()
            self.assertFalse((output / 'votes.jsonl').exists())
            checks = list(map(json.loads, (output / 'operator-boards.jsonl').read_text().splitlines()))
            self.assertEqual([row['stage'] for row in checks],
                             ['opening', 'capture-removal', 'before-motion', 'after-withdrawal',
                              'black-reply', 'capture-removal', 'before-motion', 'after-withdrawal'])
            self.assertEqual(checks[-1]['pieces'], {'a4': 'K', 'b5': 'N', 'h8': 'k'})
            self.assertEqual(white_turns, [('c6', 'd4'), ('d4', 'b5')])
            self.assertGreaterEqual(len(prompts), 6)
