import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from robot_calibration.analysis.rank4_correction_review import build
from robot_calibration.collection.rank4_corrections import SPLITS, marker_panel, schedule, worksheet


class CorrectionTests(unittest.TestCase):
    def test_frozen_schedules(self):
        ids = set()
        for split, filename in zip(SPLITS, ('TRAIN.md', 'HELD_OUT.md')):
            rows = schedule(split)
            path = Path(__file__).resolve().parents[2] / 'docs/experiment4' / filename
            self.assertEqual(path.read_text(), worksheet(split) + '\n')
            self.assertEqual(len(rows), 24)
            ids.update(r['trial_id'] for r in rows)
            for piece in ('knight', 'rook'):
                for phase in ('pickup', 'placement'):
                    group = [r for r in rows if (r['piece'], r['phase']) == (piece, phase)]
                    self.assertCountEqual((r['condition'] for r in group),
                                          ['file+', 'file-', 'rank+', 'rank-', 'hold A', 'hold B'])
                    self.assertCountEqual((r['cell'] for r in group), ['e4', 'f4'] * 3)
                    if piece == 'knight' and split == 'train':
                        self.assertTrue(all(r['yaw_deg'] == 0 and r['yaw_abs_limit_exclusive_deg'] == 45
                                            for r in group))
                    elif piece == 'knight':
                        signed = [r for r in group if not r['condition'].startswith('hold')]
                        self.assertEqual(len({(r['cell'], r['yaw_deg']) for r in signed}), 4)
                        self.assertCountEqual((r['yaw_deg'] for r in group), [0, 90] * 3)
        self.assertEqual(len(ids), 48)

    def test_training_yaw_input_and_archived_attempt(self):
        row = schedule('train')[4]
        legacy = schedule('train', legacy_train_yaw=True)[4]
        self.assertEqual(legacy['yaw_deg'], 90)
        ctrl = Mock(lock=threading.RLock(), exit=False, fault=False)
        with (patch('tkinter.StringVar') as var, patch('tkinter.ttk.Frame'), patch('tkinter.ttk.Entry'),
              patch('tkinter.ttk.Label'), patch('tkinter.ttk.Button') as btn):
            marker_panel(Mock(), Mock(), ctrl, [row])
            mark, fail = (c.kwargs['command'] for c in btn.call_args_list)
            for invalid in ('', '-45', '45', '90', 'nan'):
                var.return_value.get.return_value = invalid
                mark()
            ctrl.emit.assert_not_called()
            var.return_value.get.return_value = '−12.5'
            mark()
            start = dict(event='rank4_correction', **ctrl.emit.call_args.kwargs)
            self.assertEqual(start['operator_start_yaw_deg'], -12.5)
            fail()
            ctrl.stop.assert_called_once()
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for name, setup, marker in [('old', legacy, dict(legacy, event='rank4_correction', stage='before_xy')),
                                        ('new', row, start)]:
                directory = Path(tmp) / name
                directory.mkdir()
                (directory / 'registration.json').write_text('{}')
                (directory / 'metadata.json').write_text(json.dumps(dict(rank4_correction_schedule=[setup])))
                (directory / 'samples.jsonl').write_text(json.dumps(marker))
                paths.append(directory)
            old, new = build('train', paths)[4]['attempts']
            self.assertEqual(old['recorded_setup'], legacy)
            self.assertEqual(new['markers']['before_xy']['operator_start_yaw_deg'], -12.5)

    def test_markers_and_review(self):
        rows = schedule('held-out')[-2:]
        ctrl = Mock(lock=threading.RLock(), exit=False, fault=False)
        with patch('tkinter.StringVar'), patch('tkinter.ttk.Label'), patch('tkinter.ttk.Button') as btn:
            marker_panel(Mock(), Mock(), ctrl, rows)
            mark, fail = (c.kwargs['command'] for c in btn.call_args_list)
            ctrl.emit.return_value = False
            mark()
            ctrl.emit.return_value = True
            for _ in range(4):
                mark()
            fail()
        ctrl.stop.assert_called_once()
        events = [dict(event=c.args[0], **c.kwargs) for c in ctrl.emit.call_args_list[1:]]
        self.assertEqual([e['stage'] for e in events],
                         ['before_xy', 'after_xy', 'physical_outcome', 'before_xy', 'failed_or_uncertain'])
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / 'registration.json').write_text('{}')
            (directory / 'metadata.json').write_text(json.dumps(dict(rank4_correction_schedule=rows)))
            (directory / 'samples.jsonl').write_text('\n'.join(json.dumps(e) for e in events))
            ledger = build('held-out', [directory])
            self.assertEqual(sum(len(r['attempts']) for r in ledger), 2)
            self.assertEqual(list(ledger[-1]['attempts'][0]['markers']), ['before_xy', 'failed_or_uncertain'])
            with self.assertRaisesRegex(ValueError, 'split mismatch'):
                build('train', [directory])
