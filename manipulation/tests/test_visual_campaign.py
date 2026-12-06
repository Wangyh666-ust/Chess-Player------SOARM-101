import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from manipulation.visual_campaign import freeze, collect
from manipulation.train_visual_act import digest
from manipulation.train_visual_dataset import chunk_indices, load_split


class VisualCampaignTests(unittest.TestCase):
    def test_resume_preserves_partial_attempt_and_skips_finished_case(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            camera = root / 'camera.json'
            camera.write_text('{}')
            session = root / 'session.json'
            session.write_text('{}')
            cases = [dict(id=name, split='train', session=str(session), sha256=digest(session))
                     for name in ('finished', 'partial')]
            (root / 'campaign.json').write_text(json.dumps(dict(cases=cases, workspace=folder,
                cameras=str(camera), camera_sha256=digest(camera))))
            (root / 'collection-status.json').write_text(json.dumps(dict(status='collecting',
                attempts=[dict(id='finished', split='train', admitted=True)])))
            partial = root / 'demos/partial'
            partial.mkdir(parents=True)
            (partial / 'evidence.txt').write_text('preserve me')
            with patch('manipulation.visual_campaign.subprocess.run', return_value=SimpleNamespace(returncode=1)) as run:
                collect(root, workers=1, resume=True)
            self.assertEqual(run.call_count, 1)
            status = json.loads((root / 'collection-status.json').read_text())
            self.assertEqual(len(status['attempts']), 2)
            archive = Path(status['interruptions'][0]['archive'])
            self.assertEqual((archive / 'demo/evidence.txt').read_text(), 'preserve me')

    def test_chunks_never_cross_episode_boundaries(self):
        idx, pad = chunk_indices([3, 7], [5, 10], 4)
        np.testing.assert_array_equal(idx, [[3, 4, 4, 4], [7, 8, 9, 9]])
        np.testing.assert_array_equal(pad, [[False, False, True, True], [False, False, False, True]])

    def test_frozen_arrangements_are_unique_and_test_is_not_collected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            template = root / 'template.json'
            pieces = [dict(key=str(i), square='a1', type='queen') for i in range(12)]
            pieces[0]['square'] = 'g2'
            template.write_text(json.dumps(dict(pieces=pieces, steps=[dict(
                key='0', type='queen', source='g2', dest='f2')], id='template')))
            cameras = root / 'cameras.json'
            cameras.write_text('{}')
            manifest = freeze(template, root / 'campaign', root, cameras)
            cases = manifest['cases']
            self.assertEqual(len(cases), 170)
            self.assertEqual(len({c['arrangement'] for c in cases}), 170)
            self.assertEqual(sum(c['split'] == 'test' for c in cases), 50)
            self.assertFalse((root / 'campaign/demos').exists())
            for case in cases:
                session = json.loads(Path(case['session']).read_text())
                squares = [p['square'] for p in session['pieces']]
                self.assertEqual(len(squares), len(set(squares)))
                self.assertNotIn('f2', squares)
                self.assertEqual(session['pieces'][0]['square'], 'g2')
            (root / 'campaign/collection-status.json').write_text(json.dumps(
                dict(status='collecting', ready_for_training=False)))
            with self.assertRaisesRegex(ValueError, 'completed collection'):
                load_split(root / 'campaign', 'grasp', 'train')


if __name__ == '__main__':
    unittest.main()
