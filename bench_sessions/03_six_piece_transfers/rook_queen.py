"""Device-free ACT replay or a locally supervised manual demonstration."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from manipulation.controller.pick_and_place import BENCH, SESSION

SHEET = Path(__file__).with_name('rook_queen.csv')
PICKUP = Path('runs/remote/session1-five-piece-20261205-a')
R16 = Path('runs/manipulation/physical-act-centering-r16')
PICKUP_HASH = {
    'rook': '2fea23f3caa124362e024fb42d39be8ab28314e6e4dc4d051df6d4e0f8e03a2a',
    'queen': '0c3669b2c2203033214f3a63a4f7c849778a54fc916d0be8492c8cb0a02e9b31',
}
INTENTS = ('open', 'close', 'hold', 'close')


def load_model(path, expected):
    import torch

    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
            raise ValueError(f'Checkpoint checksum mismatch at {path}')
    return torch.jit.load(str(path), map_location='cpu').eval()


def replay(piece):
    import numpy as np
    from PIL import Image
    import torch

    torch.set_num_threads(2)
    rows = json.loads((PICKUP / 'rows.json').read_text())
    predictions = json.loads((PICKUP / 'output/predictions.json').read_text())
    policy = load_model(PICKUP / 'output' / f'{piece}.pt', PICKUP_HASH[piece])
    counts = {}
    with torch.inference_mode():
        for prediction in predictions:
            row = rows[prediction['index']]
            if row['piece'] != piece or row['split'] != 'test':
                continue
            with Image.open(PICKUP / 'inputs' / row['image']) as im:
                rgb = np.array(im.convert('RGB')).reshape(2, 180, 320, 3)
            images = torch.from_numpy(rgb).permute(0, 3, 1, 2).unsqueeze(0)
            _, scores = policy(torch.tensor([row['state']], dtype=torch.float32), images)
            label = INTENTS[int(scores.argmax(1).item())]
            if label != prediction[piece]['intent']:
                raise ValueError(f'Pickup replay diverged on {row["image"]}')
            count = counts.setdefault(row['cell'], Counter())
            if row['until_first_close'] > 0:
                count['before_first_close'] += 1
                count['early_close'] += label == 'close'
            if row['phase'] == 'close':
                count['demonstrated_closes'] += 1
                count['missed_close'] += label != 'close'
            if row['phase'] == 'lift_marker':
                count['lift_markers'] += 1
                count['held_at_lift_marker'] += label == 'hold'
        selected = json.loads((R16 / 'selected-policy.json').read_text())['place']
        records = json.loads((R16 / 'data/decisions.json').read_text())
        # R16 trained on the whole five-piece round-trip recording. Its rook
        # test arrays come from separate sessions. Queen has only train rows.
        split = 'test' if piece == 'rook' else 'train'
        release = {}
        with np.load(R16 / 'data' / f'place-{split}.npz') as data:
            places = [r for r in records if (r['scope'], r['piece'], r['split']) == ('place', piece, split)]
            ids = [r['index'] for r in places]
            state, images = (torch.from_numpy(data[k][ids]) for k in ('state', 'images'))
            for name in ('default', 'rook'):
                model = selected[name]
                actor = load_model(Path(model['path']), model['sha256'])
                _, logits = actor(state, images)
                confusion = Counter()
                for row, predicted in zip(places, logits.argmax(1).tolist(), strict=True):
                    confusion[f'{row["intent"]} predicted {INTENTS[predicted]}'] += 1
                release[model['path']] = dict(confusion)
    print(json.dumps(dict(piece=piece, pickup_by_source=counts, release_archive_split=split,
                          release_action_counts=release), indent=2))


def manual_command(number, output):
    return ['scripts/jog-arm', '--backend', 'lerobot', '--record-transfer-trial', str(SHEET),
            str(number), '--session', str(SESSION), '--port', BENCH['port'], '--robot-id', BENCH['robot_id'],
            '--fixed-camera', 'http://127.0.0.1:8765/arm-frame/1.jpg',
            '--wrist-camera', 'http://127.0.0.1:8765/arm-frame/0.jpg',
            '--angetube-camera', str(BENCH['angetube_camera']), '--output', str(output)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('piece', choices=PICKUP_HASH)
    parser.add_argument('mode', choices=('replay', 'preview', 'record-demo'))
    parser.add_argument('--source', choices=('e4', 'f4'))
    args = parser.parse_args()
    if args.mode == 'replay':
        if args.source:
            parser.error('Replay covers both sources')
        replay(args.piece)
        return 0
    import csv
    with SHEET.open(newline='') as f:
        trial, = [r for r in csv.DictReader(f) if r['piece'] == args.piece and r['source'] == (args.source or 'f4')]
    number = trial['order']
    if args.mode == 'preview':
        return subprocess.run(['scripts/jog-arm', '--preview-transfer-trial', str(SHEET), number]).returncode
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        parser.error('Manual recording requires a local operator terminal')
    folder = Path(tempfile.mkdtemp(prefix=f'session3-{args.piece}-{trial["source"]}-demo-',
                                   dir='runs/robot-calibration'))
    print(f'Manual demonstration, {trial["source"]} to {trial["destination"]}. Recording in {folder}', flush=True)
    code = subprocess.run(manual_command(number, folder / 'recording')).returncode
    (folder / 'attempt.json').write_text(json.dumps(dict(mode='manual', setup=trial, recorder_exit=code,
                                                        outcome='requires video review'), indent=2)+'\n')
    return code


if __name__ == '__main__':
    raise SystemExit(main())
