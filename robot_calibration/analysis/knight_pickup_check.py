"""Offline e4 return-pose pickup check for the recorded native 1280x720 wrist crop."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


# Interior features of the light knight at the registered manual pickup pose.
# The lower interior is narrow enough to stay between the two taped fingers.
PATCHES = {"upper": (516, 451, 48, 38), "lower": (538, 596, 24, 40),
           "board": (585, 250, 120, 84)}
RADIUS = 32


def pad_mask(frame):
    blue, green, red = cv2.split(frame.astype(np.float32))
    tape = ((red > 1.25 * green) & (red > 1.25 * blue)).astype(np.uint8)
    return cv2.dilate(tape, np.ones((9, 9), np.uint8))


def check(before, after, *, upper_only=False):
    """Compare signed motion along the board vector after a measured shoulder lift."""
    if before.shape != (720, 1280, 3) or after.shape != before.shape:
        raise ValueError("Expected native 1280x720 BGR wrist frames")
    gray0, gray1 = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in (before, after)]
    mask0, mask1 = [pad_mask(f) for f in (before, after)]
    tracks = {}
    for name, (x, y, w, h) in PATCHES.items():
        if upper_only and name == "lower":
            continue
        # Keep the sampled texture inside the taught knight region. If tape
        # clips its edge, use a smaller clean interior window in that region.
        if name == 'upper' and mask0[y:y+h, x:x+w].any():
            options = []
            for yy in range(y, y+h-15, 2):
                for xx in range(x, x+w-19, 2):
                    if not mask0[yy:yy+16,xx:xx+20].any():
                        options.append((gray0[yy:yy+16,xx:xx+20].std(),xx,yy))
            if options:
                _,x,y = max(options)
                w,h = 20,16
        template = gray0[y:y+h, x:x+w]
        search = gray1[y-RADIUS:y+h+RADIUS, x-RADIUS:x+w+RADIUS]
        scores = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
        _, quality, _, (col, row) = cv2.minMaxLoc(scores)
        dx, dy = col - RADIUS, row - RADIUS
        pad_overlap = (name != 'board' and
                       (mask0[y:y+h, x:x+w].any() or mask1[y+dy:y+dy+h, x+dx:x+dx+w].any()))
        tracks[name] = dict(motion=[dx, dy], correlation=quality, pad_overlap=bool(pad_overlap))
        if pad_overlap or quality < 0.8 or max(abs(dx), abs(dy)) == RADIUS:
            return dict(decision='uncertain', reason=f'{name} patch unavailable', tracks=tracks)
    board = np.array(tracks['board']['motion'])
    if np.linalg.norm(board) < 3:
        return dict(decision='uncertain', reason='insufficient board motion', tracks=tracks)
    # Zero is stationary in the wrist view. One follows the board along its travel.
    fractions = {k:float(np.dot(tracks[k]['motion'], board) / np.dot(board, board))
                 for k in tracks if k != 'board'}
    return dict(decision='empty_or_slipping' if max(fractions.values()) >= 0.5 else 'lifted',
                tracks=tracks, board_follow_fraction=fractions)


def replay(job, batch, output):
    output.mkdir(parents=True, exist_ok=True)
    results, panels = [], []
    for row in json.loads((job/'outcomes.json').read_text()):
        if row['run'] not in ('trial-2','trial-3','trial-4'):
            continue
        ids = [row[k][1] for k in ('before_ids','after_ids')]
        cap = cv2.VideoCapture(str(batch/row['run']/'wrist/video.avi'))
        frames = []
        for i in ids:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Missing wrist frame {i}")
            frames.append(frame)
        cap.release()
        delta = row['after_ticks']['shoulder_lift'] - row['before_ticks']['shoulder_lift']
        assert delta < 0
        result = check(*frames)
        results.append(dict(run=row['run'], wrist_frames=ids, shoulder_ticks=delta,
                            operator_lifted=bool(row['label']), **result))
        for name, track in result['tracks'].items():
            x,y,w,h = PATCHES[name]
            dx,dy = track['motion']
            for f,xx,yy in ((frames[0],x,y),(frames[1],x+dx,y+dy)):
                cv2.rectangle(f,(xx,yy),(xx+w-1,yy+h-1),(255,200,0) if name=='board' else (0,255,255),1)
        panel = np.hstack([f[210:675,390:740] for f in frames])
        cv2.putText(panel,f"{row['run']}   {result['decision']}   {ids[0]} -> {ids[1]}",
                    (6,22),0,.56,(255,255,255),1,cv2.LINE_AA)
        panels.append(panel)
    (output/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    cv2.imwrite(str(output/'tracks.jpg'),np.vstack(panels))
    for r in results:
        print(r['run'], r['decision'],r.get('board_follow_fraction'),r.get('reason'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    parser.add_argument('batch', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    replay(args.job, args.batch, args.output)
