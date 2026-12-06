"""Cross-check the exported MP4 and timeline against the original bench logs and AVI frames."""
import argparse
import json
from bisect import bisect_right
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def lines(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def decoded(cap, index):
    if not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
        raise ValueError(f'Cannot seek to frame {index}')
    ok, frame = cap.read()
    if not ok or int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != index + 1:
        raise ValueError(f'Cannot decode frame {index}')
    return frame


def verify(folder):
    edit = json.loads((folder / 'edit.json').read_text())
    timeline = lines(folder / 'frames.jsonl')
    checked = []
    with ExitStack() as stack:
        def video(path):
            cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
            stack.callback(cap.release)
            return cap
        output = video(folder / 'replay.mp4')
        assert len(timeline) == int(output.get(cv2.CAP_PROP_FRAME_COUNT))
        assert abs(output.get(cv2.CAP_PROP_FPS) - edit['fps']) < .001
        assert [r['output_frame'] for r in timeline] == list(range(len(timeline)))
        for turn in edit['turns']:
            name = turn['turn']
            owner = Path(turn['recorder'])
            samples = lines(owner / 'samples.jsonl')
            origin, = [r['origin_monotonic'] for r in samples if r['event'] == 'camera_setup']
            lo, hi = turn['source_bounds']
            events = [r for r in samples if lo <= r['time_monotonic'] <= hi]
            acts = {r['time_monotonic']: r for r in events if r['event'] == 'act_decision'}
            heads = {r['time_monotonic']: r for r in events if r['event'] == 'b5_height_aware_decision'}
            index, footage = {}, {}
            for view in ('angetube', 'fixed', 'wrist'):
                path = owner / view
                index[view] = {r['frame']: r['read_end_s'] for r in lines(path / 'frames.jsonl')} if (path/'frames.jsonl').is_file() else {}
                if (path/'video.avi').is_file():
                    footage[view] = video(path/'video.avi')
            side_ids = sorted(index['angetube'], key=index['angetube'].get)
            side_times = [index['angetube'][i] for i in side_ids]
            # Use clip offsets, including when a turn is selected twice in an edit.
            rows = []
            for clip in turn['clips']:
                start = clip['first_frame']
                rows.extend(timeline[start:start+clip['frames']])
            probes = {}
            for row in rows:
                t = row['t']
                assert row['turn'] == name and lo <= t <= hi
                s = row['side']
                if s['displayed']:
                    i = bisect_right(side_times, t-origin)-1
                    assert i >= 0 and s['id'] == side_ids[i] and 0 <= t-origin-side_times[i] <= .300001
                for field in ('act_result', 'height_result', 'feedback', 'command', 'tap'):
                    assert row[field] is None or row[field] <= t, (field, row)
                if row['act_result'] is not None:
                    act = acts[row['act_result']]
                    for view, f in row['inputs'].items():
                        if f['displayed']:
                            frame, stamp = act['frames'][view]
                            assert f['id'] == frame and abs(stamp - index[view][frame]) < 1e-6
                    probes.setdefault(('ACT', act['stage'], act['intent']), row)
                if row['height_result'] is not None:
                    head = heads[row['height_result']]
                    assert head['observation_time'] == acts[row['act_result']]['observation_time']
                    probes.setdefault(('Height', head['phase'], head['intent']), row)
                if row.get('milestone') in ('automatic_clamp_detected', 'automatic_release_confirmed', 'automatic_fault'):
                    probes.setdefault(('Event', row['milestone']), row)
            if not probes:
                probes[('Recorded interval',)] = rows[0]
            for label, probe in probes.items():
                target = decoded(output, probe['output_frame'])
                errors = {}
                for view, x, y, w, h in [('angetube', 28, 156, 658, 370), ('fixed', 740, 156, 328, 184),
                                         ('wrist', 1084, 156, 328, 184)]:
                    item = probe['side'] if view == 'angetube' else probe['inputs'][view]
                    if not item['displayed']:
                        continue
                    src = decoded(footage[view], item['id'])
                    if view == 'angetube':
                        ref = cv2.resize(src, (w,h), interpolation=cv2.INTER_AREA)
                    else:
                        small = cv2.resize(src, (320,180), interpolation=cv2.INTER_AREA)
                        ref = np.asarray(Image.fromarray(small).resize((w,h)))
                    crop = target[y:y+h, x:x+w]
                    errors[view] = round(float(cv2.absdiff(crop, ref).mean()), 2)
                    assert errors[view] < 12, (name, label, view, errors[view])
                result_time = {'Event': probe.get('milestone_time'), 'Height': probe['height_result'],
                               'ACT': probe['act_result']}.get(label[0])
                checked.append(dict(turn=name, check=' / '.join(label), output_frame=probe['output_frame'],
                                    host_s=probe['t'], event_s=result_time, side=probe['side'].get('id'),
                                    inputs={v:f.get('id') for v,f in probe['inputs'].items()}, mean_pixel_errors=errors))
    return dict(frames=len(timeline), seconds=len(timeline)/edit['fps'], probes=checked)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    print(json.dumps(verify(parser.parse_args().folder), indent=2))
