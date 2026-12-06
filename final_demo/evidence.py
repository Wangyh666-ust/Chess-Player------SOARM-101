"""Read the bench recorder's files. All times are host monotonic seconds."""
import json
from bisect import bisect_right
from collections import defaultdict
from functools import cached_property, lru_cache
from pathlib import Path

import cv2


def records(path):
    if path.is_file():
        with path.open() as stream:
            yield from (json.loads(line) for line in stream if line.strip())


def read(path):
    return json.loads(path.read_text()) if path.is_file() and path.stat().st_size else {}


class Track:
    def __init__(self, rows=(), key='time_monotonic'):
        self.rows = sorted(rows, key=lambda row: row[key])
        self.times = [row[key] for row in self.rows]

    def at(self, t):
        index = bisect_right(self.times, t) - 1
        return self.rows[index] if index >= 0 else {}


class Camera:
    def __init__(self, folder, origin):
        self.origin = origin
        self.frames = {r['frame']: r for r in records(folder / 'frames.jsonl')}
        self.track = Track(self.frames.values(), 'read_end_s')
        self.file = folder / 'video.avi'
        self.capture = None

    def before(self, t):
        return self.track.at(t - self.origin)

    @lru_cache(maxsize=8)
    def image(self, frame, width, height):
        if frame not in self.frames or not self.file.is_file():
            return None
        if self.capture is None:
            self.capture = cv2.VideoCapture(str(self.file), cv2.CAP_FFMPEG)
        cap = self.capture
        if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != frame:
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, frame):
                return None
        ok, image = cap.read()
        if not ok or int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
            return None
        return cv2.cvtColor(cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2RGB)

    def close(self):
        if self.capture is not None:
            self.capture.release()
        self.image.cache_clear()


class Recording:
    def __init__(self, owner):
        self.owner = owner
        self.rows = list(records(owner / 'samples.jsonl'))
        setups = [r for r in self.rows if r['event'] == 'camera_setup']
        if len(setups) != 1:
            raise ValueError(f'{owner}: need one recorded camera_setup clock origin')
        self.origin = setups[0]['origin_monotonic']
        self.cams = {name: Camera(owner / name, self.origin) for name in ('fixed', 'wrist', 'angetube')}

    def boundary(self, turn):
        # A powered game opens one recorder. Registration IDs alone can collide between runs.
        for folder in (turn / 'preflight', turn):
            samples = read(folder / 'registration.json').get('observations', [])
            if samples:
                first = samples[0]
                fixed = self.cams['fixed'].frames.get(first['frame'], {})
                if abs(fixed.get('read_end_s', -1) - first['frame_time_s']) < 1e-6:
                    return self.origin + first['frame_time_s']
        raise ValueError(f'Cannot bind shared trace to {turn.name} using fixed registration ID and time')


def planner_files(turn):
    """Keep archived results untimed. mtimes can change when a run is copied."""
    plans = {}
    for path in sorted(turn.glob('**/request.json')):
        request = read(path)
        result = read(path.with_name('plan.json'))
        valid = bool(result) and (result.get('phase'), result.get('start')) == (
            request.get('phase'), request.get('start'))
        clearance = result.get('clearance', {}) if valid else {}
        goals = result.get('goals', []) if valid else []
        plans[str(path.parent.relative_to(turn))] = dict(
            phase=request.get('phase'), start=request.get('start'), held=request.get('held'), endpoint=goals[-1] if goals else None,
            waypoints=len(goals), clear=clearance.get('clear'), blocker=clearance.get('blocker'),
            reason=clearance.get('reason'), trial=request.get('trial', {}).get('notation'),
            request=str(path), result=str(path.with_name('plan.json')), time_monotonic=None)
    return plans


class Turn:
    def __init__(self, path, recording, lo, hi):
        self.path, self.rec = path, recording
        rows = [r for r in recording.rows if lo <= r['time_monotonic'] < hi]
        if not rows:
            raise ValueError(f'{path}: empty trace interval')
        boards = [dict(r, event='operator_board', time_monotonic=r['monotonic'])
                  for r in records(path.parent / 'operator-boards.jsonl') if lo <= r['monotonic'] < hi]
        self.boards = boards
        self.events = defaultdict(Track)
        groups = defaultdict(list)
        for row in rows + boards:
            groups[row['event']].append(row)
        for name, group in groups.items():
            self.events[name] = Track(group)
        self.connections = {view: Track(r for r in rows if r.get('view') == view
                                      and r['event'] in ('camera_disconnected', 'camera_reconnected'))
                            for view in recording.cams}
        self.phases = Track(r for r in rows if r.get('phase'))
        self.decisions = self.events['act_decision']
        self.work = Track([dict(r, begin=r.get('observation_time', r.get('feedback_monotonic')))
                           for r in rows if r['event'] in ('act_decision', 'act_prediction_expired')
                           and r.get('observation_time', r.get('feedback_monotonic')) is not None], 'begin')
        self.plans = planner_files(path)
        self.start = max(lo, rows[0]['time_monotonic'])
        fault = [r for r in rows if r['event'] in ('automatic_fault', 'automatic_stopped', 'automatic_check_failed')]
        confirmed = [b for b in boards if b['stage'] == 'after-withdrawal']
        self.end = (fault[0] if fault else confirmed[-1] if confirmed else rows[-1])['time_monotonic']
        self.milestones = Track(r for r in rows + boards if r['event'] in (
            'automatic_phase_complete', 'automatic_clamp_detected', 'automatic_release_confirmed',
            'automatic_test_lift_height', 'automatic_fault', 'automatic_check_failed', 'automatic_stopped', 'operator_board'))
        self.stops = Track(fault)
        self.outcomes = Track(r for r in self.milestones.rows if r['event'] != 'automatic_phase_complete')
        self.move = next((p['trial'] for p in self.plans.values() if p['trial']), path.name)

    @cached_property
    def geometry(self):
        # Preflight and execution requests have separate registrations.
        phases = {r['phase'] for r in self.phases.rows} | {'approach-sized'}
        return {name: read(Path(p['request'])) for name, p in self.plans.items() if name in phases}

    def clips(self, full):
        if full:
            return [('Continuous replay', self.start, self.end)]
        anchors = []
        def add(label, rows, before=0.8, after=2.2, last=False):
            if rows:
                t = rows[-1 if last else 0]['time_monotonic']
                anchors.append((label, max(t-before, self.start), min(t+after, self.end)))
        act = self.decisions.rows
        add('Pickup decision', [r for r in act if r['stage'] in ('grasp', 'close_check')])
        add('Clamp readback', self.events['automatic_clamp_detected'].rows)
        add('Lift clearance', self.events['automatic_test_lift_tap_cleared'].rows, 1.4, 1.3)
        add('Test lift', self.events['automatic_test_lift_height'].rows)
        carry = [r for r in self.events['automatic_phase_complete'].rows if r['phase'] == 'carry']
        if carry:
            entry = next((r for r in self.events['automatic_phase_ready'].rows if r['phase'] == 'carry'), None)
            taps = [r for r in self.events['automatic_jog_tap'].rows if entry and
                    entry['time_monotonic'] <= r['time_monotonic'] <= carry[0]['time_monotonic']]
            add('Carry to destination', [taps[len(taps)//2]] if taps else carry, 1.4, 1.4)
        height = self.events['b5_height_aware_decision'].rows
        place = [r for r in act if r['stage'] == 'place']
        add('Placement decision', place)
        add('Release decision', [r for r in height if r['intent'] == 'open'] or place, 1.0, 2, last=True)
        add('Release readback', self.events['automatic_release_confirmed'].rows)
        add('Board confirmation', [b for b in self.boards if b['stage'] == 'after-withdrawal'], 1.0, 0)
        add('Controller stop', self.stops.rows, 3, 0)
        if not anchors:
            anchors = [('Recorded interval', self.start, min(self.start + 5, self.end))]
        # Merge overlapping excerpts so the replay never goes backwards.
        clips = []
        for label, start, end in sorted(anchors, key=lambda a: a[1]):
            if clips and start <= clips[-1][2]:
                old, begin, prior = clips.pop()
                clips.append((old + ' / ' + label, begin, max(end, prior)))
            else:
                clips.append((label, start, end))
        return clips

    def state(self, t):
        phase_row = self.phases.at(t)
        phase = phase_row.get('phase')
        latest = self.decisions.at(t)
        work = self.work.at(t)
        pending = work and t < work['time_monotonic']
        decision = work if pending else latest
        if work and work['event'] == 'act_prediction_expired' and not pending and (
                not latest or work['time_monotonic'] > latest['time_monotonic']):
            decision = {}
        # An expired attempt has no stored image IDs. Never borrow another pair.
        if decision and (not pending and (t - decision['time_monotonic'] > 8 or
                                         self.phases.at(decision['time_monotonic']).get('phase') != phase)):
            decision = {}
        head = self.events['b5_height_aware_decision'].at(t)
        if not decision or pending or not head or head.get('observation_time') != decision.get('observation_time'):
            head = {}
        phase_plan = phase
        sized = self.events['automatic_jaw_sized'].at(t)
        if phase == 'approach' and sized and 'approach-sized' in self.plans:
            phase_plan = 'approach-sized'
        milestone = self.milestones.at(t)
        outcome = self.outcomes.at(t)
        if outcome and milestone.get('event') == 'automatic_phase_complete' and t-outcome['time_monotonic'] <= 2:
            milestone = outcome
        return dict(phase=phase, plan=phase_plan, decision=decision, pending=bool(pending),
                    head=head, feedback=self.events['feedback'].at(t), command=self.events['command'].at(t),
                    tap=self.events['automatic_jog_tap'].at(t), milestone=milestone)
