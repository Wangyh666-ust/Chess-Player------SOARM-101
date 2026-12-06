"""Experimental, supervised contact policies for the five profiled pieces."""
from dataclasses import dataclass
from pathlib import Path

from robot_calibration.records import read_json

PICKUPS = Path('runs/remote/session1-five-piece-20261205-a/output')
RELEASES = Path('runs/manipulation/physical-act-centering-r16/selected-policy.json')
RELEASE_MODE = {'rook': 'act', 'queen': 'shadow', 'bishop': 'operator', 'king': 'operator', 'pawn': 'operator'}


@dataclass(frozen=True)
class Policies:
    pickup: object
    release: object
    mode: str

    def identity(self):
        return dict(pickup=self.pickup.digest, release=self.release.digest if self.release else None,
                    release_mode=self.mode)


def load_policies(session, profile, pieces):
    """Load every policy that this port owner can dispatch, before it connects."""
    selected = set(pieces).intersection(RELEASE_MODE)
    if session.get('supervised_piece_act') is not True or not selected:
        return {}
    from .e4_act import GraspACT
    hashes = read_json(PICKUPS / 'hashes.json')
    releases = read_json(RELEASES)['place']
    policies = {}
    for kind in sorted(selected):
        name, digest = kind, hashes[kind]['full']
        if kind == 'bishop':
            name = 'bishop-jaw-only'
            digest = read_json(PICKUPS / 'bishop-jaw-only.json')['sha256']
        pickup = GraspACT(profile, PICKUPS / f'{name}.pt', expected_digest=digest)
        mode = RELEASE_MODE[kind]
        release = None
        if mode in ('act', 'shadow'):
            artifact = releases['rook' if mode == 'act' else 'default']
            release = GraspACT(profile, Path(artifact['path']), expected_digest=artifact['sha256'])
        policies[kind] = Policies(pickup, release, mode)
    return policies


class SupervisedContact:
    def __init__(self, trial, policies, query, emit):
        self.trial = trial
        self.policies = policies
        self.query = query
        self.emit = emit
        self.phase = None
        self.first_failure = None
        self.action = None

    def record(self, phase, outcome, raw, *, command=None, failure=None):
        if failure is not None and self.first_failure is None:
            self.first_failure = failure
        action = self.action or {}
        self.emit('supervised_piece_contact', piece=self.trial['piece'], source=self.trial['source'],
                  destination=self.trial['destination'], phase=phase, release_mode=self.policies.mode,
                  model_digest=action.get('model_sha256'), frames=action.get('frames'), raw=raw,
                  observation_time=action.get('observation_time'), observation_ticks=action.get('observation_ticks'),
                  predicted_action=action.get('intent'), close_step=action.get('close_step'),
                  command=command, outcome=outcome, first_failure=self.first_failure)

    def decide(self, phase, poll):
        actor = self.policies.pickup if phase == 'clamp' else self.policies.release
        self.action = None
        if actor is not None:
            self.action = self.query(actor, 'grasp' if phase == 'clamp' else 'place', poll, return_action=True)
        return self.action

    def veto(self, phase, reason, raw):
        from .supervised_transfer import TaskCheck
        self.record(phase, 'vetoed', raw, failure=reason)
        raise TaskCheck(reason)

    def clamp(self, controller, result, raw, cycle, current, calibration, close_tap, recover):
        """One inference buys at most one jaw increment inside the shared stroke."""
        from .supervised_transfer import (CLOSING_TRACK_TICKS, JAW_TAP_TICKS, RecheckTap,
                                          repeat_close_goal, settled_close_sample)
        from .placement_guards import CheckedPathDeparture
        from manipulation.piece_profiles import round_trip_profile
        spec = round_trip_profile(self.trial['piece'])['pickup']
        low, high = spec['loaded_window_ticks']
        floor = spec['closing_goal_ticks']
        opened = result['start']['gripper']
        held = controller.raw(controller.goal).copy()
        if result['goals'][-1]['gripper'] != floor:
            self.veto('clamp', 'Stroke differs from the measured closing limit', raw)

        def sample():
            measured, _ = cycle()
            if held != controller.raw(controller.goal):
                self.veto('clamp', 'Latched goal changed during pickup', measured)
            return measured

        def verify_loaded_stop():
            # Outside the archived widths, use the Session 1 loaded-stop evidence.
            confirmed = None
            while True:
                action = self.decide('clamp', sample)
                before = settled_close_sample(controller, sample)
                if not current(action):
                    continue
                if action['intent'] not in ('hold', 'close'):
                    self.veto('clamp', 'Unexpected ACT intent at loaded stop', before)
                width = before['gripper']
                effort = width - held['gripper']
                if not 0 <= effort <= CLOSING_TRACK_TICKS:
                    self.veto('clamp', 'Jaw left its qualified closing envelope', before)
                if held['gripper'] > floor and effort < CLOSING_TRACK_TICKS:
                    return before, False  # A further screened increment is available.
                if effort == 0:
                    self.veto('clamp', 'Closing limit reached without measured contact', before)
                if opened - width <= CLOSING_TRACK_TICKS:
                    confirmed = None
                    continue
                if confirmed != width:
                    repeat_close_goal(controller)
                    after = settled_close_sample(controller, sample)
                    confirmed = width if after['gripper'] == width else None
                    self.record('clamp', 'rechecked latched effort', after, command=held)
                    if confirmed is None or not current(action):
                        continue
                    before = after
                if action['intent'] == 'hold':
                    return before, True

        for waypoint in result['goals']:
            check_latched = False
            verify_stop = False
            while verify_stop or check_latched or held['gripper'] > waypoint['gripper']:
                target = held
                try:
                    if verify_stop:
                        raw, clamped = verify_loaded_stop()
                        if clamped:
                            self.record('clamp', 'measured contact', raw)
                            return raw
                        verify_stop = check_latched = False
                        continue
                    action = self.decide('clamp', sample)
                    raw = sample()
                    if not current(action):
                        self.record('clamp', 'stale decision vetoed', raw)
                        continue
                    if action['intent'] != 'close' or action['close_step'] not in (.25, .5):
                        self.veto('clamp', 'Pickup ACT did not request a measured close increment', raw)
                    step = max(1, round(action['close_step'] * (calibration['range_max'] - calibration['range_min']) / 100))
                    tick = max(floor, waypoint['gripper'], held['gripper'] - min(step, JAW_TAP_TICKS),
                               raw['gripper'] - CLOSING_TRACK_TICKS)
                    if tick > held['gripper']:
                        self.veto('clamp', 'Jaw left its screened closing envelope', raw)
                    if check_latched:
                        tick = held['gripper']
                    previous = held
                    target = held | {'gripper': tick}
                    held, raw, clamped = close_tap(target, raw, opened, floor, permit=lambda: current(action))
                    if held != previous:
                        self.record('clamp', 'issued', raw, command=held)
                    if ((clamped and not low <= raw['gripper'] <= high)
                            or (not clamped and held['gripper'] == floor)):
                        self.record('clamp', 'checking latched closing effort', raw)
                        verify_stop = True
                        continue
                except CheckedPathDeparture as miss:
                    # A read can fail before or after a jaw write. Preserve the actual
                    # latched effort and verify contact again under a fresh decision.
                    if miss.goal not in (held, target):
                        raise
                    check_latched = check_latched or miss.goal != held
                    if miss.goal != held:
                        self.record('clamp', 'issued', miss.measured, command=miss.goal)
                    raw = recover(miss)
                    held = controller.raw(controller.goal).copy()
                    if held['gripper'] != miss.goal['gripper']:
                        raise
                    self.record('clamp', 'grasp hold recovered; resampling', raw)
                    continue
                except RecheckTap as stale:
                    self.record('clamp', 'dispatch vetoed', stale.actual)
                    continue
                check_latched = False
                if clamped:
                    self.record('clamp', 'measured contact', raw)
                    return raw
        self.veto('clamp', 'Closing limit reached without measured contact', raw)

    def release(self, poll, current):
        """Called only after measured pose, support and release authorization by the operator."""
        action = self.decide('open', poll)
        raw, _ = poll()
        if action is not None and not current(action):
            self.record('open', 'stale decision vetoed', raw)
            return False, action
        if self.policies.mode == 'act' and action['intent'] != 'open':
            self.veto('open', 'Release ACT did not authorize opening', raw)
        self.record('open', 'authorized by ACT' if self.policies.mode == 'act' else 'operator authorized', raw)
        return True, action
