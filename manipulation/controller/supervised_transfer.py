"""Operator-gated hardware transfer phases using the guarded jogger adapter."""
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager, nullcontext
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from functools import lru_cache
from itertools import count, product

import numpy as np

from robot_calibration.records import ARM, JOINTS, read_json, write_json
from manipulation.piece_profiles import CONFIGS, round_trip_profile
from manipulation.controller import placement_guards
from robot_calibration.collection.collect_robot_calibration import check_positions
from manipulation.controller.d4_hover import corrected_tick
from manipulation.controller.visual_controller import PERIOD

PHASES = (
    ('approach', 'Verify the setup, empty gripper and clear approach. Enter to move to pickup hover.'),
    ('descend', 'Check that the open pads straddle the piece in both views. Enter for the pickup descent.'),
    ('clamp', 'Verify the pads straddle the piece and are clear of the board. Enter to close.'),
    ('test-lift', 'Inspect the grip. Enter for the 4 mm test lift.'),
    ('carry', 'Verify the piece is actually held upright and clear of the board, and the carry path is clear. Enter to carry.'),
    ('lower', 'Verify the piece is still held upright and the destination is empty. Enter to lower.'),
    ('open', 'Check the piece is upright at low release height and the jaw path is clear. Enter to open.'),
    ('withdraw', 'Verify the piece is detached and stable and the exit is clear. Enter to withdraw and return.'),
)
OBSERVATION_PHASES = ('observe-start', 'observe-end')
SQUARE_PHASES = ((OBSERVATION_PHASES[0], ''), *PHASES, (OBSERVATION_PHASES[1], ''))
TRACK_TICKS = 3
KNIGHT_PLACE = read_json(CONFIGS / 'knight_place.json')
B5_HOVER_GAP_M = tuple(v / 1000 for v in KNIGHT_PLACE['hover_piece_base_gap_mm'])
B5_KNIGHT_FILE_BIAS_M = KNIGHT_PLACE['b5_file_bias_mm'] / 1000
B5_CENTER_RADIUS_M = KNIGHT_PLACE['hover_center_radius_mm'] / 1000
B5_HEADING_TOL_DEG = KNIGHT_PLACE['heading_tolerance_deg']
B5_RELEASE_MIN_HEIGHT_M, B5_RELEASE_MAX_HEIGHT_M = (v / 1000 for v in KNIGHT_PLACE['release_piece_base_gap_mm'])
B5_RELEASE_RADIUS_M = KNIGHT_PLACE['release_center_radius_mm'] / 1000
B5_TAP_EXTRA_TICKS = KNIGHT_PLACE['lowering_first_read_overshoot_ticks']
FREE_TRAVEL_RADIUS_M = .010
WITHDRAW_TRAVEL_RADIUS_M = .015
D4_HOVER_RADIUS_M = .010
KNIGHT_PICKUP = read_json(CONFIGS / 'knight_pickup.json')
D4_GRASP_ACCEPT_M = KNIGHT_PICKUP['grasp_tolerance_mm'] / 1000
D4_DEMONSTRATED_GRIP_TICKS = 2092  # Above this width, use the additional confirmation tap.
D4_GRIP_SETTLE_S = 10.0  # R10 took 7.63 s to settle the last tick at an unchanged jaw goal.
APPROACH_TRACK_TICKS = 6
APPROACH_TRIM_TICKS = 8  # Existing guarded arm-feedback envelope.
OPENING_TRACK_TICKS = 8  # Same envelope as the guarded jaw feedback.
CLOSING_TRACK_TICKS = OPENING_TRACK_TICKS
ARM_TAP_TICKS = 3  # Approximately the jogger's default quarter-degree tap.
TEST_LIFT_RISE_M = .004
PICKUP_RANK_SCREEN_SECONDS = 4.
PICKUP_HOVER_TRIM_TAPS = 6
PICKUP_HOVER_TRIM_M = .0015  # Sufficient improvement at the precision of the physical hover checks.
STALL_OVERSHOOT_TICKS = 3  # Largest observed overshoot while backing off a stalled axis.
JAW_TAP_TICKS = 2  # Keep the reviewed close and release increments.
JOGGER_HANDOFF = 5
TEST_LIFT_ONLY = 'test-lift-only'
# Encoder pose latched by recovery in Trial 1 attempt 1795761537354293559.
ELBOW_HOLD_REFERENCE = dict(zip(JOINTS, (1880, 1765, 2390, 2857, 2026, 2191), strict=True))
ELBOW_HOLD_SECONDS = 5.
# Last complete encoder sample before the rank-8 knight descent stopped.
WRIST_CHECK_RUN = Path('runs/robot-calibration/supervised-game-demo-1795843774503745284'
                       '/trial-1-1795843896536212437/automatic')
WRIST_CHECK_START = dict(zip(JOINTS, (1922, 1656, 2526, 2789, 2022, 2189), strict=True))
WRIST_CHECK_GOALS = (2787, 2784)


class JogFallback(RuntimeError):
    pass


class ChangedTapPose(JogFallback):
    """The owner measured a different starting pose before an unsent tap."""


class TaskCheck(JogFallback):
    """An unconfirmed task outcome that a supervised operator can inspect."""


class JoggerHandoff(RuntimeError):
    pass


class RecheckTap(JoggerHandoff):
    """The unsent tap needs a new phase decision from this verified reading."""

    def __init__(self, actual):
        super().__init__('Fresh feedback requires a new tap decision')
        self.actual = actual


class HoverShifted(Exception):
    """Feedback moved outside the hover during the first placement observation."""


def check_elbow_hold_start(raw):
    print(f'Measured pose in ticks: {raw}', flush=True)
    if any(abs(raw[j] - ELBOW_HOLD_REFERENCE[j]) > APPROACH_TRIM_TICKS for j in JOINTS):
        print('Outside the archived elbow-hold posture. No goal sent. Reposition with support before retrying.', flush=True)
        return False
    return True


def check_wrist_start(raw):
    """Keep the test near the recorded load and within a three-tick first tap."""
    return all(abs(raw[j] - reference) <= (1 if j == 'wrist_flex' else TRACK_TICKS)
               for j, reference in WRIST_CHECK_START.items())


def measure_wrist_check(controller):
    """Send two confirmed wrist taps and score the same settle window as descent."""
    keys = controller.arm.operator
    start = controller.raw(controller.goal)
    actual = start
    previous = time.monotonic()
    commanded = []
    samples = []
    reason = None

    def poll():
        nonlocal actual, previous
        time.sleep(max(0., previous + PERIOD - time.monotonic()))
        event = keys.event(0)
        if event in ('stop', 'input-closed'):
            raise InterruptedError('Operator stopped the wrist check')
        controller.feedback()
        now = time.monotonic()
        if now - previous > .3:
            raise RuntimeError('Wrist check feedback missed its deadline')
        previous = now
        actual = dict(controller.raw_measured)
        if any(abs(actual[j] - start[j]) > controller.arm.recovery.drift_ticks for j in JOINTS if j != 'wrist_flex'):
            raise RuntimeError('A stationary joint drifted during the wrist check')
        low, high = sorted((start['wrist_flex'], controller.raw(controller.goal)['wrist_flex']))
        if not low - TRACK_TICKS <= actual['wrist_flex'] <= high + TRACK_TICKS:
            raise RuntimeError('Wrist moved outside the checked sweep')
        return event

    try:
        keys.terminal.discard_pending()
        keys.notify('Powered hold verified. Confirm the knight is removed, the wrist sweep and catch support are '
                    'clear, and your hands are clear. Enter runs the wrist check. S stops.')
        deadline = time.monotonic() + 30
        while True:
            event = poll()
            if not check_wrist_start(actual):
                raise RuntimeError('The wrist moved away from the verified starting posture')
            if event == 'next' and controller.emit('wrist_check_operator_confirmed', raw=actual):
                break
            if time.monotonic() >= deadline:
                raise RuntimeError('Timed out waiting for wrist-motion confirmation')
        for target in WRIST_CHECK_GOALS:
            send_raw(controller, start | {'wrist_flex': target}, actual)
            commanded.append(target)
            deadline = time.monotonic() + .9
            while True:
                poll()
                samples.append(dict(target=target, measured=actual['wrist_flex']))
                if target == WRIST_CHECK_GOALS[0] and abs(actual['wrist_flex'] - target) <= TRACK_TICKS:
                    break
                if time.monotonic() >= deadline:
                    if abs(actual['wrist_flex'] - target) > TRACK_TICKS:
                        raise RuntimeError(f'Wrist stayed at {actual["wrist_flex"]} for goal {target} '
                                           f'(limit {TRACK_TICKS} ticks)')
                    break
    except (OSError, RuntimeError, KeyboardInterrupt) as exc:
        reason = str(exc) or 'Operator interrupted the wrist check'
    return dict(tracking_passed=reason is None, reason=reason, start_raw=start, final_raw=actual,
                commanded_wrist_ticks=commanded, final_error_ticks=abs(actual['wrist_flex'] - WRIST_CHECK_GOALS[-1]),
                reached_exact_target=any(s['target'] == s['measured'] == WRIST_CHECK_GOALS[-1] for s in samples),
                samples=samples)


def measure_elbow_hold(controller, feedback):
    """Observe the seed under the arm's own weight without sending trajectory goals."""
    keys = controller.arm.operator
    expected = controller.raw(controller.goal)
    limit = controller.arm.recovery.drift_ticks
    peak = dict.fromkeys(JOINTS, 0)
    keys.terminal.discard_pending()
    keys.notify('Powered hold verified. Keep the catch support in place and clear of the arm. '
                'Once the arm is bearing its own weight and hands are clear, press Enter for the five-second check. S stops.')
    deadline = time.monotonic() + 30
    begun = None
    previous = time.monotonic()
    samples = 0
    reason = None
    try:
        while True:
            event = keys.event(0)
            if event in ('stop', 'input-closed'):
                raise RuntimeError('Operator stopped the hold check')
            controller.feedback()
            now = time.monotonic()
            if now - previous > .3:
                raise RuntimeError('Hold feedback missed its deadline')
            previous = now
            actual = feedback()
            for joint in JOINTS:
                peak[joint] = max(peak[joint], abs(actual[joint] - expected[joint]))
                if peak[joint] > limit:
                    raise RuntimeError(f'{joint} moved from {expected[joint]} to {actual[joint]} ticks (limit {limit})')
            if begun is None:
                if now >= deadline:
                    raise RuntimeError('Timed out waiting for the arm-weight confirmation')
                if event == 'next':
                    begun = now
                    controller.emit('elbow_hold_operator_confirmed', raw=actual)
            if begun is not None:
                samples += 1
                if now - begun >= ELBOW_HOLD_SECONDS:
                    break
            time.sleep(PERIOD)
    except (OSError, RuntimeError, KeyboardInterrupt) as exc:
        reason = str(exc) or 'Operator interrupted the check'
    return dict(hold_passed=reason is None, reason=reason, duration_s=ELBOW_HOLD_SECONDS,
                samples_after_confirmation=samples, limit_ticks=limit, max_deviation_ticks=peak,
                goal_ticks=expected, reference_ticks=ELBOW_HOLD_REFERENCE)


def planner_environment():
    paths = ['.', os.getenv('CALIBRATION_PYTHON_LIB', '.venv-robot-calibration/lib/python3.12/site-packages')]
    if os.getenv('PYTHONPATH'):
        paths.append(os.environ['PYTHONPATH'])
    return dict(os.environ, PYTHONPATH=os.pathsep.join(paths))


def wait_for_plan(pending, cycle, optional_seconds):
    started = time.monotonic()
    while pending():
        cycle()
        if optional_seconds is not None and time.monotonic() - started >= optional_seconds and pending():
            return False
    return True


POST_LIFT_PHASES = frozenset(('carry', 'carry-clearance', 'lower', 'lower-clearance', 'open', 'withdraw', 'withdraw-clearance'))


class PhasePlanner:
    """Reuse the simulation world while a square transfer polls live feedback."""
    def __init__(self):
        self.child = None
        self.in_query = False
        self.feedback_planner = None

    def close(self):
        if self.feedback_planner is not None:
            self.feedback_planner.close()
            self.feedback_planner = None
        if self.child is not None:
            if self.child.poll() is None:
                self.child.kill()
            self.child.wait()
            self.child.stdin.close()
            self.child = None

    def query(self, output, cycle, optional_seconds):
        # A feedback poll can itself need a clearance proof while the outer
        # request is still running. Give that poll its own reusable process.
        if self.in_query:
            if self.feedback_planner is None:
                self.feedback_planner = PhasePlanner()
            return self.feedback_planner.query(output, cycle, optional_seconds)
        self.in_query = True
        try:
            return self._query(output, cycle, optional_seconds)
        finally:
            self.in_query = False

    def _query(self, output, cycle, optional_seconds):
        errors = output / 'planner.log'
        with errors.open('x') as stderr:
            if self.child is None:
                self.child = subprocess.Popen(
                    [os.getenv('CHESS_SIM_PYTHON', '.venv-control/bin/python'), '-m',
                     'manipulation.controller.supervised_transfer_plan', '--phase-session'],
                    stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=stderr,
                    text=True, env=planner_environment())
        result = output / 'plan.json'
        try:
            self.child.stdin.write(json.dumps(str(output.resolve())) + '\n')
            self.child.stdin.flush()
            # The worker publishes the result by rename after the whole JSON is on disk.
            ready = wait_for_plan(lambda: not result.exists() and self.child.poll() is None,
                                  cycle, optional_seconds)
            if not ready:
                self.close()
                return 0, True
            if result.exists():
                return 0, False
            code = self.child.wait()
            self.close()
            return code or 1, False
        except BaseException:
            self.close()
            raise


# Archived descent replays use this public name and keyword.
DescentPlanner = PhasePlanner


def plan_phase(request, output, cycle, *, optional_route=False, optional_seconds=None, planner_session=None,
               descent_planner=None):
    """Run collision queries in the simulation environment while maintaining feedback."""
    output.mkdir()
    write_json(output / 'request.json', request)
    session = planner_session if planner_session is not None else descent_planner
    if session is not None:
        code, expired = session.query(output, cycle, optional_seconds)
    else:
        module = ('manipulation.controller.pickup_alignment_plan' if 'jaw_shift_mm' in request
                  else 'manipulation.controller.supervised_transfer_plan')
        with ((output / 'request.json').open() as payload, (output / 'plan.json').open('x') as response,
              (output / 'planner.log').open('x') as errors):
            child = subprocess.Popen([os.getenv('CHESS_SIM_PYTHON', '.venv-control/bin/python'), '-m', module],
                                     stdin=payload, stdout=response, stderr=errors, env=planner_environment())
            try:
                expired = not wait_for_plan(lambda: child.poll() is None, cycle, optional_seconds)
            finally:
                if child.poll() is None:
                    child.kill()
                child.wait()
            code = child.returncode
    if expired:
        write_json(output / 'plan.json', dict(start=request['start'], phase=request['phase'],
                   clearance=dict(clear=False, reason='Optional rank screen time budget reached')))
        return None
    if code:
        reason = (output / 'planner.log').read_text().strip().splitlines()
        if optional_route and code == 2 and reason and reason[-1].startswith('descend blocked:'):
            return None
        if code == 2 and reason and reason[-1].startswith(f"{request['phase']} blocked:"):
            if request.get('preflight'):
                from .pick_and_place import PreflightRejected
                raise PreflightRejected(reason[-1])
            if request['phase'] == 'carry' and request.get('carry_resume'):
                # The powered checkpoint certifies a hold. A refused route gives
                # the manual jogger no checked departure from that loaded pose.
                raise JogFallback(reason[-1])
            raise TaskCheck(reason[-1])
        raise JogFallback(reason[-1] if reason else 'The planner failed')
    result = read_json(output / 'plan.json')
    if result['start'] != request['start'] or result['phase'] != request['phase']:
        raise JogFallback('The plan does not match the active phase and measured start')
    if not result['clearance']['clear']:
        if optional_route and result['phase'] in ('approach-clearance', 'carry-clearance', 'lower-clearance', 'withdraw-clearance',
                                                   'observe-start-clearance', 'observe-end-clearance',
                                                   'grasp-correction', 'test-lift-tap-clearance', 'test-lift-clearance'):
            return None
        if request.get('preflight'):
            from .pick_and_place import PreflightRejected
            raise PreflightRejected(f"{result['phase']} blocked: {result['clearance'].get('reason', 'route is not clear')}")
        if result['phase'] == 'grasp-correction':
            raise JogFallback('No checked clearance for the measured and latched grasp correction poses')
        raise JogFallback('The planner could not verify phase clearance')
    return result


def send_raw(controller, requested, actual, *, probe_origin=None, decision_current=None):
    """Use the same press, release and pending input as a single jogger click."""
    if set(requested) != set(JOINTS) or any(type(v) is not int for v in requested.values()):
        raise RuntimeError('Malformed raw phase waypoint')
    arm = controller.arm
    previous = controller.raw(controller.goal)
    changed = [j for j in JOINTS if requested[j] != previous[j]]
    if not changed:
        return
    if len(changed) != 1:
        raise JogFallback('A planner tap must change exactly one joint')
    joint, = changed
    limit = JAW_TAP_TICKS if joint == 'gripper' else ARM_TAP_TICKS
    if abs(requested[joint] - previous[joint]) > limit:
        raise JogFallback(f'{joint} waypoint exceeds the {limit}-tick tap bound')
    if any(not low <= requested[j] <= high for j, (low, high) in arm.recovery.bounds.items()):
        raise JogFallback('Waypoint exceeds the reviewed raw envelope')
    target = encode_raw(arm, requested, controller.limits)
    if controller.clock() - controller.last_feedback > PERIOD:
        raise placement_guards.ExpiredTapFeedback('Feedback expired before the next waypoint')

    def check_clearance(raw, measured):
        if raw != requested:
            raise JogFallback('Jogger tap does not encode the collision-checked goal')
        if measured != actual:
            raise ChangedTapPose('Position changed after the tap was checked')
        limits = {'elbow_flex': controller.elbow_tracking_ticks,
                  'shoulder_lift': controller.shoulder_lift_tracking_ticks}
        tracking_limit = limits.get(joint, APPROACH_TRIM_TICKS)
        contains = getattr(controller, 'path_contains', None)
        if contains is not None:
            if not contains(measured, previous, raw):
                raise JogFallback('Jogger tap left the checked path')
            return
        if joint in ARM and tracking_limit is not None and abs(raw[joint] - measured[joint]) > tracking_limit:
            if probe_origin is not None and joint == 'elbow_flex':
                from robot_calibration.collection.elbow_tap_probe import permits_probe
                if permits_probe(previous, raw, measured, probe_origin, tracking_limit):
                    return
            raise JogFallback('Jogger tap would exceed the checked tracking envelope')

    def check_tap(raw, measured):
        check_clearance(raw, measured)
        if decision_current is not None and not decision_current():
            raise RecheckTap(measured)

    delta = target[joint] - controller.goal[joint]
    controller.press('joint', joint, 1 if delta > 0 else -1, abs(delta), calibrated_tap=True)
    controller.release(finish_tap=True)
    try:
        controller.apply_jog_input(check_tap=check_tap)
        if controller.raw(controller.goal) != requested:
            raise JogFallback(f'Jogger did not send {joint} tap: {controller.status}')
    finally:
        if controller.input is not None:
            controller.release()
    controller.emit('automatic_jog_tap', joint=joint, raw_target=requested)


def act_observation_current(action, cameras, now):
    return now - action['observation_time'] <= 1 and all(
        cameras[v].connection_generation == generation and cameras[v].latest_sample is not None
        and now - cameras[v].last_frame <= .3
        for v, generation in action['camera_generations'].items())


def fresh_tap(controller, requested, actual, cycle, *, contains=None, decision_current=None):
    """Re-read an unsent tap after an expired sample or changed encoder pose."""
    held = controller.raw(controller.goal).copy()
    path = contains if contains is not None else getattr(controller, 'path_contains', None)
    cleared = None

    def clearance(*poses):
        # A slow geometry calculation remains valid for this exact transition.
        # Fresh encoders, the latched goal and ACT are checked again at dispatch.
        nonlocal cleared
        if poses != cleared:
            if not path(*poses):
                return False
            cleared = tuple(p.copy() for p in poses)
        return True

    while True:
        try:
            with checked_path(controller, clearance if path is not None else None):
                if decision_current is None:
                    send_raw(controller, requested, actual)
                else:
                    send_raw(controller, requested, actual, decision_current=decision_current)
            return
        except (placement_guards.ExpiredTapFeedback, ChangedTapPose):
            pass  # The motor write has not been attempted.
        controller.emit('automatic_tap_feedback_refresh', measured=actual, held=held, unsent=requested)
        measured, _ = cycle()
        if controller.raw(controller.goal) != held:
            raise JogFallback('Latched goal changed while refreshing an unsent tap')
        if measured != actual or decision_current is not None and not decision_current():
            raise RecheckTap(measured)


def settled_close_sample(controller, sample):
    measured = sample()
    while controller.last_feedback < controller.last_send + .3:
        measured = sample()
    return measured


def repeat_close_goal(controller):
    """Send the latched motor goal again without increasing closing effort."""
    controller.arm.send(dict(controller.goal))
    controller.last_send = controller.clock()
    controller.emit('command', command=dict(controller.goal))


def confirm_d4_close(controller, cycle, actual, opened, close_limit, *, loaded, intent, allow_test_lift=False, arm_ok=None):
    """Compare settled encoder readings across distinct close writes with the arm held."""
    goal = controller.raw(controller.goal)
    jaw = 'gripper'

    def settled():
        while True:
            sample, _ = cycle()
            if controller.raw(controller.goal) != goal:
                raise JogFallback('Latched goal changed during the d4 confirmation close')
            if arm_ok is None:
                tracked = all(abs(sample[j] - goal[j]) <= TRACK_TICKS for j in ARM)
            else:
                tracked = arm_ok(sample, goal)
            if not tracked:
                raise TaskCheck('Arm shifted during the d4 confirmation close')
            if controller.last_feedback >= controller.last_send + .3:
                return sample

    entry = actual[jaw]
    actual = settled()
    before = actual[jaw]
    if opened - before <= CLOSING_TRACK_TICKS:
        raise TaskCheck('Insufficient measured jaw travel for a d4 confirmation close')
    lag = before - goal[jaw]
    if not 0 <= lag <= CLOSING_TRACK_TICKS:
        raise JogFallback('Jaw moved before d4 close confirmation')
    # Preserve the proven holding goal when a loaded grip already meets the
    # demonstrated width. A wider grip or an early ACT hold gets one more tap.
    loaded = (loaded or entry == before) and lag == CLOSING_TRACK_TICKS
    deepen = before > D4_DEMONSTRATED_GRIP_TICKS or not loaded
    target = max(close_limit, goal[jaw] - JAW_TAP_TICKS) if deepen else goal[jaw]
    for attempt in range(2):
        if controller.clock() - controller.last_feedback > PERIOD:
            controller.emit('automatic_tap_feedback_refresh', measured=actual, held=goal, unsent=target)
            refreshed = settled()
            if refreshed[jaw] != actual[jaw]:
                raise TaskCheck('Jaw width changed while refreshing the confirmation close')
            actual = refreshed
            if controller.clock() - controller.last_feedback > PERIOD:
                raise JoggerHandoff('Could not obtain fresh feedback for close confirmation')
        previous = goal[jaw]
        if target < previous:
            goal = goal | {jaw: target}
            fresh_tap(controller, goal, actual, cycle)
        else:
            # send_raw deliberately skips unchanged goals. Reissue the exact
            # latched goal through the same owner, as in close_until_repeat.
            repeat_close_goal(controller)
        controller.emit('d4_close_confirmation_write', intent=intent, goal_ticks=target,
                        previous_goal_ticks=previous, before_ticks=before, attempt=attempt+1)
        actual = settled()
        after = actual[jaw]
        controller.emit('d4_close_confirmation_read', goal_ticks=target, before_ticks=before, after_ticks=after)
        # R25 reached the demonstrated width on the second read and then held it.
        arriving = (attempt == 1 and target < after < before
                    and after - target <= CLOSING_TRACK_TICKS + 1)
        adjacent_loaded_read = (after == before + 1 and loaded
                                and 0 < after - target <= CLOSING_TRACK_TICKS)
        if after == before or arriving or adjacent_loaded_read:
            if adjacent_loaded_read or arriving or after - target == CLOSING_TRACK_TICKS + 1:
                # Observe the existing effort. The lift still needs a stable, loaded reading.
                deadline = controller.last_feedback + D4_GRIP_SETTLE_S
                stable_since = None
                stable_low = stable_high = after
                reason = 'Jaw is settling at the held close goal'
                print(f'Clamp warning: {reason}.', flush=True)
                controller.emit('automatic_warning', phase='clamp', reason=reason, goal_ticks=target)
                controller.emit('d4_close_settle_start', goal_ticks=target, measured_ticks=after)
                # Two distinct writes of this same goal reproduced the width.
                # Give ordinary settling its full window before qualifying a probe.
                probe = (allow_test_lift and loaded and attempt == 1 and before == after
                         and after - target == CLOSING_TRACK_TICKS + 1)
                while True:
                    actual = settled()
                    after = actual[jaw]
                    probe = probe and after == before
                    if controller.last_feedback > deadline:
                        if probe:
                            controller.emit('d4_test_lift_only', raw=actual, goal_ticks=target,
                                            travel_ticks=opened-after)
                            return goal, actual, TEST_LIFT_ONLY
                        raise TaskCheck(f'D4 jaw at {after} ticks did not settle to a loaded stop '
                                        f'within {D4_GRIP_SETTLE_S:g} s (goal {target})')
                    if not target < after <= before + 1:
                        raise JogFallback('Jaw lost its loaded stop during d4 settling')
                    if after - target > CLOSING_TRACK_TICKS:
                        stable_since = None
                        continue
                    if stable_since is None or max(stable_high, after) - min(stable_low, after) > 1:
                        stable_since = controller.last_feedback
                        stable_low = stable_high = after
                    else:
                        stable_low, stable_high = min(stable_low, after), max(stable_high, after)
                        if controller.last_feedback - stable_since >= .3:
                            controller.emit('d4_close_settled', goal_ticks=target, measured_ticks=after)
                            break
            residual = after - target
            if not (0 < residual <= CLOSING_TRACK_TICKS and (loaded or residual == CLOSING_TRACK_TICKS)):
                raise TaskCheck(f'Repeatable jaw position at {after} ticks without a qualified loaded d4 close '
                                f'(goal {target}, residual {residual} ticks)')
            controller.emit('automatic_clamp_detected', raw=actual, target=goal, travel_ticks=opened-after)
            return goal, actual, True
        if after > before or after < target:
            raise JogFallback('Unexpected jaw movement during d4 close confirmation')
        before = after
    raise TaskCheck('The confirmation close did not reproduce the d4 jaw reading')


def encode_raw(arm, requested, limits):
    try:
        target = placement_guards.encode_raw(arm, requested)
    except ValueError as exc:
        raise JogFallback(str(exc)) from exc
    check_positions(target, limits)
    return target


def tap_response_edge(actual, joint, step, extra=1):
    """Outer encoder response for a jog tap; the current pose covers a stalled motor."""
    if not step:
        return actual
    return actual | {joint: actual[joint] + step + (extra if step > 0 else -extra)}


def withdrawal_span(actual, held, target, response):
    """Include cross-axis encoder movement in the box checked before a withdrawal tap."""
    # Measured shafts can shift during a tap. Motor setpoints are exact register
    # values; the box also includes full catch-up to either latched setpoint.
    low = {j: min(min(actual[j], response[j]) - int(j in ARM), held[j], target[j]) for j in JOINTS}
    high = {j: max(max(actual[j], response[j]) + int(j in ARM), held[j], target[j]) for j in JOINTS}
    return actual, held, low, high


def pickup_response_edge(actual, held, joint, step):
    # A shaft may catch up to the accumulated goal and continue beyond it.
    # The powered shoulder advanced four ticks on a two-tick descent command.
    direction = 1 if step > 0 else -1
    farthest = (max if step > 0 else min)(actual[joint], held[joint])
    return actual | {joint: farthest + step + direction * STALL_OVERSHOOT_TICKS}


def clearance_rows(certificate):
    return certificate['path_rows_m'] if isinstance(certificate, dict) else certificate


def travel_radius_covers(anchor, certificate, *poses):
    if 'certified_span' in certificate:
        return False  # A bounded interval supplies no surrounding travel corridor.
    errors = [max(abs(raw[j] - anchor[j]) for raw in poses) for j in JOINTS]
    count = certificate.get('travel_row_count', 0)
    rows = certificate['path_rows_m']
    radius = certificate.get('travel_radius_m', FREE_TRAVEL_RADIUS_M)
    return 0 < radius <= WITHDRAW_TRAVEL_RADIUS_M and 0 < count <= len(rows) and all(
        sum(k * e for k, e in zip(row[1:], errors, strict=True)) <= radius
        for row in rows[:count])


def withdrawal_jog_corridor(plan):
    """Supervised manual tracking about the verified open-jaw withdrawal route."""
    if plan['phase'] != 'withdraw' or not plan['clearance']['clear']:
        raise ValueError('Manual free travel needs a checked withdrawal route')
    regions = list(zip([plan['start'], *plan['goals']], plan['transit_clearance_rows'], strict=True))
    return lambda *poses: any(travel_radius_covers(anchor, cert, *poses) for anchor, cert in regions)


class WithdrawalJogClearance:
    """Check new operator taps in the released-piece scene while the serial owner polls."""
    def __init__(self, plan, screen, *, close_planner=None):
        if plan['phase'] != 'withdraw' or not plan['clearance']['clear']:
            raise ValueError('Withdrawal jogging requires a screened post-release route')
        self.route = list(zip([plan['start'], *plan['goals']], plan['transit_clearance_rows'], strict=True))
        self.screen = screen
        self.close_planner = close_planner
        self.closed = Event()
        self.regions = []
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.pending = self.pending_span = self.rejected_span = None

    def contains(self, *poses):
        return (any(descent_box_covers(a, c, *poses) for a, c in reversed(self.regions))
                or any(descent_box_covers(a, c, *poses) for a, c in self.route))

    def permits_tap(self, measured, held, requested):
        # A stopped shaft can catch up to the latched goal or respond to the new tap.
        edge = measured.copy()
        for joint in JOINTS:
            step = requested[joint] - held[joint]
            if step:
                edge[joint] += step + (1 if step > 0 else -1)
        poses = (measured, held, requested, edge)
        if self.pending is not None and self.pending.done():
            future, self.pending = self.pending, None
            try:
                region = future.result()
            except (OSError, RuntimeError, ValueError) as exc:
                self.rejected_span = self.pending_span
                raise ValueError(f'Withdrawal tap clearance unavailable: {exc}') from exc
            if region is None:
                self.rejected_span = self.pending_span
            else:
                self.regions.append(region)
        if self.contains(*poses):
            return True
        low = {j: min(p[j] for p in poses) for j in JOINTS}
        high = {j: max(p[j] for p in poses) for j in JOINTS}
        span = [low, high]
        if (measured, span) == self.rejected_span:
            raise ValueError('Withdrawal tap lacks clearance for the measured and commanded motion')
        if self.pending is None:
            self.pending_span = (measured.copy(), span)
            self.pending = self.worker.submit(self.screen, *self.pending_span)
        return False

    def poll(self):
        if self.closed.wait(.02):
            raise InterruptedError('Withdrawal jog closed')

    def close(self):
        if self.closed.is_set():
            return
        self.closed.set()
        if self.close_planner is not None:
            if self.pending is None:
                self.close_planner()
            else:
                self.pending.add_done_callback(lambda _: self.close_planner())
        self.worker.shutdown(wait=False, cancel_futures=True)


def descent_box_covers(anchor, rows, *poses, jaw_ticks=TRACK_TICKS):
    if isinstance(rows, dict) and 'certified_span' in rows:
        low, high = rows['certified_span']
        return all(low[j] <= p[j] <= high[j] for p in poses for j in JOINTS)
    errors = [max(abs(raw[j] - anchor[j]) for raw in poses) for j in JOINTS]
    if isinstance(rows, dict):
        constraints = rows['path_rows_m']
        if constraints and all(sum(k * e for k, e in zip(row[1:], errors, strict=True)) <= row[0]
                               for row in constraints):
            return True
        # A local proof may tighten obstacle distances, never enlarge the nominal route.
        regions = rows.get('travel_regions', rows.get('carry_regions', ()))
        return (bool(regions) and travel_radius_covers(anchor, rows, *poses)
                and any(descent_box_covers(center, cert, *poses) for center, cert in regions))
    return (max(errors[:-1]) <= APPROACH_TRIM_TICKS and errors[-1] <= jaw_ticks
            and all(sum(k * e for k, e in zip(row[1:], errors, strict=True)) < row[0] for row in rows))


@contextmanager
def sweep_tracking(controller):
    """Use the sweep's shoulder/elbow bounds inside a screened travel region."""
    elbow, shoulder = controller.elbow_tracking_ticks, controller.shoulder_lift_tracking_ticks
    controller.elbow_tracking_ticks = controller.shoulder_lift_tracking_ticks = None
    try:
        yield
    finally:
        controller.elbow_tracking_ticks, controller.shoulder_lift_tracking_ticks = elbow, shoulder


@contextmanager
def checked_path(controller, contains):
    previous = getattr(controller, 'path_contains', None)
    if contains is not None:
        controller.path_contains = contains
    try:
        yield
    finally:
        if contains is not None:
            controller.path_contains = previous


def read_checked_feedback(controller, path, *, poll_stop=None, history=()):
    """Certify the entire observed settling span before returning to motion."""
    try:
        controller.feedback()
        if history and path is not None:
            measured, held = controller.raw_measured, controller.raw(controller.goal)
            if not path(*history, measured, held):
                raise placement_guards.CheckedPathDeparture(measured, held)
        return False
    except placement_guards.CheckedPathDeparture as miss:
        recover = getattr(path, 'recover', None)
        if recover is None or controller.raw_measured is None or miss.goal != controller.raw(controller.goal):
            raise
        measured, held = miss.measured, miss.goal
        previous = controller.raw_measured.copy()
        history = (*history, *miss.history)

    class SpanChanged(Exception):
        pass

    def read_again():
        while True:
            try:
                controller.feedback()
                return
            except placement_guards.FeedbackPending:
                if poll_stop is None:
                    raise
                time.sleep(PERIOD)
                poll_stop()

    while True:
        if poll_stop:
            poll_stop()
        poses = (previous, measured, held, *history)
        low, high = ({j: f(p[j] for p in poses) for j in JOINTS} for f in (min, max))

        def settling_feedback(*poses):
            # This predicate is read-only. A new extremum needs a new collision
            # proof, including both the old and new samples and the latched goal.
            if len(poses) != 2 or poses[1] != held:
                return False
            if any(not low[j] <= poses[0][j] <= high[j] for j in JOINTS):
                raise SpanChanged(poses[0].copy())
            return True

        settling_feedback.read_only = True
        controller.emit('automatic_path_recheck', before=previous, raw=measured, goal=held)
        try:
            with checked_path(controller, settling_feedback):
                read_again()
                if not recover(previous, measured, held, *history):
                    controller.emit('automatic_path_recheck_failed', before=previous, raw=measured, goal=held)
                    raise placement_guards.CheckedPathDeparture(measured, held)
        except SpanChanged as change:
            measured, = change.args
            history = (low, high)
            continue
        try:
            read_again()
        except placement_guards.CheckedPathDeparture as miss:
            if miss.goal != held:
                raise
            observed = (*miss.history, miss.measured)
            if all(low[j] <= p[j] <= high[j] for p in observed for j in JOINTS):
                raise  # The phase did not accept its purported clearance.
            measured, history = miss.measured, (low, high, *miss.history)
            continue
        fresh = controller.raw_measured
        if any(not low[j] <= fresh[j] <= high[j] for j in JOINTS):
            measured, history = fresh.copy(), (low, high)
            continue
        controller.emit('automatic_path_recovered', before=previous, raw=controller.raw_measured.copy(), goal=held)
        return True


def camera_segment(path, previous):
    """Cover the segment since the last camera-wait poll with the same phase proof."""
    def contains(*poses):
        return path(previous, *poses)

    recover = getattr(path, 'recover', None)
    if recover is not None:
        def recover_segment(before, measured, held, *history):
            return recover(before, measured, held, previous, *history)
        contains.recover = recover_segment
    return contains


class _BlockedTransit(Exception):
    """Unsent tap at a verified hold, available for replanning by the phase owner."""


def transit_steps(controller, result, actual, cycle, *, replan_hold=None, refine_carry=None, first_open_current=None):
    tried = set()
    while True:
        try:
            return _transit_steps(controller, result, actual, cycle, can_replan=replan_hold is not None,
                                  refine_carry=refine_carry, first_open_current=first_open_current)
        except _BlockedTransit as exc:
            measured, hold, target = exc.args
            key = tuple(tuple(p[j] for j in JOINTS) for p in (measured, hold[2], target))
            if key in tried:
                refused = JogFallback if result['phase'] == 'carry' else JoggerHandoff
                raise refused('Replacement route returned the same blocked transit tap at the same hold') from None
            tried.add(key)
            result, actual = replan_hold(measured, hold)


def _transit_steps(controller, result, actual, cycle, *, can_replan, refine_carry, first_open_current):
    """Advance through clearance-certified transit taps, without settling at waypoints."""
    anchors = [result['start'], *result['goals']]
    rows = result['transit_clearance_rows']
    waypoints = anchors
    count = len(waypoints)
    if 'travel_held_start' in result and result['travel_held_start'] != controller.raw(controller.goal):
        raise JogFallback('Latched command changed after travel planning')
    if 'landing_centers' in result:
        centers, extra = result['landing_centers'], result['landing_rows']
        if (result['phase'] not in ('lower', 'open') or result['held_start'] != controller.raw(controller.goal)
                or len(centers) != count or len(extra) != count):
            raise JogFallback('Landing plan differs from the latched motor goals')
        anchors = [*anchors, *centers]
        rows = [*rows, *extra]

    spatial = bool(rows and isinstance(rows[0], dict))
    contact_open = result['phase'] == result.get('contact_phase') == 'open' and result.get('release_window')
    contact_lower = result['phase'] == result.get('contact_phase') == 'lower' and 'landing_rows' in result
    contact_descent = result['phase'] == result.get('contact_phase') == 'descend'
    if contact_descent and (not spatial or 'grasp_range' not in result):
        raise JogFallback('Pickup descent requires spatial clearance for the open jaws')
    if spatial and not (contact_open or contact_lower or contact_descent) and result['phase'] not in ('empty-travel', 'carry', 'withdraw', *OBSERVATION_PHASES):
        raise JogFallback('Free-travel geometry supplied for a contact phase')
    if (len(rows) != len(anchors) or count < 2
            or any(isinstance(c, dict) != spatial or spatial and not c.get('path_rows_m') for c in rows) or any(
            len(row) != 1 + len(JOINTS) or not np.isfinite(row).all() or min(row[1:]) < 0
            for certificate in rows for row in clearance_rows(certificate))):
        raise JogFallback('Invalid transit clearance certificates')
    entry_box = None
    entry = result.get('carry_entry')
    entry_pending = entry is not None
    if entry_pending:
        if result['phase'] != 'carry' or not spatial or 'travel_held_start' not in result:
            raise JogFallback('Carry entry needs the screened route and its latched goals')
        center, region = entry['region']
        entry_box = len(rows)
        anchors, rows = [*anchors, center], [*rows, region]
    upward = result.get('upward_withdrawal', False)
    if upward and (result['phase'] != 'withdraw' or not spatial or any(
            pose[j] != waypoints[0][j] for pose in waypoints[1:] for j in ('shoulder_pan', 'wrist_roll', 'gripper'))):
        raise JogFallback('Upward withdrawal may move only shoulder lift, elbow flex and wrist flex')
    if contact_descent:
        grasp = result['grasp_range']
        _, _, grasp_settling_error = grasp_errors(controller, result['start'], np.asarray(grasp['local_points']),
                                                   np.asarray(grasp['base_targets']), spatial=True)
    arm_travel = contact_descent or result['phase'] in ('empty-travel', 'carry', 'lower', 'withdraw', *OBSERVATION_PHASES)
    last_box = 0
    window = result.get('opening_window')
    if window:
        low, high = window
        narrowing = result['phase'] == 'size-jaw' and anchors[0]['gripper'] > high
        endpoint = low if narrowing else high
        if (result['phase'] not in ('size-jaw', 'open') or low > high or (low == high and result['phase'] != 'size-jaw')
                or waypoints[-1]['gripper'] != endpoint
                or any((b['gripper'] - a['gripper']) * (-1 if narrowing else 1) < 0
                       for a, b in zip(waypoints, waypoints[1:]))):
            raise JogFallback('Invalid screened jaw opening path')

    widen_to = result.get('withdraw_open_limit')
    shoulder_departure_end = result.get('carry_rise_end', result.get('withdraw_shoulder_end', 0))
    if widen_to is not None and (result['phase'] != 'withdraw' or not spatial
            or type(widen_to) is not int or widen_to <= anchors[0]['gripper']
            or waypoints[-1]['gripper'] != widen_to):
        raise JogFallback('Invalid post-release opening limit')

    def opening_reached(sample, held):
        if not window:
            return False
        if not narrowing and sample['gripper'] > high:
            raise JoggerHandoff('Measured opening exceeded the rook cap')
        return low <= sample['gripper'] <= high and held['gripper'] <= high

    def covered(i, *poses):
        return descent_box_covers(anchors[i], rows[i], *poses, jaw_ticks=APPROACH_TRIM_TICKS)

    def alternate_carry_tap(actual, held, waypoint, blocked, boxes, axes):
        # Bring a latched arm goal closer to both its encoder and this waypoint.
        # Each such write consumes a finite part of the remaining waypoint error.
        for axis in sorted(axes, key=lambda j: abs(actual[j] - held[j]), reverse=True):
            residual = actual[axis] - held[axis]
            remaining = waypoint[axis] - held[axis]
            if residual * remaining <= 0:
                continue
            for ticks in range(min(ARM_TAP_TICKS, abs(residual), abs(remaining)), 0, -1):
                step = ticks if remaining > 0 else -ticks
                goal = held | {axis: held[axis] + step}
                if goal == blocked:
                    continue
                response = tap_response_edge(actual, axis, step)
                regions = [i for i in boxes if covered(i, actual, held, goal, response)]
                if regions:
                    return axis, goal, regions

    def transit_path(indices, *edge):
        def contains(*poses):
            return any(covered(i, *edge, *poses) for i in indices)

        if spatial and arm_travel and refine_carry is not None:
            def recover(previous, measured, goal, *history):
                span = (measured, previous, goal, *history, *edge)
                nearby = [i for i in indices if covered(i, goal) and travel_radius_covers(anchors[i], rows[i], *span)]
                if not nearby:
                    return False
                region = refine_carry(span)
                if region is None or not descent_box_covers(*region, *span):
                    return False
                for i in nearby:
                    rows[i].setdefault('travel_regions', []).append(region)
                return contains(*span)
            contains.recover = recover
        return contains

    for index in range(1, count):
        anchor, previous = waypoints[index], waypoints[index-1]
        changed = [j for j in JOINTS if anchor[j] != previous[j]]
        jaw_edge = changed == ['gripper']
        widening = (jaw_edge and widen_to is not None and
                    previous['gripper'] < anchor['gripper'] <= widen_to)
        if (len(changed) > 1 or any(abs(anchor[j]-previous[j]) >
                (JAW_TAP_TICKS if j == 'gripper' else ARM_TAP_TICKS) for j in changed)
                or (changed and not widening and jaw_edge != (result['phase'] in ('open', 'size-jaw')))):
            raise JogFallback('Invalid transit edge')
        held = controller.raw(controller.goal)
        while True:
            joint = changed[0] if changed else None
            target = held
            if joint is not None and held[joint] != anchor[joint]:
                step = JAW_TAP_TICKS if joint == 'gripper' else ARM_TAP_TICKS
                delta = max(-step, min(step, anchor[joint] - held[joint]))
                # An already-latched departure can be ahead of the first measured waypoint.
                forward_only = widening or index <= shoulder_departure_end
                if forward_only and delta * (anchor[joint] - previous[joint]) < 0:
                    joint = None
                elif not window or delta * (-1 if narrowing else 1) > 0:
                    target = held | {joint: held[joint]+delta}
            deadline = time.monotonic() + .9
            checked_spans = set()
            alternate = None
            while True:
                # A single box must cover the entire proposed transition.
                if entry_pending and controller.raw(controller.goal) != result['travel_held_start']:
                    raise JogFallback('Latched command changed before the carry departure')
                boxes = range(index, max(-1, last_box % count-2), -1)
                if 'landing_centers' in result:
                    boxes = [*boxes, *(i + count for i in boxes)]
                hold_boxes = boxes
                if entry_pending or last_box == entry_box:
                    hold_boxes = [*boxes, entry_box]
                if target == held or (entry_pending and target == entry['target']):
                    boxes = hold_boxes
                hold_box = next((i for i in hold_boxes if covered(i, actual, held)), None)
                if hold_box is None and spatial and refine_carry is not None:
                    # Fresh entry or waypoint transition: re-read against all
                    # nearby regions before asking for a new local return path.
                    with checked_path(controller, transit_path(hold_boxes)):
                        actual, _ = cycle()
                    hold_box = next((i for i in hold_boxes if covered(i, actual, held)), None)
                if hold_box is None:
                    raise JogFallback('Measured transit or held goal left the checked clearance corridor')
                if contact_lower and 'release_window' in result:
                    window_at_rest = result['release_window']
                    if sagged_into_release_window(controller, actual, held, window_at_rest):
                        with checked_path(controller, transit_path([hold_box], held)):
                            fresh, _ = cycle()
                        if controller.raw(controller.goal) != held:
                            raise JogFallback('Latched goal changed during the landing reread')
                        if (stable_release_read(controller, actual, fresh, window_at_rest)
                                and sagged_into_release_window(controller, fresh, held, window_at_rest)
                                and covered(hold_box, actual, fresh, held)):
                            controller.emit('automatic_lower_in_release_window', raw=fresh, goal=held)
                            return fresh, (anchors[hold_box], rows[hold_box], held)
                        actual = fresh
                        continue
                if (result['phase'] == 'carry' and 'placement_window' in result
                        and index - 1 >= result['placement_approach_index']):
                    low, high, _, upright = placement_geometry(controller, actual, result['placement_window'])
                    if upright and B5_HOVER_GAP_M[0] <= low and high <= B5_HOVER_GAP_M[1]:
                        # Fine centering still belongs to the planner at this point.
                        return actual, (anchors[hold_box], rows[hold_box], held)
                if widen_to is not None and held['gripper'] == widen_to and joint in ARM:
                    if not widen_to - OPENING_TRACK_TICKS <= actual['gripper'] <= widen_to:
                        with checked_path(controller, transit_path([hold_box], held)):
                            actual, _ = cycle()
                        continue
                if opening_reached(actual, held) and (not result.get('finish_open_stroke') or held['gripper'] == high):
                    actual, _ = cycle()
                    if not covered(hold_box, actual, held):
                        raise JogFallback('Jaw left the screened opening path while settling')
                    if opening_reached(actual, held):
                        return actual, (anchors[hold_box], rows[hold_box], held)
                    continue
                step = target[joint] - held[joint] if joint else 0
                response = tap_response_edge(actual, joint, step) if joint in ARM or widening else actual
                span = (actual, held, target, response)
                if step and (upward or result.get('sideways_withdrawal')):
                    span = withdrawal_span(*span)
                candidates = [i for i in boxes if covered(i, *span)]
                # Rank-4 travel bounds both encoders and latched goals in a common
                # clearance box. Shoulder and elbow may catch up on the next tap.
                sweep_axis = arm_travel and joint in ('shoulder_lift', 'elbow_flex')
                landing_approach = index-1 >= result.get('placement_approach_index', count)
                if joint == 'gripper' and 'landing_centers' in result:
                    projected = tap_response_edge(actual, joint, step, extra=0)
                    candidates = [i for i in candidates if covered(i, actual, held, target, projected)]
                if not candidates and spatial and refine_carry is not None:
                    key = tuple(tuple(p[j] for j in JOINTS) for p in span)
                    nearby = [i for i in boxes if travel_radius_covers(anchors[i], rows[i], *span)]
                    if nearby and key not in checked_spans:
                        checked_spans.add(key)
                        with checked_path(controller, transit_path([hold_box], held)):
                            proof = refine_carry(span)
                            actual, _ = cycle()
                        if proof is not None:
                            for i in nearby:
                                rows[i].setdefault('travel_regions', []).append(proof)
                        continue  # Feedback can change while the planner runs.
                if contact_descent and not candidates and grasp_settling_error(actual, held) <= D4_GRASP_ACCEPT_M:
                    # The next tap is optional once the measured pads and all
                    # possible settling already qualify for the grasp handoff.
                    controller.emit('automatic_descent_in_grasp_range', raw=actual, goal=held, unsent=target)
                    return actual, (anchors[hold_box], rows[hold_box], held)
                if joint and not candidates and landing_approach:
                    controller.emit('automatic_carry_to_landing_approach', raw=actual, goal=held,
                                    unsent=target, projected=response)
                    return actual, (anchors[hold_box], rows[hold_box], held)
                if candidates and (spatial or joint is None or sweep_axis or abs(target[joint]-actual[joint]) <= APPROACH_TRIM_TICKS):
                    break
                if time.monotonic() >= deadline:
                    if index-1 >= result.get('placement_approach_index', count):
                        controller.emit('automatic_carry_to_landing_approach', raw=actual, goal=held)
                        return actual, (anchors[hold_box], rows[hold_box], held)
                    if spatial and result['phase'] == 'carry' and joint in ARM:
                        axes = (joint,) if index <= shoulder_departure_end else ARM
                        alternate = alternate_carry_tap(actual, held, anchor, target,
                                                        [i for i in boxes if i != entry_box], axes)
                        if alternate:
                            blocked = target
                            joint, target, candidates = alternate
                            break
                    if can_replan and arm_travel:
                        raise _BlockedTransit(actual, (anchors[hold_box], rows[hold_box], held), target)
                    if not spatial or actual == held:
                        raise JoggerHandoff('Next transit tap exceeds the checked clearance or motor tracking range')
                with (sweep_tracking(controller) if arm_travel else nullcontext(),
                      checked_path(controller, transit_path([hold_box]) if spatial else None)):
                    actual, _ = cycle()
            before = actual
            send_path = transit_path(candidates, before, held, target) if spatial else None
            hold_path = transit_path([hold_box], before, held) if spatial else None
            with (sweep_tracking(controller) if arm_travel else nullcontext(), checked_path(controller, hold_path)):
                try:
                    first_open = first_open_current is not None and target != held
                    if first_open and not first_open_current(actual):
                        raise RecheckTap(actual)
                    fresh_tap(controller, target, actual, cycle, contains=send_path,
                              decision_current=(lambda: first_open_current(actual)) if first_open else None)
                    if first_open:
                        first_open_current = None
                except RecheckTap as refresh:
                    if first_open_current is not None:
                        raise
                    actual = refresh.actual
                    if not covered(hold_box, before, held, actual):
                        raise JogFallback('Transit feedback left the checked hold before dispatch')
                    continue
                with checked_path(controller, send_path):
                    actual, _ = cycle()
            box = next((i for i in candidates if covered(i, before, held, target, actual)), None)
            if box is None:
                raise JogFallback('Transit feedback left the clearance certified for the tap')
            if target != held:
                entry_pending = False  # Retain this hold; future writes require ordinary route clearance.
            last_box, held = box, target
            if alternate:
                controller.emit('automatic_carry_alternate_tap', raw=before, blocked=blocked,
                                goal=target, measured_after=actual, waypoint=index)
                continue  # Recompute the nominal edge from fresh feedback and the new goals.
            if joint is None or target[joint] == anchor[joint] or (
                    window and (target[joint]-anchor[joint]) * (-1 if narrowing else 1) > 0):
                break
    if window:
        while not opening_reached(actual, held):
            actual, _ = cycle()
            if not covered(last_box, actual, held):
                raise JogFallback('Jaw left the screened opening path while settling')
    if result['phase'] in OBSERVATION_PHASES:
        # The next board vote must hold the observation endpoint, even if a
        # preceding route region also covered the final tap during settling.
        endpoint = count - 1
        if not covered(endpoint, held):
            if can_replan:
                raise _BlockedTransit(actual, (anchors[last_box], rows[last_box], held), anchors[endpoint])
            raise JoggerHandoff('Observation endpoint does not cover the latched motor goals')
        while not covered(endpoint, actual, held):
            with checked_path(controller, transit_path([last_box, endpoint])):
                actual, _ = cycle()
        last_box = endpoint
    return actual, (anchors[last_box], rows[last_box], held)


def held_board_pose(controller, raw, spec):
    wrist = controller.ik.pose(controller.arm.normalized_positions(raw))
    return np.asarray(spec['board_from_base']) @ wrist @ np.asarray(spec['attachment'])


def knight_heading_deg(pose):
    """Signed heading of the knight's nose from increasing rank, positive toward h."""
    return float(np.degrees(np.arctan2(pose[0, 0], pose[1, 0])))


def placement_geometry(controller, raw, spec, *, hover=False):
    """Bound the knight's base height from the screened pose over the destination square."""
    pose = held_board_pose(controller, raw, spec)
    reference = np.asarray(spec['reference'])
    gap = spec['base_gap'] + pose[2, 3] - reference[2, 3]
    pitch_error = spec['radius'] * np.linalg.norm(pose[2, :3] - reference[2, :3])
    offset = pose[:2, 3] - (spec['hover_xy'] if hover else spec['xy'])
    return gap - pitch_error, gap + pitch_error, float(np.linalg.norm(offset)), pose[2, 2] > np.cos(np.deg2rad(14))


def landing_hold(start, held, regions):
    """Select the R32 landing region shared by the measured pose and latched goal."""
    for anchor, rows in regions:
        if descent_box_covers(anchor, rows, start, held, jaw_ticks=APPROACH_TRIM_TICKS):
            return anchor, rows, held
    return None


def opening_region(plan, *poses):
    regions = [(plan['start'], plan['transit_clearance_rows'][0])]
    if 'landing_centers' in plan:
        regions.append((plan['landing_centers'][0], plan['landing_rows'][0]))
    return next(((anchor, rows) for anchor, rows in regions
                 if descent_box_covers(anchor, rows, *poses, jaw_ticks=OPENING_TRACK_TICKS)), None)


def release_geometry_in_range(geometry):
    low, high, radius, upright = geometry
    return upright and B5_RELEASE_MIN_HEIGHT_M <= low and high <= B5_RELEASE_MAX_HEIGHT_M and radius <= B5_RELEASE_RADIUS_M


def in_release_window(controller, raw, spec):
    return release_geometry_in_range(placement_geometry(controller, raw, spec))


def sagged_into_release_window(controller, raw, held, spec):
    measured = placement_geometry(controller, raw, spec)
    commanded = placement_geometry(controller, held, spec)
    if held == spec.get('held_ticks'):
        commanded = (spec['held_gap'], spec['held_gap'], *commanded[2:])
    # Even allowing for tilt, the loaded wrist is lower than the pose the motors
    # are holding. Both poses already qualify for the normal release review.
    return measured[1] < commanded[0] and all(map(release_geometry_in_range, (measured, commanded)))


def release_height_ok(controller, measured, spec):
    return placement_geometry(controller, measured, spec)[1] <= B5_RELEASE_MAX_HEIGHT_M


def stable_release_read(controller, previous, measured, spec):
    return (all(abs(measured[j] - previous[j]) <= 1 for j in ARM)
            and all(release_height_ok(controller, sample, spec) for sample in (previous, measured)))


def release_hold_tap(controller, profile, route, actual, held, action):
    """Check the closed-jaw adjustment requested by ACT during the release review."""
    from manipulation.calibration import arm_from_model

    if action['intent'] != 'hold':
        return None
    window = route['release_window']
    target = arm_from_model(profile, action['arm_model_rad'])
    measured = arm_from_model(profile, action['state'][:5])
    axis = max(('shoulder_lift', 'wrist_flex'), key=lambda j: abs(target[j]-measured[j]))
    delta = round((target[axis]-measured[axis])*4095/360)
    step = max(0 if axis == 'shoulder_lift' else -ARM_TAP_TICKS, min(ARM_TAP_TICKS, delta))
    goal = held | {axis: held[axis]+step}
    edge = tap_response_edge(actual, axis, step)
    if step and all(in_release_window(controller, p, window) for p in (actual, held, goal, edge)):
        region = opening_region(route, actual, held, goal, edge)
        if region is not None:
            return goal, region

    # A release observation can still call for lowering. R37's one-tick
    # shoulder assist keeps the jaw loaded and checks the tilted base through
    # breakaway. A fresh opening plan and ACT observation follow the tap.
    if not in_release_window(controller, actual, window):
        return None
    tap = b5_tap(controller, profile, route | {'placement_window': window}, actual, held, action, settle_down=True)
    if tap is not None:
        goal, _ = tap
        joint = 'shoulder_lift'
        edge = tap_response_edge(actual, joint, goal[joint] - held[joint], B5_TAP_EXTRA_TICKS)
        region = opening_region(route, actual, held, goal, edge)
        if region is not None:
            return goal, region
    return None


def at_b5_hover(geometry, heading_deg=0.):
    low, high, radius, upright = geometry
    return (upright and B5_HOVER_GAP_M[0] <= low and high <= B5_HOVER_GAP_M[1]
            and radius <= B5_CENTER_RADIUS_M and abs(heading_deg) <= B5_HEADING_TOL_DEG)


def settled_encoders(readings):
    """Four fresh readings spanning at most one encoder tick on each joint."""
    if len(readings) != 4:
        return False
    for joint in JOINTS:
        ticks = [reading[joint] for reading in readings]
        if max(ticks) - min(ticks) > 1:
            return False
    return True


def placement_span_covered(holds, low, high):
    """Prove the entire motion box using only certificates from this landing plan."""
    def covered(left, right):
        return any(descent_box_covers(anchor, rows, left, right, jaw_ticks=OPENING_TRACK_TICKS)
                   for anchor, rows, _ in holds)

    if covered(low, high):
        return True
    # Reject an uncovered endpoint cheaply. Covered endpoints alone do not prove the interior.
    if not covered(low, low) or not covered(high, high):
        return False
    for joint in JOINTS:
        width = high[joint] - low[joint]
        if width == 0:
            continue
        cuts = [low[joint] + width * i / 4 for i in range(5)]
        if all(covered(low | {joint: a}, high | {joint: b}) for a, b in zip(cuts, cuts[1:])):
            return True
    return False


def placement_feedback_span(holds, previous, actual, held):
    low, high = previous
    if any(not low[j] <= actual[j] <= high[j] for j in JOINTS):
        low = {j: min(low[j], actual[j]) for j in JOINTS}
        high = {j: max(high[j], actual[j]) for j in JOINTS}
        if not placement_span_covered(holds, low, high):
            raise JogFallback('Placement feedback left the checked tap')
    # The entire transition through this reading is verified. For the next
    # read, the servos can settle from here to the same latched goal.
    return ({j: min(actual[j], held[j]) for j in JOINTS},
            {j: max(actual[j], held[j]) for j in JOINTS})


def placement_regions(route):
    anchors = [route['start'], *route['goals'], *route.get('landing_centers', ())]
    rows = [*route['transit_clearance_rows'], *route.get('landing_rows', ())]
    anchors.extend(route.get('hover_centers', ()))
    rows.extend(route.get('hover_rows', ()))
    anchors.extend(route.get('response_centers', ()))
    rows.extend(route.get('response_rows', ()))
    return list(zip(anchors, rows, strict=True))


def b5_tap(controller, profile, route, actual, held, action=None, *, settle_down=False):
    """Choose one screened closed-jaw tap for planner centering or ACT descent."""
    spec = route['placement_window']
    low, high, radius, _ = placement_geometry(controller, actual, spec, hover=action is None)
    hover_z = sum(B5_HOVER_GAP_M) / 2
    directions = {joint: range(-ARM_TAP_TICKS, ARM_TAP_TICKS + 1)
                  for joint in ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex')}
    def hover_distance(heading, radial, base_z):
        excess = max(0., abs(heading) - B5_HEADING_TOL_DEG)
        return np.hypot(np.hypot(radial, base_z - hover_z), B5_CENTER_RADIUS_M * excess / B5_HEADING_TOL_DEG)

    if action is None:
        heading = knight_heading_deg(held_board_pose(controller, actual, spec))
        distance = hover_distance(heading, radius, (low + high) / 2)
        if abs(heading) > B5_HEADING_TOL_DEG:
            directions['wrist_roll'] = range(-ARM_TAP_TICKS, ARM_TAP_TICKS + 1)
    if action is not None:
        from manipulation.calibration import arm_from_model
        target = arm_from_model(profile, action['arm_model_rad'])
        state = arm_from_model(profile, action['state'][:5])
        directions = {}
        for joint in ('shoulder_lift', 'wrist_flex'):
            delta = round((target[joint] - state[joint]) * 4095 / 360)
            sign = 1 if delta > 0 else -1
            directions[joint] = [sign * n for n in range(1, min(ARM_TAP_TICKS, abs(delta)) + 1)]
        if settle_down:
            if action['intent'] != 'hold':
                return None
            directions = {'shoulder_lift': (-1, 1)}
    regions = placement_regions(route)
    best = None
    for joint, steps in directions.items():
        for step in steps:
            if not step:
                continue
            goal = held | {joint: held[joint] + step}
            response = actual | {joint: actual[joint] + step}
            floor, ceiling, offset, upright = placement_geometry(controller, response, spec, hover=action is None)
            if not upright:
                continue
            if action is None:
                if floor < min(low, B5_HOVER_GAP_M[0]):
                    continue
                heading = knight_heading_deg(held_board_pose(controller, response, spec))
                error = hover_distance(heading, offset, (floor + ceiling) / 2)
                # A wrist tap can finish heading alignment while remaining within
                # the height and center tolerances, even if its distance score rises.
                if error >= distance and not at_b5_hover((floor, ceiling, offset, upright), heading):
                    continue
                score = (error >= distance, error)
            else:
                score = floor
                if ceiling >= high:
                    continue
                if not (B5_RELEASE_MIN_HEIGHT_M <= floor < low and ceiling <= B5_HOVER_GAP_M[1] and offset <= B5_RELEASE_RADIUS_M):
                    continue
            if best is not None and score >= best[0]:
                continue
            holds = [(a, r, goal) for a, r in regions]
            edge = tap_response_edge(actual, joint, step, B5_TAP_EXTRA_TICKS)
            edge_floor, edge_high, edge_offset, edge_upright = placement_geometry(
                controller, edge, spec, hover=action is None)
            if not edge_upright or edge_floor < (min(low, B5_HOVER_GAP_M[0]) if action is None else B5_RELEASE_MIN_HEIGHT_M):
                continue
            if action is not None and (edge_high > B5_HOVER_GAP_M[1] or edge_offset > B5_RELEASE_RADIUS_M):
                continue
            if action is not None and edge_high >= high:
                continue
            # A lagging goal can start above hover (R37). During descent
            # allow it to return toward the band while bounding the whole base.
            held_floor, held_high, held_offset, held_upright = placement_geometry(
                controller, held, spec, hover=action is None)
            goal_floor, goal_high, goal_offset, goal_upright = placement_geometry(
                controller, goal, spec, hover=action is None)
            floor_limit = min(low, B5_HOVER_GAP_M[0]) if action is None else B5_RELEASE_MIN_HEIGHT_M
            if not (held_upright and goal_upright) or min(held_floor, goal_floor) < floor_limit:
                continue
            if action is not None and (goal_high > max(B5_HOVER_GAP_M[1], held_high)
                                       or max(held_offset, goal_offset) > B5_RELEASE_RADIUS_M):
                continue
            poses = (actual, held, goal, edge)
            lower = {j: min(p[j] for p in poses) for j in JOINTS}
            upper = {j: max(p[j] for p in poses) for j in JOINTS}
            if placement_span_covered(holds, lower, upper):
                # Dispatch and later feedback may ask about a subset. Preserve
                # the proved box instead of depending on a second grid partition.
                best = (score, goal, [(actual, {'certified_span': [lower, upper]}, goal), *holds])
    return best[1:] if best is not None else None


def trim_pickup_hover(controller, spec, actual, cycle, set_hold):
    """Spend a few feedback cycles reducing XYZ error inside the checked approach endpoint."""
    anchor, certificate = spec['anchor'], spec['certificate']
    board = np.asarray(spec['board_from_base'])
    tip, target = np.asarray(spec['tip']), np.asarray(spec['target_board_m'])

    def error(raw):
        wrist = controller.ik.pose(controller.arm.normalized_positions(raw))
        return (board @ wrist @ tip)[:3] - target

    def covered(*poses):
        return descent_box_covers(anchor, certificate, *poses)

    held = controller.raw(controller.goal)
    initial = error(actual)
    delta = initial
    taps = 0
    stalled = False
    for _ in range(PICKUP_HOVER_TRIM_TAPS):
        distance = np.linalg.norm(delta)
        if distance <= PICKUP_HOVER_TRIM_M or not covered(actual, held):
            break
        best, best_joint, best_score = None, None, distance
        for joint in ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex'):
            lo, hi = controller.arm.recovery.bounds[joint]
            for step in range(-ARM_TAP_TICKS, ARM_TAP_TICKS + 1):
                if step == 0 or (stalled and abs(step) != 1):
                    continue
                goal = held | {joint: held[joint] + step}
                edge = tap_response_edge(actual, joint, step)
                if stalled:
                    edge = pickup_response_edge(actual, held, joint, step)
                    if np.linalg.norm(error(goal)) >= distance:
                        continue
                if not (lo <= goal[joint] <= hi and lo <= edge[joint] <= hi):
                    continue
                if not covered(actual, held, goal, edge):
                    continue
                predicted = actual | {joint: actual[joint] + step}
                score = np.linalg.norm(error(predicted))
                if score < best_score:
                    best, best_joint, best_score = goal, joint, score
        if best is None:
            break
        # A re-read before dispatch must remain in the old powered hold. Only
        # publish the new goal after the serial owner has successfully written it.
        set_hold((anchor, certificate, held))
        try:
            with checked_path(controller, covered):
                send_raw(controller, best, actual)
        except (placement_guards.ExpiredTapFeedback, ChangedTapPose):
            # Nothing was written. Count stale attempts in the same short
            # budget so optional alignment cannot spin on repeated refreshes.
            actual, _ = cycle()
            delta = error(actual)
            continue
        taps += 1
        held = best
        set_hold((anchor, certificate, held))
        before = actual
        actual, _ = cycle()
        delta = error(actual)
        stalled = actual[best_joint] == before[best_joint]
        if not stalled and np.linalg.norm(delta) >= distance:
            break
    controller.emit('pickup_hover_trim', taps=taps, raw=actual, held=held,
                    start_error_mm=(1000*initial).tolist(), end_error_mm=(1000*delta).tolist())
    return actual


def grasp_pose_error(controller, raw, local, targets):
    pose = controller.ik.pose(controller.arm.normalized_positions(raw))
    return float(np.linalg.norm(local @ pose[:3, :3].T + pose[:3, 3] - targets, axis=1).max())


def grasp_errors(controller, first, local, targets, *, spatial):
    """Bound the rigid grasp displacement over a measured-to-latched joint box."""
    @lru_cache(maxsize=2048)
    def arm_error(ticks):
        return grasp_pose_error(controller, first | dict(zip(ARM, ticks, strict=True)), local, targets)

    def pose_error(raw):
        return arm_error(tuple(raw[j] for j in ARM))

    if spatial:
        from manipulation.calibration import mapping_arrays
        per_tick = np.abs(mapping_arrays(controller.ik.profile)[0]) * (2 * np.pi / 4095)
        lengths = [np.linalg.norm(j['origin'][:3, 3]) for j in controller.ik.robot.joints[1:]]
        radii = np.cumsum(lengths[::-1])[::-1] + np.linalg.norm(local, axis=1).max()

    def settling_corners(measured, held):
        corners = product(*(sorted({measured[j], held[j]}) for j in ARM))
        return max(pose_error(measured | dict(zip(ARM, c, strict=True))) for c in corners)

    def settling_error(measured, held):
        # A revolute axis's second angular derivative bounds the interpolation
        # error between corners. Include it when certifying the ACT handoff.
        span = np.array([held[j] - measured[j] for j in ARM]) * per_tick
        return settling_corners(measured, held) + radii @ (span ** 2) / 8

    return pose_error, settling_corners, settling_error


def pickup_height_shortfall_mm(z_error_m):
    # Compare in board millimetres. Nominally level pan taps can differ by
    # nanometres in calibrated FK, well below the encoder's resolution.
    return round(max(0., -1000 * z_error_m), 3)


def trim_grasp_rank(controller, actual, cycle, hold, tip, target, axis, screen_span=None):
    """Trim rank at the open grasp, including one-tick nudges for a delayed response."""
    def tip_error(raw):
        wrist = controller.ik.pose(controller.arm.normalized_positions(raw))
        return wrist[:3, :3] @ tip + wrist[:3, 3] - target

    def rank_error(raw):
        return float(axis @ tip_error(raw))

    def options(raw, held, stalled=False):
        offset = tip_error(raw)
        error = abs(axis @ offset)
        candidates = []
        for joint in ('shoulder_pan', 'shoulder_lift', 'wrist_flex'):
            lo, hi = controller.arm.recovery.bounds[joint]
            for step in range(-ARM_TAP_TICKS, ARM_TAP_TICKS + 1):
                goal = held | {joint: held[joint] + step}
                if stalled:
                    if abs(step) != 1:
                        continue
                    settled = tip_error(goal)
                    if (abs(axis @ settled) >= error
                            or pickup_height_shortfall_mm(settled[2]) > pickup_height_shortfall_mm(offset[2])):
                        continue
                predicted = raw | {joint: raw[joint] + step}
                predicted_offset = tip_error(predicted)
                residual = abs(axis @ predicted_offset)
                # Board registration is level. An optional rank tap must not
                # increase the fingertip's shortfall below the pickup height.
                if residual >= error or pickup_height_shortfall_mm(predicted_offset[2]) > pickup_height_shortfall_mm(offset[2]):
                    continue
                edge = pickup_response_edge(raw, held, joint, step)
                if lo <= goal[joint] <= hi and lo <= edge[joint] <= hi:
                    candidates.append((residual, abs(step), joint, goal, predicted, edge))
        for _, _, joint, goal, predicted, edge in sorted(candidates, key=lambda c: c[:3]):
            # The shaft can move or remain stationary. Its new hold must
            # qualify for ACT under either response. The whole overshoot is
            # collision screened below and we recheck the measured handoff.
            poses = raw, held, goal, predicted
            low, high = ({j: f(p[j] for p in poses) for j in JOINTS} for f in (min, max))
            if hold.in_range(low, high):
                yield joint, goal, predicted, edge

    initial = rank_error(actual)
    taps = 0
    screened = False
    stalled = False
    improvements = 0
    for _ in range(PICKUP_HOVER_TRIM_TAPS):
        held = controller.raw(controller.goal)
        if not hold.contains(actual, held):
            break
        for joint, goal, predicted, edge in options(actual, held, stalled):
            poses = [actual, held, goal, edge]
            if not hold.clearance(*poses) and not screened and screen_span is not None:
                # Cover the second likely correction in the same optional
                # query. Rescore against fresh feedback before writing.
                screened = True
                second = next(options(predicted, goal), None)
                span_poses = poses + ([predicted, second[1], second[3]] if second else [])
                screen_span(actual, held, span_poses, poses)
            if hold.clearance(*poses):
                break
        else:
            break
        before = actual
        actual, _ = cycle()
        if controller.raw(controller.goal) != held:
            raise JogFallback('Latched goals changed during pickup rank correction')
        if actual != before:
            stalled = False
            continue
        try:
            # Reuse the proven span so dispatch does not repeat the geometry
            # calculation after its freshness check.
            span = [{j: bound(p[j] for p in poses) for j in JOINTS} for bound in (min, max)]
            with checked_path(controller, lambda *p: descent_box_covers(held, {'certified_span': span}, *p)):
                send_raw(controller, goal, actual)
        except (placement_guards.ExpiredTapFeedback, ChangedTapPose):
            actual, _ = cycle()
            break
        taps += 1
        hold.goal = goal.copy()
        actual, _ = cycle()
        stalled = actual[joint] == before[joint]
        if stalled:
            continue
        improvements += 1
        if improvements >= 2 or abs(rank_error(actual)) >= abs(rank_error(before)):
            break
    controller.emit('pickup_rank_trim', taps=taps, before_mm=1000 * initial,
                    after_mm=1000 * rank_error(actual), raw=actual, held=controller.raw(controller.goal))
    return actual


class GraspHold:
    """The latched arm goal and the measured grasp volume shared by descent and close."""

    def __init__(self, goal, in_range, clearance):
        self.goal = goal.copy()
        self.in_range = in_range
        self.clearance = clearance
        self.closing = False

    def contains(self, *poses):
        low, high = ({j: bound(p[j] for p in poses) for j in JOINTS} for bound in (min, max))
        return self.clearance(low, high) and self.in_range(low, high)

    def check(self, actual, held, *, contains=None):
        if (any(held[j] != self.goal[j] for j in ARM)
                or not self.closing and held['gripper'] != self.goal['gripper']
                or not (contains or self.contains)(actual, held)):
            raise JoggerHandoff('Pickup left the checked grasp hold')

    def begin_close(self, plan, actual, held, opening):
        self.check(actual, held)
        start = plan['start']
        goals = plan['goals']
        centers, rows = plan.get('clamp_centers', ()), plan.get('clamp_rows', ())
        if (not goals or plan.get('held_start') != held or len(centers) != len(goals) + 1
                or len(rows) != len(centers)
                or any(not isinstance(cert, dict) or not cert.get('path_rows_m')
                       or any(len(row) != 1 + len(JOINTS) or not np.isfinite(row).all() or min(row[1:]) < 0
                              for row in cert['path_rows_m']) for cert in rows)):
            raise JoggerHandoff('Missing clearance for the latched arm and jaw stroke')
        if opening is None:
            opening = (start['gripper'] - TRACK_TICKS, start['gripper'] + TRACK_TICKS)
        if not all(opening[0] <= p['gripper'] <= opening[1] for p in (start, actual, held)):
            raise JoggerHandoff('Jaw left the screened opening before clamp')
        previous = start
        for goal in goals:
            if (set(goal) != set(JOINTS) or any(type(v) is not int for v in goal.values())
                    or any(goal[j] != start[j] for j in ARM)
                    or not 0 <= previous['gripper'] - goal['gripper'] <= JAW_TAP_TICKS):
                raise JoggerHandoff('Clamp plan must contain only checked closing taps')
            previous = goal

        def clearance(*poses):
            return any(descent_box_covers(c, r, *poses) for c, r in zip(centers, rows, strict=True))

        self.clearance = clearance
        self.closing = True
        self.check(actual, held)

    def recover_close(self, controller, miss, cycle, *, seated=False, before_close=False):
        """Reread a closing jaw in its checked stroke and relatch a qualified grasp."""
        held = miss.goal
        if ((not self.closing and not before_close) or controller.raw(controller.goal) != held
                or (seated or before_close) and self.goal != held):
            raise miss

        def clamp_hold(*poses):
            return poses[-1] == held and self.clearance(*poses)

        if before_close and hasattr(self.clearance, 'recover'):
            clamp_hold.recover = self.clearance.recover

        controller.emit('clamp_pose_reread', raw=miss.measured, goal=held)
        waiting = False
        while True:
            actual, _ = cycle(return_check=clamp_hold)
            self.check(actual, controller.raw(controller.goal), contains=clamp_hold)
            if self.contains(actual, held):
                return actual
            # Relieve arm lag toward the seated pose, retaining jaw and elbow effort.
            # The entire tap including overshoot must clear the clamp geometry.
            # With the grip confirmed, several small relatches can be needed.
            # Each narrows the measured-to-goal box on a stationary shaft.
            seated_target = held | {j: actual[j] for j in ARM if j != 'elbow_flex'}
            can_rejoin = (seated or before_close) and self.contains(actual, seated_target)
            for size, joint in product(range(1, ARM_TAP_TICKS + 1), ARM):
                lag = actual[joint] - held[joint]
                if joint == 'elbow_flex' or abs(lag) < size:
                    continue
                step = size if lag > 0 else -size
                target = held | {joint: held[joint] + step}
                edge = pickup_response_edge(actual, held, joint, step)
                lo, hi = controller.arm.recovery.bounds[joint]
                if (lo <= edge[joint] <= hi and self.clearance(actual, held, target, edge)
                        and (self.contains(actual, target) or can_rejoin and self.contains(actual, seated_target, edge))):
                    break
            else:
                if seated or before_close:
                    if not waiting:
                        controller.emit('seated_grasp_wait', raw=actual, goal=held)
                        print('Holding the pickup pose until a return tap clears. S stops.', flush=True)
                    waiting = True
                    continue
                raise JoggerHandoff('No checked clamp correction can restore the grasp hold')
            waiting = False
            span = [{j: bound(p[j] for p in (actual, held, target, edge)) for j in JOINTS} for bound in (min, max)]
            try:
                fresh_tap(controller, target, actual, lambda: cycle(return_check=clamp_hold),
                          contains=lambda *p: descent_box_covers(held, {'certified_span': span}, *p))
            except RecheckTap:
                continue
            controller.emit('clamp_pose_corrected', raw=actual, previous=held, target=target)
            held = self.goal = target.copy()

    def prepare_lift(self, controller, cycle):
        while True:
            try:
                actual, _ = cycle()
                return self._relatch_for_lift(controller, actual, cycle)
            except placement_guards.CheckedPathDeparture as miss:
                self.recover_close(controller, miss, cycle, seated=True)

    def _relatch_for_lift(self, controller, actual, cycle):
        """Relatch the seated grasp in certified taps, retaining elbow effort and jaw load."""
        origin = actual.copy()
        held = controller.raw(controller.goal)
        self.check(actual, held)
        if not self.closing:
            raise JoggerHandoff('Test lift requires a checked closed grasp')
        for joint in ARM:
            if joint == 'elbow_flex':
                continue
            while held[joint] != origin[joint]:
                remaining = origin[joint] - held[joint]
                lag = actual[joint] - held[joint]
                if remaining * lag <= 0:
                    break
                step = (1 if lag > 0 else -1) * min(abs(lag), abs(remaining), ARM_TAP_TICKS)
                for size in range(abs(step), 0, -1):
                    delta = size if step > 0 else -size
                    target = held | {joint: held[joint] + delta}
                    edge = pickup_response_edge(actual, held, joint, delta)
                    lo, hi = controller.arm.recovery.bounds[joint]
                    if (lo <= edge[joint] <= hi and self.contains(actual, held, target)
                            and self.clearance(actual, held, target, edge)):
                        break
                else:
                    break  # The lift planner screens the residual with the actual latched goals.
                try:
                    fresh_tap(controller, target, actual, cycle, contains=self.contains)
                except RecheckTap as refresh:
                    actual = refresh.actual
                    self.check(actual, held)
                    continue
                self.goal = target.copy()
                actual, _ = cycle()
                held = controller.raw(controller.goal)
                self.check(actual, held)
                if held != target:
                    raise JoggerHandoff('Latched goals changed while preparing the test lift')
        return actual


def lift_from_grasp(controller, plan, actual, cycle, screen_lift):
    shoulder = 'shoulder_lift'
    regions = list(plan['lift_regions'])
    start, held = plan['start'], plan['held_start']
    endpoint = plan['goals'][-1][shoulder]
    if endpoint == start[shoulder] or any(
            goal[j] != start[j] for goal in plan['goals'] for j in JOINTS if j != shoulder):
        raise JoggerHandoff('Expected a shoulder-only test lift')
    direction = 1 if endpoint > start[shoulder] else -1
    low, high = sorted((start[shoulder], endpoint + direction * (ARM_TAP_TICKS + 1)))
    low, high = min(low, held[shoulder]), max(high, held[shoulder])

    nominal_low, nominal_high = low, high
    target_rise = plan.get('target_rise_m')
    if target_rise is not None:
        if target_rise != TEST_LIFT_RISE_M:
            raise JoggerHandoff('Expected the registered 4 mm test lift')
        # Compensate only on the rising side. Each new motor goal, including
        # catch-up and overshoot, still needs a loaded clearance certificate.
        bounds = controller.arm.recovery.bounds[shoulder]
        if direction < 0:
            low = bounds[0]
        else:
            high = bounds[1]

    def region_for(*poses):
        if not all(low <= p[shoulder] <= high for p in poses):
            return None
        extended = any(not nominal_low <= p[shoulder] <= nominal_high for p in poses)
        return next(((a, c) for a, c in reversed(regions)
                     if (not extended or 'certified_span' in c) and descent_box_covers(a, c, *poses)), None)

    def contains(*poses):
        return region_for(*poses) is not None

    def extend(measured, latched, *extra):
        poses = (measured, latched, *extra)
        if not all(low <= p[shoulder] <= high for p in poses):
            return False
        # Keep the existing registered lift corridor. Recheck obstacle
        # clearance inside it with the original measured grasp attachment.
        if not any(isinstance(c, dict) and 'path_rows_m' in c and travel_radius_covers(a, c, *poses)
                   for a, c in plan['lift_regions']):
            return False
        span = [{j: bound(p[j] for p in poses) for j in JOINTS} for bound in (min, max)]
        region = screen_lift(measured, latched, span=span)
        if region is None or not descent_box_covers(*region, *poses):
            return False
        regions.append((measured, {'certified_span': span}))
        return True

    pending = ()

    def recover(previous, measured, latched, *history):
        return contains(latched) and extend(measured, latched, previous, *history, *pending)
    contains.recover = recover

    def choose_tap(measured, step):
        target = held | {shoulder: held[shoulder] + step}
        edge = pickup_response_edge(measured, held, shoulder, step)
        if contains(measured, held, target, edge):
            return measured, target
        controller.emit('automatic_test_lift_tap_recheck', raw=measured, goal=held, unsent=target)
        measured, _ = cycle()
        checked_taps = set()
        while True:
            if controller.raw(controller.goal) != held:
                raise JoggerHandoff('Latched goals changed during test-lift recheck')
            for size in range(abs(step), 0, -1):
                delta = direction * size
                target = held | {shoulder: held[shoulder] + delta}
                edge = pickup_response_edge(measured, held, shoulder, delta)
                if contains(measured, held, target, edge):
                    controller.emit('automatic_test_lift_tap_cleared', raw=measured, goal=held, target=target, edge=edge)
                    return measured, target
                key = tuple(measured[j] for j in JOINTS), delta
                if key not in checked_taps:
                    checked_taps.add(key)
                    extend(measured, held, target, edge)
                    # Feedback may change during planning. Reconsider all sizes
                    # from a fresh read without repeating a rejected query.
                    measured, _ = cycle()
                    break
            else:
                raise JoggerHandoff('No forward shoulder tap has verified loaded clearance from the fresh encoders')

    def height(raw):
        wrist = controller.ik.pose(controller.arm.normalized_positions(raw))
        return float((np.asarray(plan['board_from_base']) @ wrist @ plan['tip'])[2])

    initial_z = height(start)
    checked = set()
    last_compensation_at = None
    with checked_path(controller, contains):
        while True:
            if controller.raw(controller.goal) != held:
                raise JoggerHandoff('Latched goals changed during the test lift')
            if not contains(actual, held):
                actual, _ = cycle()
                if controller.raw(controller.goal) != held or not contains(actual, held):
                    raise JoggerHandoff('Fresh grasp readings lack clearance for the latched lift stroke')
            rise = height(actual) - initial_z
            step = direction * min(ARM_TAP_TICKS, max(0, direction * (endpoint - held[shoulder])))
            if target_rise is not None and rise >= target_rise:
                step = 0
            compensating = target_rise is not None and not step and rise < target_rise
            if compensating:
                # Resample a moving shaft. A stationary shaft can need several
                # goal increments before it takes up their combined travel.
                before = actual
                actual, _ = cycle()
                if controller.raw(controller.goal) != held:
                    raise JoggerHandoff('Latched goals changed during test-lift compensation')
                rise = height(actual) - initial_z
                if rise >= target_rise or direction * (actual[shoulder] - before[shoulder]) > 0:
                    continue
                allowance = ARM_TAP_TICKS
                if last_compensation_at is not None:
                    progress = direction * (actual[shoulder] - last_compensation_at)
                    allowance = min(allowance, max(1, progress))
                for size in range(1, allowance + 1):
                    step = direction * size
                    if height(actual | {shoulder: actual[shoulder] + step}) - initial_z >= target_rise:
                        break
            if step:
                scored_at = actual
                actual, target = choose_tap(actual, step)
                if compensating and actual != scored_at:
                    continue
                try:
                    fresh_tap(controller, target, actual, cycle)
                except RecheckTap as refresh:
                    actual = refresh.actual
                    continue
                edge = pickup_response_edge(actual, held, shoulder, target[shoulder] - held[shoulder])
                pending = (actual.copy(), held.copy(), target.copy(), edge)
                if compensating:
                    last_compensation_at = actual[shoulder]
                    controller.emit('automatic_test_lift_compensation', raw=actual, target=target, rise_mm=1000 * rise)
                held = target
            elif rise > 0 and tuple(actual[j] for j in JOINTS) not in checked:
                # Independently verify board separation across the live hold.
                screened_pose = actual.copy()
                checked.add(tuple(actual[j] for j in JOINTS))
                exit_region = screen_lift(actual, held)
                actual, _ = cycle()
                if (controller.raw(controller.goal) == held and contains(actual, held) and exit_region is not None
                        and descent_box_covers(*exit_region, actual, held)):
                    rise = height(actual) - initial_z
                    if rise > 0 and (target_rise is None or rise >= target_rise):
                        controller.emit('automatic_test_lift_height', raw=actual, goal=held, rise_mm=1000 * rise)
                        return actual, (*exit_region, held)
                if actual == screened_pose and actual[shoulder] == held[shoulder]:
                    raise JoggerHandoff(f'Test lift measured {1000 * rise:.2f} mm of pad rise without verified board separation')
                continue
            actual, _ = cycle()


def descend_to_range(controller, result, actual, cycle, *, sweep_travel=False, screen_correction=None,
                     on_grasp_hold=None):
    """Pause checked descent taps when the measured and held poses reach grasp range."""
    spec = result['descent_range']
    jaw_ticks = spec.get('jaw_ticks', TRACK_TICKS)
    if jaw_ticks not in (TRACK_TICKS, OPENING_TRACK_TICKS):
        raise JogFallback('Invalid jaw tracking envelope for the checked descent')
    first, goals, rows = result['start'], result['goals'], spec['clearance_rows']
    if not goals or len(goals) != len(rows):
        raise JogFallback('Descent is missing its checked waypoints')
    local = np.asarray(spec['local_points'])
    targets = np.asarray(spec['base_targets'])
    if (local.ndim != 2 or not len(local) or local.shape != targets.shape or local.shape[1] != 3
            or not np.isfinite(local).all() or not np.isfinite(targets).all()
            # Archived descent plans recorded a separate 2 mm preferred target.
            or spec['tolerance_m'] not in (.002, D4_GRASP_ACCEPT_M)
            or spec.get('acceptance_m', D4_GRASP_ACCEPT_M) != D4_GRASP_ACCEPT_M):
        raise JogFallback('Invalid d4 grasp range')
    metric = bool(sweep_travel and rows and isinstance(rows[0], dict))
    if max(abs(actual[j] - first[j]) for j in JOINTS) > 1 and not (
            metric and descent_box_covers(goals[0], rows[0], first, actual, controller.raw(controller.goal))):
        raise JogFallback('Descent start is outside its checked entry clearance')
    if any(isinstance(c, dict) != metric or metric and not c.get('path_rows_m') for c in rows):
        raise JogFallback('Inconsistent pickup clearance certificates')
    previous = first
    for goal, certificate in zip(goals, rows, strict=True):
        changes = [j for j in JOINTS if goal[j] != previous[j]]
        if (len(changes) != 1 or changes[0] not in ARM or abs(goal[changes[0]] - previous[changes[0]]) > ARM_TAP_TICKS
                or any(len(row) != 1 + len(JOINTS) or not np.isfinite(row).all() or min(row[1:]) < 0
                       for row in clearance_rows(certificate))):
            raise JogFallback('Invalid descent edge or clearance calculation')
        previous = goal

    anchors = list(goals)
    certificates = list(rows)
    screened = set()
    correction_boxes = []

    def region_indices():
        return reversed(range(len(anchors) + len(correction_boxes)))

    def covered(i, *poses):
        if not metric and i >= len(goals) and not descent_box_covers(goals[-1], (), *poses, jaw_ticks=jaw_ticks):
            return False
        if i >= len(anchors):
            low, high = correction_boxes[i - len(anchors)]
            return all(low[j] <= p[j] <= high[j] for p in poses for j in JOINTS)
        return descent_box_covers(anchors[i], certificates[i], *poses, jaw_ticks=jaw_ticks)

    def refresh_regions(measured, held, repeat_joint=None):
        key = tuple(measured[j] for j in JOINTS), tuple(held[j] for j in JOINTS), repeat_joint
        if (screen_correction is None or key in screened
                or not metric and not descent_box_covers(goals[-1], (), measured, held, jaw_ticks=jaw_ticks)):
            return False
        screened.add(key)
        options = {'repeat_joint': repeat_joint} if repeat_joint else {}
        with checked_path(controller, contains if metric else None):
            plan = screen_correction(measured, held, len(screened), **options)
        for anchor, certificate in zip(plan['anchors'], plan['rows'], strict=True):
            if (set(anchor) != set(JOINTS) or any(type(v) is not int for v in anchor.values())
                    or any(len(row) != 1+len(JOINTS) or not np.isfinite(row).all() or min(row[1:]) < 0
                           for row in clearance_rows(certificate))):
                raise JogFallback('Invalid measured correction region')
            anchors.append(anchor)
            certificates.append(certificate)
        for low, high in plan.get('correction_boxes', ()):
            if (set(low) != set(JOINTS) or set(high) != set(JOINTS)
                    or any(type(low[j]) is not int or type(high[j]) is not int
                           or not low[j] <= min(measured[j], held[j]) <= max(measured[j], held[j]) <= high[j]
                           for j in JOINTS)):
                raise JogFallback('Invalid subdivided grasp correction bounds')
            correction_boxes.append((low, high))
        return True

    def split_correction(joint, poses):
        # Cover the full feedback-to-command box, including mixed joint lag.
        # Both halves contain the cut plane, so there is no unchecked gap.
        low = {j: min(p[j] for p in poses) for j in JOINTS}
        high = {j: max(p[j] for p in poses) for j in JOINTS}
        middle = (low[joint] + high[joint]) // 2
        halves = ((low, high | {joint: middle}), (low | {joint: middle}, high))
        if all(any(covered(i, a, b) for i in region_indices()) for a, b in halves):
            return low, high
        return None

    def contains(*poses):
        if any(covered(i, *poses) for i in region_indices()):
            return True
        return any(split_correction(j, poses) is not None for j in ARM)

    pending_edge = ()
    if metric and screen_correction is not None:
        def recover_pickup(previous, measured, held, *history):
            poses = previous, measured, held, *history, *pending_edge
            if not contains(held) or not any(travel_radius_covers(a, c, *poses)
                                             for a, c in zip(anchors, certificates, strict=True)):
                return False
            span = [{j: bound(p[j] for p in poses) for j in JOINTS} for bound in (min, max)]
            key = ('recover', tuple(tuple(p[j] for j in JOINTS) for p in span))
            if key in screened:
                return False
            screened.add(key)
            plan = screen_correction(measured, held, len(screened), span=span)
            if plan is None or plan.get('correction_boxes') != [span]:
                return False
            correction_boxes.append(span)
            return contains(*poses)

        contains.recover = recover_pickup

    # The same clearance proof owns every send, camera hold and subsequent read.
    if metric:
        read_cycle = cycle
        def cycle():
            nonlocal pending_edge
            with checked_path(controller, contains):
                reading = read_cycle()
            pending_edge = ()
            return reading

    def write(goal):
        nonlocal pending_edge
        before_goal = controller.raw(controller.goal).copy()
        with checked_path(controller, contains if metric else None):
            fresh_tap(controller, goal, actual, cycle)
        pending_edge = (actual.copy(), before_goal, goal.copy())

    def handoff(reason):
        print(f'{reason}. Holding the current pose for the local jogger.', flush=True)
        raise JoggerHandoff(reason)

    def tap(joint, goal, index):
        nonlocal actual
        if metric:
            held = controller.raw(controller.goal)
            step = goal[joint] - held[joint]
            direction = 1 if step > 0 else -1
            while True:
                choices = []
                for n in range(1, abs(step) + 1):
                    delta = direction * n
                    proposed = held | {joint: held[joint] + delta}
                    response = actual | {joint: actual[joint] + delta}
                    edge = pickup_response_edge(actual, held, joint, delta)
                    if contains(actual, held, proposed, edge):
                        choices.append((pose_error(response), pose_error(proposed), -n, proposed))
                if choices:
                    chosen = min(choices)[-1]
                    before = actual
                    try:
                        write(chosen)
                    except RecheckTap as refresh:
                        actual = refresh.actual
                        continue
                    actual, _ = cycle()
                    if not contains(before, held, chosen, actual):
                        raise JogFallback('Pickup feedback left the checked tap')
                    return
                # Near the piece, a route-wide displacement estimate can be
                # inconclusive. Ask the same collision model about this span.
                edge = pickup_response_edge(actual, held, joint, step)
                poses = (actual, held, goal, edge)
                key = ('tap', tuple(tuple(p[j] for j in JOINTS) for p in poses))
                if screen_correction is not None and key not in screened:
                    screened.add(key)
                    span = [{j: bound(p[j] for p in poses) for j in JOINTS} for bound in (min, max)]
                    with checked_path(controller, contains):
                        plan = screen_correction(actual, held, len(screened), span=span)
                    if plan is not None and plan.get('correction_boxes') == [span]:
                        correction_boxes.append(span)
                    actual, _ = cycle()
                    continue
                if actual == held:
                    handoff('Pickup tap and accumulated motor goal lack shared board and piece clearance')
                actual, _ = cycle()
        limits = {'shoulder_lift': controller.shoulder_lift_tracking_ticks,
                  'elbow_flex': controller.elbow_tracking_ticks}
        limit = limits.get(joint, APPROACH_TRIM_TICKS)
        limit = APPROACH_TRIM_TICKS if limit is None else limit
        until = time.monotonic() + .9
        while True:
            needs_region = sweep_travel and any(abs(goal[j] - actual[j]) > APPROACH_TRIM_TICKS for j in limits)
            if needs_region and (joint in limits or abs(goal[joint] - actual[joint]) <= limit):
                held = controller.raw(controller.goal)
                edge = tap_response_edge(actual, joint, goal[joint] - held[joint])
                boxes = [i for i in range(index, -1, -1) if covered(i, actual, held, goal, edge)]
                if boxes:
                    before = actual
                    with sweep_tracking(controller):
                        fresh_tap(controller, goal, actual, cycle)
                        actual, _ = cycle()
                    if not any(covered(i, before, held, goal, actual) for i in boxes):
                        raise JogFallback('Descent feedback left the clearance for the catch-up tap')
                    return
            elif not needs_region and abs(goal[joint] - actual[joint]) <= limit:
                break
            if time.monotonic() >= until and (not sweep_travel or actual == controller.raw(controller.goal)):
                handoff('Next descent tap exceeds the motor tracking limit')
            actual, _ = cycle()
        fresh_tap(controller, goal, actual, cycle)
        actual, _ = cycle()

    pose_error, settling_corners, settling_error = grasp_errors(controller, first, local, targets, spatial=metric)

    def height_shortfall(raw):
        wrist = controller.ik.pose(controller.arm.normalized_positions(raw))
        height = (wrist[:3, :3] @ local[0] + wrist[:3, 3])[2]
        return pickup_height_shortfall_mm(height - targets[0, 2])

    def in_grasp_range(measured, held):
        if metric:
            return settling_error(measured, held) <= D4_GRASP_ACCEPT_M
        return (pose_error(measured) <= D4_GRASP_ACCEPT_M
                and all(abs(measured[j] - held[j]) <= TRACK_TICKS for j in ARM))

    def report_grasp_range():
        controller.emit('automatic_grasp_range_reached', raw=actual, pose_error_mm=1000 * pose_error(actual),
                        tolerance_mm=1000 * D4_GRASP_ACCEPT_M)

    optional_screen_used = False

    def screen_rank(measured, held, proposed, first_tap):
        nonlocal optional_screen_used
        if optional_screen_used:
            return
        optional_screen_used = True
        def span(poses):
            return [{j: bound(p[j] for p in poses) for j in JOINTS} for bound in (min, max)]
        spans = [span(proposed)]
        if first_tap != proposed:
            spans.append(span(first_tap))
        with checked_path(controller, contains):
            proof = screen_correction(measured, held, 'rank', rank_spans=spans)
        if proof and any(proof.get('correction_boxes') == [box] for box in spans):
            correction_boxes.extend(proof['correction_boxes'])

    rank_trim_done = False

    def confirmed_in_range(box=None):
        nonlocal actual, rank_trim_done
        held = controller.raw(controller.goal)
        if not (pose_error(held) <= D4_GRASP_ACCEPT_M):
            return False
        for sample in range(3):
            if sample:
                actual, _ = cycle()
            if (controller.raw(controller.goal) != held
                    or not metric and box is not None and not covered(box, actual, held)):
                raise JogFallback('Grasp pause left the checked hold')
            if not in_grasp_range(actual, held) or metric and not contains(actual, held):
                return False
            if sample == 0:
                controller.emit('automatic_grasp_range_pause', raw=actual, goal=held, pose_error_mm=1000 * pose_error(actual))
        if metric and on_grasp_hold is not None:
            hold = GraspHold(held, in_grasp_range, contains)
            if 'rank_axis_base' in spec and not rank_trim_done:
                rank_trim_done = True
                actual = trim_grasp_rank(controller, actual, cycle, hold, local[0], targets[0],
                                         np.asarray(spec['rank_axis_base']), screen_rank if screen_correction else None)
                if not hold.contains(actual, controller.raw(controller.goal)):
                    return False
            on_grasp_hold(hold)
        report_grasp_range()
        return True

    if sweep_travel and in_grasp_range(actual, controller.raw(controller.goal)):
        held = controller.raw(controller.goal)
        box = next((i for i in region_indices() if covered(i, actual, held)), None)
        if box is not None and confirmed_in_range(box):
            return actual

    previous = first
    for index, waypoint in enumerate(goals):
        joint = next(j for j in ARM if waypoint[j] != previous[j])
        previous = waypoint
        while (held := controller.raw(controller.goal))[joint] != waypoint[joint]:
            delta = max(-ARM_TAP_TICKS, min(ARM_TAP_TICKS, waypoint[joint] - held[joint]))
            tap(joint, held | {joint: held[joint] + delta}, index)
            if confirmed_in_range():
                return actual

    # Keep the taught elbow and open jaw goals fixed. Use feedback to choose
    # a single arm tap, then observe its response before choosing another.
    adjustable = ('shoulder_pan', 'shoulder_lift', 'wrist_flex', 'wrist_roll')
    stationary_taps = {}
    attempted_taps = set()
    last_measured = None
    last_goal = controller.raw(controller.goal).copy()
    while True:
        actual, _ = cycle()
        held = controller.raw(controller.goal)
        if held != last_goal:
            raise JogFallback('Latched goal changed during grasp correction')
        if actual != last_measured:
            stationary_taps.clear()
        pose_key = tuple(actual[j] for j in JOINTS), tuple(held[j] for j in JOINTS)
        boxes = [i for i in region_indices() if covered(i, actual, held)]
        if not boxes:
            if refresh_regions(actual, held):
                continue  # Planning polled feedback. Select a tap from a fresh read.
            raise JogFallback('Descent endpoint left the checked path')
        measured_error = pose_error(actual)
        held_error = pose_error(held)
        at_target = measured_error <= D4_GRASP_ACCEPT_M
        if at_target and held_error <= D4_GRASP_ACCEPT_M:
            before_pause = actual
            if confirmed_in_range(boxes[0]):
                return actual
            if actual != before_pause:
                continue  # Confirmation sampled a new position. Rescore that pose.

        current_settling_error = settling_error(actual, held) if metric and at_target else None
        current_corners = settling_corners(actual, held) if metric and at_target else None
        best = None
        unscreened = None
        level_tap = None
        shortfall = height_shortfall(actual) if metric and at_target else None
        for joint in adjustable:
            lag = held[joint] - actual[joint]
            limit = (controller.shoulder_lift_tracking_ticks if joint == 'shoulder_lift'
                     else APPROACH_TRIM_TICKS)
            limit = APPROACH_TRIM_TICKS if limit is None else limit
            for delta in range(-ARM_TAP_TICKS, ARM_TAP_TICKS + 1):
                direction = 1 if delta > 0 else -1
                stalls = stationary_taps.get((joint, direction), 0)
                repeat = stalls > 0
                if (delta == 0 or (repeat and abs(delta) != 1) or (not metric and abs(lag + delta) > limit)
                        or (pose_key, joint, delta) in attempted_taps):
                    continue
                goal = held | {joint: held[joint] + delta}
                predicted = actual | {joint: actual[joint] + delta}
                finish_shortfall = None
                if at_target:
                    goal_error = pose_error(goal)
                    if metric:
                        # Accept a correction only if a moving shaft improves the
                        # settling path and a stationary shaft would be no worse.
                        moving = settling_error(predicted, goal)
                        # Compare stationary corners on equal terms. Adding
                        # an unmoved axis to a box increases its curvature
                        # bound even when its worst physical corner is identical.
                        stationary = settling_corners(actual, goal)
                        if (pose_error(predicted) > D4_GRASP_ACCEPT_M or moving >= current_settling_error
                                or stationary > current_corners):
                            continue
                        rank = (max(stationary, moving), moving, goal_error)
                        # Among taps that could finish this correction, keep
                        # a low pad from dipping farther below its target.
                        finishes = max(moving, settling_error(actual, goal)) <= D4_GRASP_ACCEPT_M
                        if finishes:
                            finish_shortfall = height_shortfall(predicted)
                        rank = (not finishes, finish_shortfall, *rank)
                    else:
                        if lag * delta >= 0 or abs(delta) > abs(lag) or pose_error(predicted) > D4_GRASP_ACCEPT_M:
                            continue
                        if abs(lag) <= TRACK_TICKS and (held_error <= D4_GRASP_ACCEPT_M or goal_error >= held_error):
                            continue
                        rank = (abs(lag + delta) - abs(lag), goal_error)
                else:
                    if (lag + delta) * delta <= 0:
                        continue
                    predicted_error = pose_error(predicted)
                    if predicted_error >= measured_error - .00001:
                        continue
                    goal_error = pose_error(goal)
                    rank = (predicted_error, goal_error)
                # With a stationary shaft, one more jog can improve the measured
                # pose even if catch-up moves the latched pose a little farther
                # from the target. Catch-up must still beat the current feedback.
                bounded_repeat = sweep_travel and repeat and not at_target and goal_error < measured_error
                if goal_error > D4_GRASP_ACCEPT_M and goal_error >= held_error and not bounded_repeat:
                    continue
                # Give a stationary axis a single-tick nudge. If it keeps
                # stalling, prefer another improving axis when one is covered.
                rank = (max(0, stalls - 1), not repeat, *rank)
                if best is not None and rank >= best[0]:
                    continue
                edge = (pickup_response_edge(actual, held, joint, delta) if metric
                        else tap_response_edge(actual, joint, delta))
                poses = (actual, held, goal, edge)
                box = next((i for i in boxes if covered(i, *poses)), None)
                split = split_correction(joint, poses) if box is None else None
                if box is not None or split is not None:
                    best = (rank, joint, delta, goal, box, split)
                else:
                    if (finish_shortfall is not None and finish_shortfall <= shortfall
                            and (level_tap is None or rank < level_tap[0])):
                        level_tap = rank, poses
                    if metric and abs(delta) == 1 and (unscreened is None or rank < unscreened[0]):
                        unscreened = rank, poses

        if (best and level_tap and level_tap[0] < best[0] and screen_correction and not optional_screen_used
                and height_shortfall(actual | {best[1]: actual[best[1]] + best[2]}) > shortfall):
            # Spend the existing optional trim screen on the level finishing
            # tap. Re-read feedback before using a new clearance certificate.
            screen_rank(actual, held, level_tap[1], level_tap[1])
            continue

        if best is None:
            # A lagging shaft may need extra clearance for full catch-up.
            if any(refresh_regions(actual, held, joint) for joint, _ in stationary_taps):
                continue
            if refresh_regions(actual, held):
                continue
            key = ('settle-span', pose_key)
            if unscreened is not None and screen_correction is not None and key not in screened:
                screened.add(key)
                poses = unscreened[1]
                span = [{j: bound(p[j] for p in poses) for j in JOINTS} for bound in (min, max)]
                with checked_path(controller, contains):
                    plan = screen_correction(actual, held, len(screened), span=span)
                if plan is not None and plan.get('correction_boxes') == [span]:
                    correction_boxes.append(span)
                continue  # Planning polled feedback. Rescore against fresh encoders.
            if not sweep_travel:
                handoff(f'No checked d4 correction (measured pose error {1000 * measured_error:.2f} mm)')
            controller.emit('automatic_grasp_wait', raw=actual, goal=held,
                            pose_error_mm=1000 * measured_error)
            print('Waiting for encoder movement at the checked pickup hold. J takes over. S stops.', flush=True)
            while True:
                feedback, _ = cycle()
                if controller.raw(controller.goal) != held:
                    raise JogFallback('Latched goal changed while waiting for grasp feedback')
                if feedback != actual:
                    break
            # Recheck the new reading, including its clearance, before any tap.
            if not (contains(actual, feedback, held) if metric else any(covered(i, actual, feedback, held) for i in boxes)):
                raise JogFallback('Grasp feedback left the checked hold')
            continue
        _, joint, delta, goal, box, split = best
        direction = 1 if delta > 0 else -1
        repeating = (joint, direction) in stationary_taps
        before = actual
        try:
            write(goal)
        except RecheckTap:
            continue  # The next cycle rescores the fresh pose.
        attempted_taps.add((pose_key, joint, delta))
        last_goal = goal.copy()
        stationary = True
        settled_in_range = pose_error(goal) <= D4_GRASP_ACCEPT_M
        for _sample in range(3):
            actual, _ = cycle()
            stationary = (stationary and actual[joint] == before[joint]
                          and all(abs(actual[j] - before[j]) <= 1 for j in JOINTS))
            settled_in_range = settled_in_range and controller.raw(controller.goal) == goal and in_grasp_range(actual, goal)
            if split is not None:
                low, high = split
                inside = all(low[j] <= actual[j] <= high[j] for j in JOINTS)
            else:
                inside = covered(box, before, held, goal, actual)
            if not inside and not (metric and contains(before, held, goal, actual)):
                raise JogFallback('Grasp correction feedback left the clearance checked for the tap')
        after_error = pose_error(actual)
        controller.emit('automatic_grasp_correction', joint=joint, delta_ticks=delta, raw=actual, goal=goal,
                        before_mm=1000 * measured_error, after_mm=1000 * after_error, repeated_tap=repeating)
        if settled_in_range and metric:
            if confirmed_in_range():
                return actual
            last_goal = controller.raw(controller.goal).copy()
        elif settled_in_range:
            report_grasp_range()
            return actual
        last_measured = actual.copy()
        if stationary and actual == before and not at_target:
            key = joint, direction
            stationary_taps[key] = stationary_taps.get(key, 0) + 1
        else:
            stationary_taps.clear()


def run(controller, video, output, trial, registration, hardware, profile, feedback, *, align_open_jaws=False,
        empty_sweep=None, coarse_joint_order=False, review_test_lift=False, settle_at_b8=False,
        aligned_pickup=False, act_close=None, d4_b5_move=False, act_place=None, side_camera=None, review_b5_wrist=False, release_head=None,
        placement_restart=None, after_withdraw=None, initial_hold=None, withdrawal_restart=None, contact=None):
    """Hold at confirmation points and allow manual takeover at a verified pause."""
    keys = controller.arm.operator
    next_poll = time.monotonic()
    phase = 'initialize'
    loaded_raw = None
    loaded_goal = opened_width = confirmed_width = None
    loaded_elbow = None
    lift_elbow_range = None
    lift_shoulder_range = None
    hover_hold = None
    pickup_hover_spec = None
    hover_jaw_ticks = TRACK_TICKS
    sized_window = None
    transit_hold = initial_hold
    travel_checkpoint = None
    placement_holds = []
    landing_rechecks = 0
    placement_span = None
    withdrawal_route = None
    withdrawal_open_limit = 0
    descent_plan = None
    grasp_hold = None
    handoff = False
    path_revision = 0
    lift_exit_regions = []

    def keep_grasp_hold(hold):
        nonlocal grasp_hold
        grasp_hold = hold

    def keep_pickup_hover(hold):
        nonlocal transit_hold, hover_hold
        transit_hold = hold
        hover_hold = None

    game_demo = 'game_total' in trial
    full_move = d4_b5_move or trial.get('square_transfer', False)
    profiled = trial.get('profiled_square_transfer', False)
    checked_move = full_move or profiled
    stall_corrections = set()
    sweep_square = None
    act_close_limit = None
    pickup_action = None

    def transit_hold_covers(*poses):
        anchor, certificate, held = transit_hold
        if descent_box_covers(anchor, certificate, held, *poses, jaw_ticks=APPROACH_TRIM_TICKS):
            return True
        return bool(travel_checkpoint and travel_checkpoint[0] is transit_hold
                    and travel_checkpoint[1] == 'test-lift'
                    and any(descent_box_covers(*region, held, *poses) for region in lift_exit_regions))

    def active_path():
        if grasp_hold is not None:
            return grasp_hold.contains
        if placement_holds:
            def contains(*poses):
                low, high = placement_span
                return placement_span_covered(placement_holds,
                    {j: min(low[j], *(p[j] for p in poses)) for j in JOINTS},
                    {j: max(high[j], *(p[j] for p in poses)) for j in JOINTS})
            def recover_placement(previous, measured, held, *history):
                nonlocal landing_rechecks
                if phase not in ('lower', 'open') or held != placement_holds[0][2]:
                    return False
                low, high, radius, upright = placement_geometry(controller, measured, spec, hover=not act_started)
                if (not upright or low < B5_RELEASE_MIN_HEIGHT_M or act_started and
                        (radius > B5_RELEASE_RADIUS_M or high > B5_HOVER_GAP_M[1])):
                    return False
                landing_rechecks += 1
                feedback_only = controller.path_contains
                def poll():
                    return feedback_cycle(return_check=feedback_only)
                fresh = plan_motion(context | dict(phase='lower', start=measured, held=held),
                                   output / f'lower-feedback-{landing_rechecks}', poll)
                if fresh.get('held_start') != held:
                    return False
                regions = [(a, r, held) for a, r in placement_regions(fresh)]
                poses = (*placement_span, previous, measured, held, *history)
                bounds = [{j: bound(p[j] for p in poses) for j in JOINTS} for bound in (min, max)]
                if not placement_span_covered(regions, *bounds):
                    return False
                placement_holds.extend(regions)
                return True

            if full_move and phase in ('lower', 'open'):
                contains.recover = recover_placement
            return contains
        if transit_hold is not None and isinstance(transit_hold[1], dict):
            anchor, certificate, latched = transit_hold
            checkpoint = travel_checkpoint and travel_checkpoint[0] is transit_hold
            lift_exit = checkpoint and travel_checkpoint[1] == 'test-lift'
            def contains(*poses):
                return transit_hold_covers(*poses)

            if checkpoint:
                def recover_travel_hold(previous, measured, held, *history):
                    nonlocal carry_checks
                    poses = measured, previous, held, *history
                    if held != latched:
                        return False
                    feedback_only = controller.path_contains
                    def poll():
                        return feedback_cycle(return_check=feedback_only)
                    if lift_exit:
                        carry_checks += 1
                        span = [{j: f(p[j] for p in poses) for j in JOINTS} for f in (min, max)]
                        fresh = plan_motion(context | dict(phase='test-lift-clearance', start=measured,
                                                held=held, span=span, lift_exit_origin=anchor),
                                            output / f'lift-exit-feedback-{carry_checks}', poll, optional_route=True)
                        region = fresh and fresh['region']
                    else:
                        if not travel_radius_covers(anchor, certificate, *poses):
                            return False
                        region = refine_carry(poses, scene=travel_checkpoint[1], poll=poll)
                    if region is None or not descent_box_covers(*region, *poses):
                        return False
                    if lift_exit:
                        lift_exit_regions.append(region)
                    else:
                        certificate.setdefault('travel_regions', []).append(region)
                    return contains(*poses)
                contains.recover = recover_travel_hold
            return contains
        path = getattr(controller, 'path_contains', None)
        if path is None and phase == 'lower' and placement_restart and placement_restart.get('entry_regions'):
            def contains(*poses):
                return any(descent_box_covers(anchor, rows, *poses, jaw_ticks=APPROACH_TRIM_TICKS)
                           for anchor, rows in placement_restart['entry_regions'])
            return contains
        return path

    def poll_stop():
        event = keys.event(0)
        if event in ('stop', 'input-closed'):
            raise InterruptedError('Stopped in the operator terminal')
        if event in ('setup_jog', 'already_flat'):
            raise TaskCheck('Operator requested manual handling')
        video.check()

    def feedback_cycle(*, prompt=False, allow_jog=False, return_check=None, camera_previous=None):
        nonlocal next_poll, placement_span, path_revision, confirmed_width
        suspect = suspect_goal = None
        previous = (getattr(controller, 'raw_measured', None) or {}).copy()
        confirmed_next = False
        while True:
            # A late poll starts with a fresh read and schedules one following poll.
            time.sleep(max(0., next_poll - time.monotonic()))
            next_poll = time.monotonic() + PERIOD
            event = keys.event(0)
            if event in ('stop', 'input-closed'):
                raise InterruptedError('Stopped in the operator terminal')
            if event in ('setup_jog', 'already_flat') and not allow_jog:
                raise TaskCheck('Operator requested manual handling')
            video.check()
            sweep_hold = hover_hold is not None or transit_hold is not None or bool(placement_holds) or lift_shoulder_range is not None
            hold_check = return_check if return_check is not None else active_path()
            if (camera_previous is not None and hold_check is not None
                    and not getattr(hold_check, 'read_only', False)):
                hold_check = camera_segment(hold_check, camera_previous)
            with (sweep_tracking(controller) if sweep_hold else nullcontext(), checked_path(controller, hold_check)):
                try:
                    history = (previous or suspect, suspect) if suspect is not None else ()
                    if suspect is not None and controller.raw(controller.goal) != suspect_goal:
                        raise JogFallback('Latched goals changed during the loaded jaw reread')
                    if read_checked_feedback(controller, hold_check, poll_stop=poll_stop, history=history):
                        path_revision += 1
                except placement_guards.CheckedPathDeparture as miss:
                    if not (handoff and grasp_hold is not None and return_check is None):
                        raise
                    observed = (*history, *miss.history)
                    if camera_previous is not None:
                        observed = (*observed, camera_previous)
                    if observed and not grasp_hold.clearance(*observed, miss.measured, miss.goal):
                        raise  # The observed segment itself lacks obstacle clearance.
                    grasp_hold.recover_close(controller, miss, cycle, seated=grasp_hold.closing,
                                             before_close=not grasp_hold.closing)
                    camera_previous = controller.raw_measured
                    # recover_close polls the same loaded-grip guard before its checked correction.
                    previous, suspect = camera_previous.copy(), None
                    confirmed_next = False
                    path_revision += 1
                    continue
                except placement_guards.FeedbackPending:
                    confirmed_next = False
                    continue
                actual = feedback()
                if set(actual) != set(JOINTS):
                    raise RuntimeError('Incomplete phase encoder feedback')
                held = controller.raw(controller.goal)
                if loaded_raw is not None and (suspect is not None or abs(actual['gripper'] - loaded_raw) > TRACK_TICKS):
                    if getattr(hold_check, 'read_only', False):
                        break  # Only the outer, certified phase can resume motion.
                    if suspect is None:
                        if (confirmed_width == actual['gripper'] == previous.get('gripper')
                                and held['gripper'] == loaded_goal and hold_check is not None
                                and hold_check(previous, actual, held)):
                            break
                        suspect = actual.copy()
                        suspect_goal = held.copy()
                        confirmed_next = prompt and event == 'next'
                        controller.emit('automatic_loaded_jaw_reread', phase=phase, raw=actual, goal=held)
                        continue
                    if held != suspect_goal or held['gripper'] != loaded_goal:
                        raise JogFallback('Latched grip goal changed during the encoder reread')
                    if hold_check is None or not hold_check(*history, actual, held):
                        raise JogFallback('Loaded jaw reread lacks clearance for the observed movement')
                    width = actual['gripper']
                    if width != suspect['gripper']:
                        previous, suspect = suspect, actual.copy()
                        confirmed_next = prompt and event == 'next'
                        continue  # Both ends of the last settling segment were checked.
                    if (width <= loaded_goal and width != loaded_raw
                            or opened_width is not None and opened_width - width <= CLOSING_TRACK_TICKS):
                        raise JogFallback('Loaded jaw reread no longer shows resisted closure')
                    confirmed_width = width
                    controller.emit('automatic_loaded_jaw_confirmed', phase=phase, raw=actual, goal=held)
                break
        if grasp_hold is not None:
            grasp_hold.check(actual, controller.raw(controller.goal),
                             contains=return_check if handoff or phase in ('clamp', 'test-lift') else None)
            if not grasp_hold.closing and sized_window is not None and not sized_window[0] <= actual['gripper'] <= sized_window[1]:
                raise JoggerHandoff('Jaw moved outside the pickup opening')
        if sized_window is not None and phase in ('approach', 'descend', 'withdraw'):
            cap = max(sized_window[1], withdrawal_open_limit) if phase == 'withdraw' else sized_window[1]
            if actual['gripper'] > cap:
                raise JoggerHandoff('Jaw readback exceeded the capped opening during arm travel')
        if hover_hold is not None:
            anchor, bounds, held = hover_hold
            if controller.raw(controller.goal) != held or not in_box(actual, anchor, bounds):
                raise JogFallback('Open pickup hover left its checked hold')
        if placement_holds:
            held = controller.raw(controller.goal)
            if held != placement_holds[0][2]:
                raise JogFallback('Latched placement goal changed during the checked tap')
            if return_check is None:
                placement_span = placement_feedback_span(placement_holds, placement_span, actual, held)
        if transit_hold is not None:
            held = transit_hold[2]
            if controller.raw(controller.goal) != held or return_check is None and not transit_hold_covers(actual):
                raise JogFallback('Transit hold left the checked clearance corridor')
        if (loaded_elbow is not None and grasp_hold is None
                and abs(actual['elbow_flex'] - loaded_elbow) > controller.arm.recovery.drift_ticks):
            raise JogFallback('Elbow drifted from its measured d4 grasp position')
        if lift_shoulder_range is not None:
            shoulder = actual['shoulder_lift']
            if (not lift_shoulder_range[0] <= shoulder <= lift_shoulder_range[1]
                    and abs(shoulder - controller.raw(controller.goal)['shoulder_lift']) > APPROACH_TRIM_TICKS):
                raise JogFallback('Shoulder left the checked test-lift stroke and tracking envelope')
        if lift_elbow_range is not None and not lift_elbow_range[0] <= actual['elbow_flex'] <= lift_elbow_range[1]:
            raise JogFallback('Elbow left the checked d4 lift range')
        if event is None and confirmed_next:
            event = 'next'
        return actual, event if prompt else None

    def corrected_grasp_since(revision):
        return (handoff and revision != path_revision and grasp_hold is not None
                and grasp_hold.goal == controller.raw(controller.goal))

    def cycle(*, prompt=False, allow_jog=False, return_check=None):
        actual, event = feedback_cycle(prompt=prompt, allow_jog=allow_jog, return_check=return_check)
        if side_camera is None:
            return actual, event
        paused_at = None
        while True:
            sample = side_camera.latest_sample
            if sample is not None and time.monotonic() - (side_camera.origin + sample[1]) <= .3:
                if paused_at is not None:
                    controller.emit('automatic_camera_resumed', phase=phase, view='angetube', raw=actual)
                return actual, event
            if paused_at is None:
                paused_at = actual.copy()
                held = controller.raw(controller.goal).copy()
                controller.emit('automatic_camera_pause', phase=phase, view='angetube', raw=actual)
                print('Holding the current goals while the side camera reconnects. S stops.', flush=True)
            revision = path_revision
            actual, event = feedback_cycle(prompt=prompt, allow_jog=allow_jog, return_check=return_check,
                                           camera_previous=actual)
            if controller.raw(controller.goal) != held:
                if corrected_grasp_since(revision):
                    held = grasp_hold.goal.copy()
                else:
                    raise JogFallback('Latched goals changed during the side-camera hold')
            if return_check is not None or active_path() is not None:
                continue  # Each adjacent segment passed the phase check during the feedback poll.
            drift = controller.arm.recovery.drift_ticks
            if (controller.raw(controller.goal) != held or any(
                    not min(paused_at[j], held[j]) - drift <= actual[j] <= max(paused_at[j], held[j]) + drift
                    for j in JOINTS)):
                raise JogFallback('Arm moved during the side-camera hold')

    def decision_current(action):
        if action is None or side_camera is None and contact is None:
            return True
        now = time.monotonic()
        if contact is not None:
            views = {'fixed', 'wrist'}
            if (action.get('frames', {}).keys() != views or action.get('camera_generations', {}).keys() != views
                    or not 0 <= now - action.get('observation_time', -float('inf')) <= 1):
                return False
        return act_observation_current(action, video.cameras, now)

    def observed_action(actor, poll):
        while True:
            action = actor(poll)
            measured = poll()
            if decision_current(action):
                return action, measured
            # A camera gap after inference invalidates that decision. Keep the goal and query again.

    def placement_action(poll, window):
        action, feedback = observed_action(act_place, poll)
        if release_head is not None:
            ticks = action['observation_ticks']
            upper_mm = 1000 * placement_geometry(controller, ticks, window)[1]
            margin = release_head.score(upper_mm, action['logits'])
            intent = 'open' if margin > 0 else 'hold'
            controller.emit('b5_height_aware_decision', phase=phase, head_sha256=release_head.digest,
                            parent_intent=action['intent'], intent=intent, upper_mm=upper_mm,
                            margin=margin, observation_time=action['observation_time'], raw=ticks)
            action = action | {'intent': intent}
        return action, feedback

    def confirm(message, *, pickup_hold=None, require_operator=False):
        held_goal = controller.raw(controller.goal) if pickup_hold is not None else None
        if full_move:
            suffix = 'J hands control to the powered jogger. S stops.'
        else:
            suffix = 'S stops.' if pickup_hold is not None or contact is not None else 'J switches to the jogger after recovery. S stops.'
        automatic = (trial.get('square_transfer', False) or profiled) and not require_operator
        if not automatic:
            keys.terminal.discard_pending()
            print(f'{message} {suffix}', flush=True)
        while True:
            revision = path_revision
            actual, event = cycle(prompt=True)
            if pickup_hold is not None:
                if corrected_grasp_since(revision):
                    held_goal = grasp_hold.goal.copy()
                    pickup_hold = actual.copy()
                stationary = [j for j in JOINTS if j != 'shoulder_lift'] if lift_shoulder_range else JOINTS
                if (controller.raw(controller.goal) != held_goal or
                        grasp_hold is None and hover_hold is None and transit_hold is None and not placement_holds and
                        inspect(actual, pickup_hold, stationary) > controller.arm.recovery.drift_ticks):
                    raise JogFallback('The arm moved while holding the pickup pose')
            if automatic:
                if controller.emit('automatic_phase_ready', phase=phase, raw=actual):
                    return actual
            elif event == 'next':
                if not controller.emit('automatic_operator_confirmed', phase=phase, raw=actual):
                    print('Wait for fresh encoder and camera samples, then press Enter again.', flush=True)
                    continue
                return actual

    def inspect(actual, desired, joints=ARM):
        return max(abs(actual[j] - desired[j]) for j in joints)

    def tolerance_for(bounds, joint):
        return bounds[joint] if isinstance(bounds, dict) else bounds

    def inside(actual, desired, bounds):
        return all(abs(actual[j] - desired[j]) <= tolerance_for(bounds, j) for j in ARM)

    def has_loaded_lift():
        return grasp_hold is not None or ((trial.get('square_transfer') or profiled) and loaded_elbow is not None)

    def held_for_phase(planned_phase):
        if checked_move and planned_phase == 'open':
            # Screen the jaw path even if the piece rose between phases. The
            # live opening loop rereads its height before the first jaw write.
            return dict(held=controller.raw(controller.goal), live_release_review=True)
        if profiled and planned_phase == 'clamp':
            return {'held': controller.raw(controller.goal).copy(), 'straddle': straddle}
        if planned_phase == 'clamp' and grasp_hold is not None:
            return {'held': grasp_hold.goal.copy()}
        if planned_phase == 'test-lift' and has_loaded_lift():
            return {'held': controller.raw(controller.goal).copy()}
        if planned_phase in OBSERVATION_PHASES or checked_move and planned_phase in ('carry', 'lower', 'withdraw'):
            return {'held': controller.raw(controller.goal)}
        return {}

    def needs_fresh_start(result, measured):
        if inspect(measured, result['start'], JOINTS) <= 1:
            return False
        held = controller.raw(controller.goal)
        route = result.get('jaw_setup') or result.get('empty_travel') or result
        rows = route.get('transit_clearance_rows')
        if 'landing_rows' in route:
            return opening_region(route, measured, held) is None
        if 'clamp_rows' in result:
            return not descent_box_covers(result['clamp_centers'][0], result['clamp_rows'][0], measured, held)
        if rows:
            return not descent_box_covers(route['start'], rows[0], measured, held, jaw_ticks=APPROACH_TRIM_TICKS)
        return not any(descent_box_covers(a, c, measured, held) for a, c in result.get('lift_regions', ()))

    carry_checks = 0

    def refine_carry(span, *, scene=None, poll=None):
        nonlocal carry_checks
        carry_checks += 1
        low = {j: min(p[j] for p in span) for j in JOINTS}
        high = {j: max(p[j] for p in span) for j in JOINTS}
        name = f'{scene or phase}-clearance'
        result = plan_motion(context | dict(phase=name, start=span[0], span=[low, high]),
                            output / f'{name}-{carry_checks}', poll or cycle, optional_route=True)
        return result['region'] if result else None

    powered_replans = {}

    def replan_powered_hold(measured, hold):
        """Keep the original motor goals throughout a checked pause and phase replan."""
        nonlocal transit_hold, withdrawal_route, withdrawal_open_limit, pickup_hover_spec
        anchor, certificate, held = hold
        if controller.raw(controller.goal) != held or not descent_box_covers(
                anchor, certificate, measured, held, jaw_ticks=OPENING_TRACK_TICKS):
            raise JogFallback('Cannot maintain the powered checkpoint hold')
        origin = measured.copy()
        transit_hold = hold
        controller.emit('automatic_powered_pause', phase=phase, raw=origin, goal=held)
        print(f'{phase}: holding the same goals while checking fresh feedback and replanning.', flush=True)

        warned = False
        def poll():
            nonlocal warned
            raw, event = cycle()
            if not isinstance(certificate, dict) and inspect(raw, origin, JOINTS) > controller.arm.recovery.drift_ticks:
                if not descent_box_covers(anchor, certificate, origin, held, raw, jaw_ticks=OPENING_TRACK_TICKS):
                    raise JogFallback('Checkpoint settling left its checked clearance')
                if not warned:
                    controller.emit('automatic_checkpoint_settling', phase=phase, start=origin, raw=raw, goal=held)
                    warned = True
            if phase == 'clamp':
                spec = descent_plan['descent_range']
                if (not sized_window[0] <= raw['gripper'] <= sized_window[1] or
                        not inside(raw, held, TRACK_TICKS) or grasp_pose_error(
                            controller, raw, np.asarray(spec['local_points']),
                            np.asarray(spec['base_targets'])) > D4_GRASP_ACCEPT_M):
                    raise JogFallback('Clamp pause left the qualified grasp pose')
            return raw, event

        readings = [measured.copy()]
        while True:
            measured, _ = poll()
            readings = [*readings[-3:], measured.copy()]
            if (isinstance(certificate, dict) or settled_encoders(readings)) and controller.emit('automatic_powered_replan_start', phase=phase, raw=measured, goal=held):
                break
        request = context | dict(phase=phase, start=measured) | held_for_phase(phase)
        if phase == 'carry':
            request['carry_resume'] = True
            if any(measured[j] != held[j] for j in ('shoulder_lift', 'elbow_flex')):
                request['try_carry_rise'] = True
        attempt = powered_replans.get(phase, 0) + 1
        powered_replans[phase] = attempt
        folder = f'{phase}-powered-resume' if attempt == 1 else f'{phase}-powered-resume-{attempt}'
        result = plan_motion(request, output / folder, poll)
        if phase == 'approach':
            if ('empty_travel' not in result or 'jaw_setup' in result
                    or result.get('opening_window') != sized_window):
                raise JoggerHandoff('Replacement approach lacks an empty travel route at the current jaw opening')
            pickup_hover_spec = result.get('pickup_hover')
            result = result['empty_travel']
        if phase == 'withdraw':
            withdrawal_route = result
            withdrawal_open_limit = max(withdrawal_open_limit, result.get('withdraw_open_limit', 0))
        actual, _ = poll()
        # Transit checks fresh feedback and the latched command against the
        # available clearance regions before its first tap on the new route.
        if phase == 'clamp' and inspect(actual, result['start'], JOINTS) > 1:
            raise JoggerHandoff('Clamp pose changed while preparing the replacement route')
        while not controller.emit('automatic_powered_resumed', phase=phase, raw=actual, goal=held):
            actual, _ = poll()
            if phase == 'clamp' and inspect(actual, result['start'], JOINTS) > 1:
                raise JoggerHandoff('Clamp pose changed while refreshing the replacement route')
        transit_hold = None
        return result, actual

    def in_box(raw, anchor, bounds):
        return inside(raw, anchor, bounds) and abs(raw['gripper'] - anchor['gripper']) <= hover_jaw_ticks

    def pause_tracking(anchor, actual, bounds, reason, ready, *, settling_joint=None, opening_from=None):
        """Preserve the verified goal and its holding effort while the operator decides."""
        held_goal = controller.raw(controller.goal)
        if empty_sweep is not None:
            controller.emit('empty_sweep_tracking_stop', square=sweep_square, reason=reason, raw=actual,
                            goal=held_goal, waypoint=anchor)
            raise JogFallback(reason)
        drift_limit = controller.arm.recovery.drift_ticks
        jaw_low = anchor['gripper'] - TRACK_TICKS
        if opening_from is not None:
            # The empty jaw has already traversed this checked opening edge with the arm still.
            jaw_low = max(opening_from, anchor['gripper'] - OPENING_TRACK_TICKS)

        def jaw_in_hold(measured):
            return jaw_low <= measured['gripper'] <= anchor['gripper'] + TRACK_TICKS

        if (not inside(actual, anchor, bounds) or not inside(held_goal, anchor, bounds)
                or not all(jaw_in_hold(raw) for raw in (actual, held_goal))):
            raise JogFallback(reason)
        stationary = tuple(j for j in JOINTS if j != settling_joint)
        last_tick = actual[settling_joint] if settling_joint is not None else None
        if settling_joint is not None:
            # The stalled joint may creep toward its latched goal. Bound both
            # the step per sample and the total travel from the paused pose.
            lo = min(last_tick - drift_limit, held_goal[settling_joint])
            hi = max(last_tick + drift_limit, held_goal[settling_joint])

        def poll():
            nonlocal last_tick
            measured, event = cycle(prompt=True, allow_jog=True)
            if (inspect(measured, actual, stationary) > drift_limit or not inside(measured, anchor, bounds)
                    or not jaw_in_hold(measured)
                    or controller.raw(controller.goal) != held_goal):
                raise JogFallback(f'{phase} could not maintain the checked pause hold')
            if settling_joint is not None:
                tick = measured[settling_joint]
                if not lo <= tick <= hi or abs(tick - last_tick) > drift_limit:
                    raise JogFallback(f'{phase} could not maintain the checked pause hold')
                last_tick = tick
            return measured, event

        for _ in range(3):
            _, event = poll()
            if event == 'setup_jog':
                raise JoggerHandoff(reason)
        controller.emit('automatic_tracking_paused', phase=phase, reason=reason, raw=actual, goal=held_goal)
        automatic = bool(trial.get('square_transfer') or trial.get('profiled_square_transfer'))
        if automatic:
            print(f'{reason}. Holding until tracking settles. J takes over. S stops.', flush=True)
        else:
            keys.terminal.discard_pending()
            print(f'{reason}. Paused at the current motor goals. J opens the guarded jogger on this connection. '
              'Enter resumes only if tracking has settled and the setup is still clear. '
              'S stops.', flush=True)
        was_ready = False
        manual_until = time.monotonic() + 60
        while automatic or time.monotonic() < manual_until:
            measured, event = poll()
            is_ready = ready(measured)
            if (automatic and is_ready and event != 'setup_jog'
                    and controller.emit('automatic_tracking_settled', phase=phase, raw=measured, goal=held_goal)):
                return measured
            if not automatic and settling_joint is not None and is_ready and not was_ready:
                print('Tracking is back within the checked limit. Enter to resume, J for the jogger.', flush=True)
            was_ready = is_ready
            if event == 'setup_jog':
                if controller.emit('automatic_operator_confirmed', phase=phase, raw=measured, mode='jogger'):
                    raise JoggerHandoff(reason)
                print('Wait for fresh encoder and camera samples, then press J again.', flush=True)
            if not automatic and event == 'next':
                if not is_ready:
                    controller.emit('automatic_tracking_resume_blocked', phase=phase, raw=measured,
                                    goal=held_goal, reason='Tracking outside the checked settle limit')
                    print('Tracking is still outside the settle limit. Press J for the guarded jogger. S stops.', flush=True)
                elif controller.emit('automatic_operator_confirmed', phase=phase, raw=measured):
                    controller.emit('automatic_tracking_resumed', phase=phase, raw=measured, goal=held_goal)
                    return measured
                else:
                    controller.emit('automatic_tracking_resume_blocked', phase=phase, raw=measured,
                                    goal=held_goal, reason='Encoder or camera samples were stale')
                    print('Wait for fresh encoder and camera samples, then press Enter again.', flush=True)
        raise JogFallback(f'{reason}. Manual pause timed out')

    def wait_near(goal, *, jaw_moves=False, jaw_ticks=TRACK_TICKS, arm_ticks=TRACK_TICKS, jaw_window=None,
                  trim_ticks=0, pause_ticks=0, opening_from=None):
        until = time.monotonic() + .9
        restored = False
        while True:
            actual, _ = cycle()
            if jaw_window is not None and not jaw_window[0] <= actual['gripper'] <= jaw_window[1]:
                raise JogFallback('Jaw left the screened opening during the clamp handoff')
            jaw_error = abs(actual['gripper'] - goal['gripper'])
            if trim_ticks and (not inside(actual, goal, trim_ticks) or jaw_error > TRACK_TICKS):
                raise JogFallback(f'{phase} feedback left the checked correction envelope')
            arm_outside = not inside(actual, goal, arm_ticks)
            reached = not arm_outside and (not jaw_moves or jaw_error <= jaw_ticks)
            latched = controller.raw(controller.goal) if trim_ticks else goal
            now = time.monotonic()
            if reached:
                if latched == goal:
                    return actual
                if now < until:
                    joint = next(j for j in ARM if goal[j] != latched[j])
                    fresh_tap(controller, latched | {joint: goal[joint]}, actual, cycle)
                    restored = True
                    continue
            if now >= until:
                if jaw_moves and jaw_error > jaw_ticks:
                    reason = (f'{phase} jaw tracking check: measured {actual["gripper"]}, '
                              f'target {goal["gripper"]}, allowance {jaw_ticks} ticks')
                    if phase == 'approach' and opening_from is not None and controller.raw(controller.goal) == goal:
                        return pause_tracking(goal, actual, TRACK_TICKS, reason, lambda measured:
                                              abs(measured['gripper'] - goal['gripper']) <= jaw_ticks,
                                              settling_joint='gripper', opening_from=opening_from)
                    raise JogFallback(reason)
                errors = ', '.join(f'{j} {actual[j]}→{goal[j]}' for j in ARM
                                   if abs(actual[j] - goal[j]) > tolerance_for(arm_ticks, j))
                label = 'checked per-joint envelope' if isinstance(arm_ticks, dict) else f'{arm_ticks} ticks'
                reason = f'{phase} arm tracking check ({label}): {errors or "nominal goal not restored"}'
                if trim_ticks or pause_ticks:
                    return pause_tracking(goal, actual, trim_ticks or pause_ticks, reason,
                                          lambda measured: latched == goal and inside(measured, goal, arm_ticks))
                raise JogFallback(reason)
            if trim_ticks and not restored:
                corrected = dict(latched)
                for j in ARM:
                    if abs(actual[j] - goal[j]) > TRACK_TICKS:
                        tick = corrected_tick(goal[j], actual[j], latched[j], tolerance_for(trim_ticks, j))
                        if tick != latched[j] and abs(tick - goal[j]) <= 2:
                            corrected[j] = tick
                            break
                if corrected != latched:
                    fresh_tap(controller, corrected, actual, cycle)
                    controller.emit('automatic_descent_trim', phase=phase, anchor=goal, target=corrected, raw=actual)

    def close_arm_ok(actual, held):
        if grasp_hold is None:
            return inspect(actual, held) <= TRACK_TICKS
        grasp_hold.check(actual, held)
        return True

    def act_pickup_tap(goal, actual, opened, close_limit):
        """Follow ACT close requests and verify contact across an actual close write."""
        nonlocal act_close_limit, pickup_action
        held = controller.raw(controller.goal).copy()

        def sample():
            measured, _ = cycle()
            if controller.raw(controller.goal) != held or not close_arm_ok(measured, held):
                raise JogFallback('Grasp shifted during the pickup decision')
            return measured

        while True:
            if (act_close_limit is None or held['gripper'] <= act_close_limit
                    or not decision_current(pickup_action)):
                pickup_action, actual = observed_action(act_close, sample)
                act_close_limit = None
                if pickup_action['intent'] == 'hold':
                    if held['gripper'] >= opened and actual['gripper'] >= opened:
                        continue  # ACT has not requested any closure yet.
                    # Finish the next screened tap. A stationary reading before
                    # the write cannot show whether the jaws can close further.
                    act_close_limit = goal['gripper']
                elif pickup_action['intent'] == 'close' and pickup_action['close_step'] in (.25, .5):
                    jaw = hardware['calibration']['gripper']
                    span = jaw['range_max'] - jaw['range_min']
                    act_close_limit = held['gripper'] - max(1, round(pickup_action['close_step'] * span / 100))
                else:
                    raise JogFallback('Unexpected ACT intent or step during grasp')

            action = pickup_action
            tick = max(close_limit, goal['gripper'], act_close_limit, actual['gripper'] - CLOSING_TRACK_TICKS)
            if tick < held['gripper']:
                requested = held | {'gripper': tick}
                try:
                    fresh_tap(controller, requested, actual, cycle, decision_current=lambda: decision_current(action))
                except RecheckTap as refresh:
                    act_close_limit = None
                    return held, refresh.actual, False
                held = requested
                actual = sample()
                if tick > close_limit and actual['gripper'] - tick < CLOSING_TRACK_TICKS:
                    return held, actual, False

            # Give the motor the same settling interval on both sides of the
            # confirmation write. At the effort limit, repeat the existing goal.
            before = settled_close_sample(controller, sample)
            if held['gripper'] > close_limit and before['gripper'] - held['gripper'] < CLOSING_TRACK_TICKS:
                return held, before, False
            if held['gripper'] == close_limit and before['gripper'] <= close_limit:
                raise TaskCheck('Jaw reached its calibrated closing limit without a loaded stop')
            if not decision_current(action):
                act_close_limit = None
                continue
            repeat_close_goal(controller)
            controller.emit('d4_close_confirmation_write', goal_ticks=held['gripper'], before_ticks=before['gripper'])
            actual = settled_close_sample(controller, sample)
            controller.emit('d4_close_confirmation_read', goal_ticks=held['gripper'],
                            before_ticks=before['gripper'], after_ticks=actual['gripper'])
            if (action is not None and action['intent'] == 'hold'
                    and held['gripper'] < actual['gripper'] == before['gripper'] < opened):
                if not decision_current(action):
                    action, actual = observed_action(act_close, sample)
                if action['intent'] == 'hold' and actual['gripper'] == before['gripper']:
                    controller.emit('automatic_clamp_detected', raw=actual, target=held,
                                    travel_ticks=opened-actual['gripper'], previous_ticks=before['gripper'])
                    return held, actual, True

            # At the closing-effort ceiling keep the confirmed goal latched.
            # As soon as another closing tap fits, let ACT decide again.
            while actual['gripper'] >= opened and actual['gripper'] - held['gripper'] >= CLOSING_TRACK_TICKS:
                actual = sample()
            act_close_limit = None

    def close_tap(goal, actual, opened, close_limit, *, permit=None):
        """Allow jaw deadband, then identify a stable stop after actual travel."""
        nonlocal act_close_limit
        if full_move and act_close is not None:
            return act_pickup_tap(goal, actual, opened, close_limit)
        held = controller.raw(controller.goal)
        tap_intent = 'close'
        decision = None
        if act_close is not None:
            if act_close_limit is None or held['gripper'] <= act_close_limit:
                def hold_cycle():
                    current, _ = cycle()
                    if (controller.raw(controller.goal) != held or not close_arm_ok(current, held)
                            or abs(current['gripper'] - held['gripper']) > CLOSING_TRACK_TICKS):
                        raise JogFallback('Grip pose shifted during the ACT decision')
                    return current
                decision, actual = observed_action(act_close, hold_cycle)
                tap_intent = decision['intent']
                if tap_intent == 'hold':
                    jaw_lag = actual['gripper'] - held['gripper']
                    if actual['gripper'] <= D4_DEMONSTRATED_GRIP_TICKS and jaw_lag == CLOSING_TRACK_TICKS:
                        return confirm_d4_close(controller, cycle, actual, opened, close_limit,
                                                loaded=False, intent='hold', arm_ok=close_arm_ok)
                    # Finish at most this screened jaw tap, then query ACT again.
                    # The normal lag and loaded-stop checks below still apply.
                    act_close_limit = goal['gripper']
                    controller.emit('d4_provisional_hold', measured_ticks=actual['gripper'],
                                    held_ticks=held['gripper'], waypoint_ticks=act_close_limit)
                elif tap_intent == 'close' and decision['close_step'] in (.25, .5):
                    size = decision['close_step']
                    jaw = hardware['calibration']['gripper']
                    act_close_limit = held['gripper'] - max(1, round(size * (jaw['range_max'] - jaw['range_min']) / 100))
                else:
                    raise JogFallback('Unexpected ACT intent or step during grasp')
            goal = goal | {'gripper': max(goal['gripper'], act_close_limit)}
        # Interpolate the checked jaw edge when the next full tap would ask too much.
        tick = max(goal['gripper'], actual['gripper'] - CLOSING_TRACK_TICKS)
        if tick > held['gripper']:
            raise JogFallback(f'Jaw exceeded the {CLOSING_TRACK_TICKS}-tick closing envelope')
        goal = goal | {'gripper': tick}
        if tick < held['gripper']:
            try:
                fresh_tap(controller, goal, actual, cycle, decision_current=permit or (lambda: decision_current(decision)))
            except RecheckTap as refresh:
                if permit is not None:
                    raise
                act_close_limit = None
                if not close_arm_ok(refresh.actual, held):
                    raise TaskCheck('Grasp shifted before the close tap')
                return held, refresh.actual, False
        actual, _ = cycle()
        if controller.raw(controller.goal) != goal or not close_arm_ok(actual, goal):
            raise JogFallback('Arm shifted during closing')
        lag = CLOSING_TRACK_TICKS if aligned_pickup or tick > close_limit else TRACK_TICKS
        error = actual['gripper'] - tick
        if abs(error) > CLOSING_TRACK_TICKS:
            raise JogFallback(f'Jaw exceeded the {CLOSING_TRACK_TICKS}-tick closing envelope')
        if error < lag:
            return goal, actual, False

        samples = [actual['gripper']]
        for _ in range(3):
            actual, _ = cycle()
            if controller.raw(controller.goal) != goal or not close_arm_ok(actual, goal):
                raise JogFallback('Arm shifted during the close check')
            if abs(actual['gripper'] - tick) > CLOSING_TRACK_TICKS:
                raise JogFallback(f'Jaw exceeded the {CLOSING_TRACK_TICKS}-tick closing envelope')
            samples.append(actual['gripper'])
        if actual['gripper'] - tick < lag:
            return goal, actual, False
        while profiled and (max(samples) - min(samples) > 1 or opened - max(samples) <= CLOSING_TRACK_TICKS):
            # Keep the existing command while the shaft catches up. A delayed
            # first movement cannot establish contact at the open width.
            actual, _ = cycle()
            if controller.raw(controller.goal) != goal or not close_arm_ok(actual, goal):
                raise JogFallback('Arm shifted during the close check')
            residual = actual['gripper'] - tick
            if abs(residual) > CLOSING_TRACK_TICKS:
                raise JogFallback('Jaw left the closing envelope')
            if residual < lag:
                return goal, actual, False
            samples = [*samples[1:], actual['gripper']]
        if max(samples) - min(samples) > 1:
            raise TaskCheck('Jaw settled ambiguously during the close')
        if opened - max(samples) <= CLOSING_TRACK_TICKS:
            if full_move and act_close is not None and error == CLOSING_TRACK_TICKS:
                # The old early-stall handoff is already due. Hold its exact goal;
                # a delayed shaft can catch up without adding closing effort.
                controller.emit('automatic_jaw_breakaway_wait', raw=actual, goal=goal)
                deadline = controller.clock() + D4_GRIP_SETTLE_S
                while controller.clock() < deadline:
                    actual, _ = cycle()
                    residual = actual['gripper'] - tick
                    if controller.raw(controller.goal) != goal or not close_arm_ok(actual, goal):
                        raise JogFallback('Grasp pose or goal shifted while waiting for initial jaw travel')
                    if abs(residual) > CLOSING_TRACK_TICKS:
                        raise JogFallback('Jaw left the closing envelope while waiting for initial travel')
                    if residual < CLOSING_TRACK_TICKS:
                        controller.emit('automatic_jaw_breakaway_resumed', raw=actual, goal=goal)
                        return goal, actual, False
            raise TaskCheck(f'Jaw stalled before closing: opened at {opened}, measured {actual["gripper"]}, goal {tick}')
        # R5 from above retained the knight at 2092 on an operator lift.
        # The aligned reference read 2089, and a failed pickup stalled at 2094.
        if act_close is not None:
            return confirm_d4_close(controller, cycle, actual, opened, close_limit, loaded=True,
                                    intent=tap_intent, arm_ok=close_arm_ok)
        if aligned_pickup and max(samples) > 2089:
            raise JogFallback(f'Jaw stopped at {actual["gripper"]} ticks, wider than the demonstrated d4 grip. '
                              'Recheck pad contact before lifting')
        controller.emit('automatic_clamp_detected', raw=actual, target=goal, travel_ticks=opened - actual['gripper'])
        return goal, actual, True

    def profiled_grasp_hold(result):
        grip = result['grasp_range']
        _, _, settling_error = grasp_errors(controller, result['start'], np.asarray(grip['local_points']),
                                            np.asarray(grip['base_targets']), spatial=True)
        def in_range(low, high):
            return settling_error(low, high) <= D4_GRASP_ACCEPT_M
        def stroke_covers(*poses):
            return any(descent_box_covers(a, c, *poses) for a, c in
                       zip(result['clamp_centers'], result['clamp_rows'], strict=True))
        return GraspHold(controller.raw(controller.goal), in_range, stroke_covers)

    def close_checked_stroke(result, actual):
        nonlocal act_close_limit, pickup_action
        held = controller.raw(controller.goal)
        grasp_hold.begin_close(result, actual, held, sized_window)
        opened, floor = result['start']['gripper'], result['goals'][-1]['gripper']
        with checked_path(controller, grasp_hold.contains):
            if contact is not None:
                def recover_grasp(miss):
                    if not grasp_hold.clearance(controller.raw_measured, miss.measured, miss.goal):
                        raise JoggerHandoff('Clamp feedback left the screened jaw stroke') from miss
                    return grasp_hold.recover_close(controller, miss, cycle)
                actual = contact.clamp(controller, result, actual, cycle, decision_current,
                                       hardware['calibration']['gripper'], close_tap, recover_grasp)
                grasp_hold.goal = controller.raw(controller.goal).copy()
                return actual
            for waypoint in result['goals']:
                retry = False
                while retry or held['gripper'] > waypoint['gripper']:
                    retry = False
                    tick = max(waypoint['gripper'], held['gripper'] - JAW_TAP_TICKS)
                    try:
                        held, actual, clamped = close_tap(held | {'gripper': tick}, actual, opened, floor)
                    except placement_guards.CheckedPathDeparture as miss:
                        actual = grasp_hold.recover_close(controller, miss, cycle)
                        held = controller.raw(controller.goal).copy()
                        act_close_limit = pickup_action = None
                        retry = True  # A jaw write may already have reached this waypoint.
                        continue
                    if clamped:
                        grasp_hold.goal = held.copy()
                        return actual
        raise TaskCheck('Jaw reached its calibrated closing limit without a repeatable loaded stop')

    def latch_pickup_hold(actual):
        """Remove residual arm lead at the measured grasp before checking the lift path."""
        hold = actual.copy()
        if inspect(controller.raw(controller.goal), hold) > TRACK_TICKS:
            raise JogFallback('Arm shifted before the test lift')
        for joint in ARM:
            goal = controller.raw(controller.goal)
            if loaded_elbow is not None and joint == 'elbow_flex':
                continue  # Preserve the holding effort for the shoulder-only test lift.
            if goal[joint] == hold[joint]:
                continue
            fresh_tap(controller, goal | {joint: hold[joint]}, actual, cycle)
            actual, _ = cycle()
            if inspect(actual, hold) > TRACK_TICKS:
                raise JogFallback('Arm shifted while latching the pickup hold')
        return actual

    def try_stalled_axis(anchor, actual, bounds, joint, target, target_ticks):
        """Try one additional correction within the last certified empty-arm pose."""
        def check_box(measured):
            goal = controller.raw(controller.goal)
            if (not inside(measured, anchor, bounds) or not inside(goal, anchor, bounds)
                    or goal['gripper'] != anchor['gripper']
                    or abs(measured['gripper'] - anchor['gripper']) > TRACK_TICKS):
                raise JogFallback('Feedback left the checked stall correction envelope')

        def tap_toward(axis, ticks, measured, *, settle_ticks=None, headroom=0, wait_at_limit=False,
                       extra_tick=False):
            width = tolerance_for(bounds, axis)
            hard_limit = controller.elbow_tracking_ticks if axis == 'elbow_flex' else APPROACH_TRIM_TICKS
            tracking_limit = width if hard_limit is None else min(width, hard_limit)
            if axis == 'elbow_flex' and hard_limit is not None and bounds == APPROACH_TRACK_TICKS and not headroom:
                # The uniform clearance box bounds distance to the waypoint.
                # The separate motor guard bounds distance to the encoder.
                tracking_limit = hard_limit
            lo, hi = controller.arm.recovery.bounds[axis]
            command_width = width - headroom
            desired = ticks
            if extra_tick and ticks != measured[axis]:
                desired += 1 if ticks > measured[axis] else -1
            for _ in range(6):  # Bound both tap attempts and feedback-only cycles.
                if settle_ticks is not None and abs(measured[axis] - target) <= settle_ticks:
                    break
                latched = controller.raw(controller.goal)
                low = max(lo, anchor[axis] - command_width, measured[axis] - tracking_limit, latched[axis] - ARM_TAP_TICKS)
                high = min(hi, anchor[axis] + command_width, measured[axis] + tracking_limit, latched[axis] + ARM_TAP_TICKS)
                tick = min(high, max(low, desired))
                if low <= high and (tick - latched[axis]) * (desired - latched[axis]) > 0:
                    fresh_tap(controller, latched | {axis: tick}, measured, cycle)
                elif not wait_at_limit:
                    break
                measured, _ = cycle()
                check_box(measured)
            return measured

        def wrist_height(raw):
            return float(controller.ik.pose(controller.arm.normalized_positions(raw))[2, 3])

        check_box(actual)
        before = actual[joint]
        direction = 1 if target > before else -1
        farther = target + direction * TRACK_TICKS
        controller.emit('automatic_stall_correction', phase=phase, joint=joint, raw=actual, anchor=anchor)
        actual = tap_toward(joint, farther, actual, settle_ticks=target_ticks)
        if abs(actual[joint] - target) <= target_ticks:
            return actual, True

        shoulder = 'shoulder_lift'
        width = tolerance_for(bounds, shoulder)
        if joint != 'elbow_flex' or width <= TRACK_TICKS:
            return actual, False
        old_shoulder = controller.raw(controller.goal)[shoulder]

        # Measure the shoulder's lift from the backed-off pose, since the elbow
        # can move while its goal is being unloaded.
        actual = tap_toward(joint, actual[joint], actual, headroom=STALL_OVERSHOOT_TICKS)
        lo, hi = controller.arm.recovery.bounds[shoulder]
        lift_width = width - STALL_OVERSHOOT_TICKS
        low = max(lo, anchor[shoulder] - lift_width, actual[shoulder] - width)
        high = min(hi, anchor[shoulder] + lift_width, actual[shoulder] + width)
        shoulder_before = actual[shoulder]
        before_height = wrist_height(actual)
        lift = max((low, high), key=lambda tick: wrist_height(actual | {shoulder: tick}))
        if wrist_height(actual | {shoulder: lift}) <= before_height:
            return actual, False

        actual = tap_toward(shoulder, lift, actual, headroom=STALL_OVERSHOOT_TICKS)
        for _ in range(3):
            actual, _ = cycle()
            check_box(actual)
        wrist_lift_mm = 1000 * (wrist_height(actual) - before_height)
        shoulder_advanced = (actual[shoulder] - shoulder_before) * (lift - shoulder_before) > 0
        partial_sweep_lift = (empty_sweep is not None and bounds == APPROACH_TRIM_TICKS
                              and shoulder_advanced)
        # A measured lift can unload the elbow while the shoulder still has
        # tracking error. The full box and motor guards already bound it.
        raised = wrist_lift_mm > 0 and (abs(actual[shoulder] - lift) <= TRACK_TICKS or partial_sweep_lift)
        if raised:
            controller.emit('automatic_stall_lift', phase=phase, joint=joint, raw=actual, anchor=anchor,
                            wrist_lift_mm=wrist_lift_mm, shoulder_goal=lift, shoulder_before=shoulder_before)
        else:
            if bounds != APPROACH_TRACK_TICKS:
                return actual, False
            # Clear the stalled lift goal before retrying from the original
            # shoulder pose, using the clearance box checked for both axes.
            actual = tap_toward(shoulder, old_shoulder, actual, headroom=STALL_OVERSHOOT_TICKS)
            if (controller.raw(controller.goal)[shoulder] != old_shoulder
                    or abs(actual[shoulder] - old_shoulder) > TRACK_TICKS):
                return actual, False
            controller.emit('automatic_stall_lift_unavailable', phase=phase, joint=joint, raw=actual, anchor=anchor,
                            wrist_lift_mm=wrist_lift_mm)

        # Slow encoder progress can make room for the next tap under the same limit.
        # Try for a tight settle, then use the next waypoint's certified allowance
        # to decide whether the shoulder can be restored inside this checked box.
        actual = tap_toward(joint, farther, actual, settle_ticks=TRACK_TICKS, wait_at_limit=True,
                            extra_tick=bounds == APPROACH_TRACK_TICKS)
        if abs(actual[joint] - target) > target_ticks:
            return actual, False
        if raised:
            actual = tap_toward(shoulder, old_shoulder, actual, headroom=STALL_OVERSHOOT_TICKS)
        settled = (abs(actual[joint] - target) <= target_ticks
                   and abs(actual[shoulder] - old_shoulder) <= TRACK_TICKS)
        return actual, settled

    def settle_travel(anchor, actual, bounds, *, next_waypoint=None, next_bounds=TRACK_TICKS,
                      measured_endpoint=False, continue_in_box=False):
        """Take up arm deadband without advancing the path outside the checked box."""
        motion = 'descent' if phase == 'descend' else phase
        target = anchor if next_waypoint is None else next_waypoint
        tolerance = bounds if measured_endpoint else TRACK_TICKS if next_waypoint is None else next_bounds
        until = time.monotonic() + .9
        best = (2, 0)
        while True:
            if not inside(actual, anchor, bounds) or abs(actual['gripper'] - anchor['gripper']) > TRACK_TICKS:
                raise JogFallback(f'Feedback left the checked {motion} correction envelope')
            if continue_in_box:
                return actual
            latched = controller.raw(controller.goal)
            reached = inside(actual, target, tolerance)
            reanchor = next_waypoint is None and reached and inspect(actual, latched, JOINTS) > TRACK_TICKS
            if reached and not reanchor:
                return actual
            expected = latched if reanchor else target
            # One click per feedback slot inside the checked box.
            settle_limit = TRACK_TICKS if reanchor else tolerance
            remaining = (int(not reanchor), sum(max(0, abs(actual[j] - expected[j]) - tolerance_for(settle_limit, j))
                                               for j in ARM))
            now = time.monotonic()
            if remaining < best:
                best, until = remaining, now + .9
            if now >= until:
                lagging = [j for j in ARM if abs(actual[j] - expected[j]) > tolerance_for(settle_limit, j)]
                settling_joint = None
                correction_key = (phase, sweep_square) if empty_sweep is not None else phase
                if not reanchor and len(lagging) == 1 and correction_key not in stall_corrections:
                    stall_corrections.add(correction_key)
                    joint = lagging[0]
                    actual, settled = try_stalled_axis(anchor, actual, bounds, joint, expected[joint],
                                                       tolerance_for(settle_limit, joint))
                    if settled:
                        best, until = (2, 0), time.monotonic() + .9
                        continue
                    latched = controller.raw(controller.goal)
                    if (latched[joint] - actual[joint]) * (expected[joint] - actual[joint]) > 0:
                        settling_joint = joint
                errors = ', '.join(f'{j} {actual[j]}→{expected[j]}' for j in lagging)
                reason = f'{motion.capitalize()} correction did not settle ({errors})'
                if bounds:
                    return pause_tracking(anchor, actual, bounds, reason, lambda measured: (
                        inside(measured, target, tolerance)
                        and (next_waypoint is not None or inspect(measured, latched, JOINTS) <= TRACK_TICKS)),
                        settling_joint=settling_joint)
                raise JogFallback(reason)
            corrected = dict(latched)
            if reanchor:
                # Remove motor lead before the next phase checks the held goal.
                for j in ARM:
                    error = actual[j] - latched[j]
                    if abs(error) > TRACK_TICKS:
                        corrected[j] += max(-2, min(2, error))
                        break
            else:
                for j in ARM:
                    if abs(actual[j] - target[j]) > tolerance_for(tolerance, j):
                        direction = 1 if target[j] > actual[j] else -1
                        width = tolerance_for(bounds, j)
                        offset_limit = max(0, width - TRACK_TICKS - 1) if next_waypoint is None else 2
                        low = max(anchor[j] - offset_limit, actual[j] - width)
                        high = min(anchor[j] + offset_limit, actual[j] + width)
                        tick = min(high, max(low, latched[j] + direction * ARM_TAP_TICKS))
                        if 0 < (tick - latched[j]) * direction <= ARM_TAP_TICKS:
                            corrected[j] = tick
                            break
            if corrected != latched:
                fresh_tap(controller, corrected, actual, cycle)
                event = f'automatic_{motion}_reanchor' if reanchor else f'automatic_{motion}_trim'
                controller.emit(event, phase=phase, anchor=anchor, target=corrected, raw=actual)
            actual, _ = cycle()

    def checked_steps(result, actual, *, resume_at=0, square_ends=None):
        nonlocal sweep_square, hover_hold, hover_jaw_ticks
        first = result['goals'][resume_at-1] if resume_at else result['start']
        jaw_moves = phase in ('approach', 'clamp', 'open')
        use_certified_tracking = phase in ('descend', 'test-lift')
        allow_lead = phase == 'approach' or use_certified_tracking
        clearance_joints = ({j for j, limit in (('elbow_flex', controller.elbow_tracking_ticks),
                                                ('shoulder_lift', controller.shoulder_lift_tracking_ticks))
                             if limit is None} if empty_sweep is not None else set())
        pickup_hover = act_close is not None and phase == 'approach'
        prepared_jaw = pickup_hover and 'opening_window' in result
        if pickup_hover and (full_move or prepared_jaw):
            if result.get('hover_jaw_ticks') != OPENING_TRACK_TICKS:
                raise JogFallback('Missing checked open-jaw hover envelope')
            hover_jaw_ticks = OPENING_TRACK_TICKS
        travel_jaw_ticks = hover_jaw_ticks if pickup_hover else TRACK_TICKS
        tried_measured_descent = False
        hover_tip = result.get('hover_tip') if pickup_hover else None
        if pickup_hover:
            clearance_joints = {'shoulder_lift', 'elbow_flex'}
        latched = controller.raw(controller.goal)
        jaw_stationary = latched['gripper']
        clamp_entry_window = (sized_window if phase == 'clamp' and sized_window is not None
                              and all(sized_window[0] <= pose['gripper'] <= sized_window[1]
                                      for pose in (actual, latched)) else None)
        if prepared_jaw:
            low, high = result['opening_window']
            if ('jaw_setup' in result or not low <= actual['gripper'] <= high or jaw_stationary > high or any(
                        goal['gripper'] != first['gripper'] for goal in result['goals'])):
                raise JogFallback('Approach requires the measured and held rook opening')
        previous = first
        opening_from = None
        travel_anchor = None
        sweep_box_index = resume_at
        last_shoulder_tap = None
        observed_lead = {}
        goals = result['goals']
        travel = result.get('approach_tracking_ticks')
        if travel is None:
            travel = [0] * len(goals)
        if len(travel) != len(goals) or any(
            (limit.keys() != set(ARM) or sorted(limit.values()) != [TRACK_TICKS] * (len(ARM) - 1) + [APPROACH_TRIM_TICKS])
            if isinstance(limit, dict) else type(limit) is not int or limit not in (0, APPROACH_TRACK_TICKS, APPROACH_TRIM_TICKS)
            for limit in travel
        ):
            raise RuntimeError('The planner returned invalid approach tracking bounds')

        # A registered pickup hover can already contain the start, encoders
        # and motor goals in the same screened waypoint box.
        hover_entry = (pickup_hover and prepared_jaw and not resume_at and travel and travel[0]
                       and all(in_box(p, goals[0], travel[0]) for p in (first, actual, latched)))
        if not hover_entry:
            if inspect(actual, first, JOINTS) > (TRACK_TICKS if resume_at else 1):
                raise JogFallback('Measured pose moved outside the checked entry. A fresh route is required')
            entry_axes = ARM
            if phase == 'test-lift' and lift_elbow_range is not None and all(
                    lift_elbow_range[0] <= p['elbow_flex'] <= lift_elbow_range[1] for p in (first, actual, latched)):
                entry_axes = [j for j in ARM if j != 'elbow_flex']
            if inspect(latched, first, entry_axes) > TRACK_TICKS:
                raise JogFallback('The held goal differs from the checked start')

        def certified_boxes(index, *poses):
            return [i for i in range(index, sweep_box_index - 1, -1) if travel[i]
                    and all(in_box(pose, goals[i], travel[i]) for pose in poses)]

        def wait_before_elbow_tap(index, bounds, measured, held, target):
            shoulder = 'shoulder_lift'
            tolerance = tolerance_for(bounds, shoulder)
            best = abs(measured[shoulder] - held[shoulder])
            if best <= tolerance:
                return measured
            candidates = certified_boxes(index, measured, held)
            until = time.monotonic() + .9
            prior_error = None
            commanded = held
            restoring = False
            controller.emit('empty_sweep_elbow_wait', square=sweep_square, waypoint_index=index,
                            raw=measured, goal=held, next_goal=target, shoulder_tolerance_ticks=tolerance,
                            clearance_indices=candidates)
            while True:
                if not candidates or abs(measured['gripper'] - held['gripper']) > TRACK_TICKS:
                    raise JogFallback('Feedback left the checked sweep clearance box while waiting for shoulder lift')
                error = abs(measured[shoulder] - held[shoulder])
                if error <= tolerance and commanded == held:
                    controller.emit('empty_sweep_elbow_wait_complete', square=sweep_square, waypoint_index=index,
                                    raw=measured, goal=held, clearance_index=candidates[0])
                    return measured
                now = time.monotonic()
                if error < best:
                    best, until = error, now + .9
                if now >= until:
                    reason = f'Shoulder lift {measured[shoulder]}→{held[shoulder]} did not settle before elbow tap'
                    controller.emit('empty_sweep_tracking_stop', square=sweep_square, waypoint_index=index,
                                    joint=shoulder, reason=reason, raw=measured, goal=held, waypoint=target)
                    raise JogFallback(reason)
                if commanded != held and (error <= tolerance or restoring):
                    restoring = True
                    delta = max(-ARM_TAP_TICKS, min(ARM_TAP_TICKS, held[shoulder] - commanded[shoulder]))
                    commanded = commanded | {shoulder: commanded[shoulder] + delta}
                    fresh_tap(controller, commanded, measured, cycle)
                    if commanded == held:
                        restoring = False
                        controller.emit('empty_sweep_shoulder_tap_restored', square=sweep_square, waypoint_index=index,
                                        raw=measured, goal=held)
                elif (error == prior_error and 'shoulder_lift' in clearance_joints
                      and last_shoulder_tap is not None and last_shoulder_tap[1] == held[shoulder]
                      and (held[shoulder] - measured[shoulder]) * (held[shoulder] - last_shoulder_tap[0]) > 0):
                    direction = 1 if held[shoulder] > measured[shoulder] else -1
                    overshoot = direction * STALL_OVERSHOOT_TICKS
                    restore_extreme = held | {shoulder: held[shoulder] - overshoot}
                    for size in range(ARM_TAP_TICKS if commanded == held else 1, 0, -1):
                        lead = commanded | {shoulder: commanded[shoulder] + direction * size}
                        extreme = lead | {shoulder: lead[shoulder] + overshoot}
                        # Leave the existing overshoot margin on both the tap and the restore.
                        checked = [i for i in candidates if inside(extreme, goals[i], travel[i])
                                   and inside(restore_extreme, goals[i], travel[i])]
                        if not checked:
                            continue
                        fresh_tap(controller, lead, measured, cycle)
                        candidates, commanded = checked, lead
                        controller.emit('empty_sweep_shoulder_tap', square=sweep_square, waypoint_index=index,
                                        raw=measured, goal=lead, planned_goal=held, clearance_indices=checked,
                                        tap_ticks=direction * size)
                        break
                    else:
                        controller.emit('empty_sweep_shoulder_tap_blocked', square=sweep_square, waypoint_index=index,
                                        raw=measured, goal=held, clearance_indices=candidates)
                prior_error = error
                measured, _ = cycle()
                candidates = [i for i in candidates if inside(measured, goals[i], travel[i])]

        def clearance_step(index, bounds, measured, held, target, reorder_anchor=None):
            nonlocal last_shoulder_tap
            if (abs(measured['gripper'] - target['gripper']) > travel_jaw_ticks
                    or any(abs(measured[j] - target[j]) > tolerance_for(bounds, j)
                           for j in ARM if j not in clearance_joints)):
                return None
            # Freeze the certificates before sending. Each candidate by itself
            # covers the measured start and the whole single-joint goal step,
            # including when the step was reordered inside an earlier box.
            responses = [tap_response_edge(measured, j, target[j] - held[j])
                         for j in ARM if target[j] != held[j]] if pickup_hover else []
            candidates = certified_boxes(index, measured, held, target, *responses)
            if not candidates:
                return None
            with sweep_tracking(controller) if pickup_hover else nullcontext():
                fresh_tap(controller, target, measured, cycle)
                after, _ = cycle()
            checked = next((i for i in candidates if in_box(after, goals[i], travel[i])), None)
            if checked is None or abs(after['gripper'] - target['gripper']) > travel_jaw_ticks:
                violations = {i: {j: [after[j], goals[i][j] - tolerance_for(travel[i], j),
                                           goals[i][j] + tolerance_for(travel[i], j)]
                                  for j in ARM if abs(after[j] - goals[i][j]) > tolerance_for(travel[i], j)}
                              for i in candidates}
                if abs(after['gripper'] - target['gripper']) > travel_jaw_ticks:
                    for joints in violations.values():
                        joints['gripper'] = [after['gripper'], target['gripper'] - travel_jaw_ticks,
                                             target['gripper'] + travel_jaw_ticks]
                controller.emit('pickup_hover_clearance_exit' if pickup_hover else 'empty_sweep_clearance_exit', square=sweep_square, waypoint_index=index,
                                raw=measured, after=after, held=held, goal=target, violations=violations)
                raise JogFallback('Feedback left the checked sweep clearance box')
            if held['shoulder_lift'] != target['shoulder_lift']:
                last_shoulder_tap = (held['shoulder_lift'], target['shoulder_lift'])
            if coarse_joint_order:
                for joint in ARM:
                    if target[joint] == held[joint]:
                        continue
                    direction = 1 if target[joint] > held[joint] else -1
                    key = (joint, direction)
                    observed_lead[key] = max(observed_lead.get(key, 0), direction * (after[joint] - target[joint]))
                    break
            lagging = sorted(j for j in clearance_joints
                             if abs(measured[j] - target[j]) > tolerance_for(bounds, j))
            if lagging or checked != index or reorder_anchor is not None and checked != reorder_anchor:
                controller.emit('pickup_hover_clearance_step' if pickup_hover else 'empty_sweep_clearance_step', square=sweep_square, raw=measured, after=after,
                                goal=target, clearance_anchor=goals[checked], clearance_index=checked,
                                waypoint_index=index, lagging=lagging, reorder_anchor_index=reorder_anchor,
                                clearance_candidates=candidates)
            return after, checked

        def coarse_block(index, start, measured, bounds):
            # Reorder only within one already-active box. Preserve each joint's tap order,
            # the exact block endpoint, and the separately scored square and entry endpoints.
            box = sweep_box_index
            if (not bounds or bounds != travel[box] or not inside(start, goals[box], travel[box])
                    or not inside(measured, goals[box], travel[box])):
                return {}
            block = []
            prior = start
            for i in range(index, min(index + len(ARM), len(goals))):
                target = goals[i]
                if (travel[i] != bounds or not inside(target, goals[box], travel[box])
                        or target['gripper'] != start['gripper']):
                    break
                changed = [joint for joint in ARM if target[joint] != prior[joint]]
                if len(changed) != 1 or inspect(target, prior) > ARM_TAP_TICKS:
                    break
                joint, = changed
                block.append((joint, target[joint]))
                prior = target
                if i in square_ends or i == empty_sweep.get('entry_index'):
                    break
            ordered = sorted(block, key=lambda tap: ARM.index(tap[0]))
            if ordered == block:
                return {}
            queued = {}
            target = start
            projected = measured
            for i, (joint, tick) in enumerate(ordered, index):
                prior = target
                target = target | {joint: tick}
                delta = tick - prior[joint]
                direction = 1 if delta > 0 else -1
                next_sample = projected | {joint: projected[joint] + delta}
                lead = observed_lead.get((joint, direction), 0)
                extreme = next_sample | {joint: tick + direction * lead}
                # Preview the reordered tap with the current encoder offset and
                # the largest directional lead observed so far on this run.
                # An inconclusive preview leaves the planner order in place.
                if not certified_boxes(i, projected, prior, target, next_sample, extreme):
                    controller.emit('empty_sweep_coarse_order_deferred', square=sweep_square,
                                    waypoint_index=index, predicted_waypoint=i, joint=joint,
                                    raw=measured, target=target, projected=next_sample,
                                    observed_lead_ticks=lead)
                    return {}
                queued[i] = (target, box)
                projected = next_sample
            controller.emit('empty_sweep_coarse_order', square=sweep_square, waypoint_index=index,
                            clearance_index=box, original=[joint for joint, _ in block],
                            ordered=[joint for joint, _ in ordered])
            return queued

        queued = {}
        for index, (waypoint, bounds) in enumerate(zip(goals[resume_at:], travel[resume_at:], strict=True), resume_at):
            if square_ends is not None and (index == 0 or index - 1 in square_ends):
                visit = next(visit for end, visit in square_ends.items() if end >= index)
                sweep_square = visit['square']
                controller.emit('empty_sweep_leg_started', **visit)
            if (set(waypoint) != set(JOINTS) or any(type(v) is not int for v in waypoint.values())
                    or sum(waypoint[j] != previous[j] for j in JOINTS) > 1
                    or inspect(waypoint, previous) > ARM_TAP_TICKS
                    or abs(waypoint['gripper'] - previous['gripper']) > JAW_TAP_TICKS):
                raise RuntimeError('The planner returned a discontinuous waypoint')
            if coarse_joint_order and clearance_joints and square_ends and not queued and travel_anchor is not None:
                if controller.raw(controller.goal) == previous:
                    queued = coarse_block(index, previous, actual, bounds)
            motion_waypoint, common_box = queued.pop(index, (waypoint, None))
            previous = waypoint
            goal = motion_waypoint if jaw_moves and not prepared_jaw else motion_waypoint | {'gripper': jaw_stationary}
            if clamp_entry_window is not None:
                # The close starts from the measured aperture. Keep an existing
                # narrower holding goal until the closing route reaches it.
                goal = goal | {'gripper': min(goal['gripper'], jaw_stationary)}
            if lift_elbow_range is not None:
                if goal['elbow_flex'] != first['elbow_flex'] or controller.raw(controller.goal)['elbow_flex'] != result['held_elbow']:
                    raise JogFallback('Elbow target changed on the shoulder-only test lift')
                goal = goal | {'elbow_flex': result['held_elbow']}
            # The seed and a loaded jaw can have a small checked offset from the
            # measured start. Walk to that start without growing the offset.
            while True:
                latched = controller.raw(controller.goal)
                next_goal = dict(latched)
                for joint in JOINTS:
                    if goal[joint] == latched[joint]:
                        continue
                    step = JAW_TAP_TICKS if joint == 'gripper' else ARM_TAP_TICKS
                    next_goal[joint] += max(-step, min(step, goal[joint] - latched[joint]))
                    break
                use_lead = allow_lead and bounds and next_goal == goal and goal['gripper'] == latched['gripper']
                if pickup_hover and (any(next_goal[j] != latched[j] for j in ARM)
                                     or hover_tip and next_goal == latched and index == len(goals)-1 and bounds):
                    if goal['gripper'] != latched['gripper'] or (
                            not prepared_jaw and goal['gripper'] != goals[-1]['gripper']):
                        raise JogFallback('Open pickup hover tap lacks a checked open-jaw path')
                    if opening_from is not None:
                        actual = wait_near(latched, jaw_moves=True, jaw_ticks=travel_jaw_ticks, opening_from=opening_from)
                        opening_from = None
                    # Once the open tip is near the hover, try the descent from
                    # the encoders. Its path check includes the piece and board.
                    holds = certified_boxes(index, actual, latched)
                    near_hover = hover_tip is not None and grasp_pose_error(
                        controller, actual, np.asarray([hover_tip['local_m']]),
                        np.asarray([hover_tip['target_base_m']])) <= D4_HOVER_RADIUS_M
                    if (not tried_measured_descent and holds and (
                        near_hover or next_goal['elbow_flex'] != latched['elbow_flex']
                        or abs(next_goal['shoulder_lift'] - actual['shoulder_lift']) > tolerance_for(bounds, 'shoulder_lift')
                    )):
                        tried_measured_descent = True
                        box = holds[0]
                        hover_hold = (goals[box], travel[box], latched)
                        preview = plan_motion(context | dict(phase='descend', start=actual),
                                             output / 'hover-descent-check', cycle, optional_route=True)
                        actual, _ = cycle()
                        if preview is not None:
                            spec = preview['descent_range']
                            row = spec['clearance_rows'][0]
                            live_entry = isinstance(row, dict) and 'path_rows_m' in row
                            # A checked entry allows the descent to start. Grasp
                            # precision is evaluated on actual near-piece feedback.
                            if ((live_entry or (inspect(actual, preview['start'], JOINTS) <= 1
                                                and inspect(actual, latched) <= APPROACH_TRIM_TICKS))
                                    and descent_box_covers(preview['goals'][0], row, preview['start'], actual, latched,
                                                           jaw_ticks=spec.get('jaw_ticks', TRACK_TICKS))):
                                controller.emit('pickup_hover_for_descent', raw=actual, goal=latched,
                                                clearance_index=box, waypoint_index=index, nominal_end=False)
                                return actual
                        hover_hold = None
                    checked = clearance_step(index, bounds, actual, latched, next_goal) if bounds else None
                    if checked is None:
                        holds = certified_boxes(index, actual, latched)
                        if not holds:
                            raise JogFallback('Open pickup hover left the checked path')
                        sweep_box_index = holds[0]
                    else:
                        actual, sweep_box_index = checked
                    if checked is None or index == len(goals) - 1 and next_goal == goal:
                        # The next phase plans from encoders with the knight present.
                        # Keep this box live during consent and the planner subprocess.
                        held = controller.raw(controller.goal)
                        hover_hold = (goals[sweep_box_index], travel[sweep_box_index], held)
                        controller.emit('pickup_hover_for_descent', raw=actual, goal=held,
                                        clearance_index=sweep_box_index, waypoint_index=index,
                                        nominal_end=checked is not None)
                        return actual
                    if next_goal == goal:
                        break
                    continue
                if travel_anchor is not None and (not use_lead or any(
                    tolerance_for(bounds, j) < tolerance_for(travel_anchor[1], j) for j in ARM
                )):
                    # Preserve the settle into a narrower certificate. When the next
                    # waypoint has no box, verify the last box without an extra settle.
                    anchor, allowed = travel_anchor
                    actual = settle_travel(anchor, actual, allowed,
                                           continue_in_box=use_certified_tracking and not bounds)
                    travel_anchor = None
                    sweep_box_index = index
                    continue  # Recompute the step from any corrected hold goals.
                if phase == 'clamp' and next_goal['gripper'] < latched['gripper']:
                    next_goal, actual, clamped = close_tap(next_goal, actual, first['gripper'], goals[-1]['gripper'])
                    if clamped:
                        return actual
                elif next_goal['gripper'] > latched['gripper'] and inspect(next_goal, latched) == 0:
                    # Empty approach and release can take up jaw backlash while
                    # the arm holds. Check the next target before writing it and
                    # settle the endpoint before allowing any arm movement.
                    actual = wait_near(next_goal, jaw_moves=True, jaw_ticks=OPENING_TRACK_TICKS)
                    fresh_tap(controller, next_goal, actual, cycle)
                    if opening_from is None:
                        opening_from = latched['gripper']
                elif use_lead:
                    if opening_from is not None:
                        actual = wait_near(latched, jaw_moves=True, opening_from=opening_from)
                        opening_from = None
                    if clearance_joints:
                        if (coarse_joint_order or sweep_square == 'b8') and next_goal['elbow_flex'] != latched['elbow_flex']:
                            actual = wait_before_elbow_tap(index, bounds, actual, latched, next_goal)
                        checked = clearance_step(index, bounds, actual, latched, next_goal, common_box)
                        if checked is not None:
                            actual, sweep_box_index = checked
                            travel_anchor = (goals[sweep_box_index], travel[sweep_box_index])
                            break
                        if common_box is not None:
                            raise JogFallback('Ordered tap failed the checked sweep clearance or tracking check')
                    if not inside(actual, next_goal, bounds) and travel_anchor is not None:
                        anchor, allowed = travel_anchor
                        if any(tolerance_for(allowed, j) > TRACK_TICKS for j in ARM):
                            actual = settle_travel(anchor, actual, allowed, next_waypoint=next_goal, next_bounds=bounds)
                            continue  # Correction can change the current latched goal.
                    if (not inside(actual, next_goal, bounds)
                            or abs(actual['gripper'] - next_goal['gripper']) > TRACK_TICKS):
                        actual = wait_near(next_goal, jaw_moves=True, arm_ticks=bounds)
                    if clearance_joints:
                        checked = clearance_step(index, bounds, actual, latched, next_goal)
                        if checked is None:
                            raise JogFallback('No checked sweep clearance box contains the proposed step')
                        actual, sweep_box_index = checked
                        travel_anchor = (goals[sweep_box_index], travel[sweep_box_index])
                        break
                    fresh_tap(controller, next_goal, actual, cycle)
                    actual = wait_near(next_goal, jaw_moves=True, arm_ticks=bounds, pause_ticks=bounds,
                                       trim_ticks=bounds if use_certified_tracking else 0)
                    travel_anchor = (next_goal, bounds)
                else:
                    if opening_from is not None:
                        actual = wait_near(latched, jaw_moves=True, opening_from=opening_from)
                        opening_from = None
                    with sweep_tracking(controller) if lift_shoulder_range is not None else nullcontext():
                        fresh_tap(controller, next_goal, actual, cycle)
                    if use_certified_tracking:
                        # This tap has no applicable waypoint box. Read guarded feedback
                        # before advancing without the additional waypoint settle check.
                        actual, _ = cycle()
                    else:
                        opening_offset = phase == 'open' and actual['gripper'] > next_goal['gripper']
                        window = clamp_entry_window if next_goal['gripper'] == jaw_stationary else None
                        actual = wait_near(next_goal, jaw_moves=jaw_moves and not opening_offset,
                                           jaw_ticks=OPENING_TRACK_TICKS if window else TRACK_TICKS, jaw_window=window)
                if next_goal == goal:
                    break
            if empty_sweep is not None and index == empty_sweep.get('entry_index'):
                controller.emit('empty_sweep_elbow_held_entry', raw=actual, goal=waypoint,
                                height_mm=empty_sweep['entry_height_mm'])
            if square_ends is not None and index in square_ends:
                held = controller.raw(controller.goal)
                final_range = index == len(goals) - 1 and bool(bounds) and not settle_at_b8
                candidates = (certified_boxes(index, actual, held)
                              if clearance_joints and travel_anchor is not None else ())
                actual, _ = cycle()
                if abs(actual['gripper'] - waypoint['gripper']) > TRACK_TICKS:
                    raise JogFallback('Gripper drifted outside the checked square endpoint')
                reached = inside(actual, waypoint, bounds or TRACK_TICKS)
                arrival_data = {}
                if clearance_joints and travel_anchor is not None:
                    checked = next((i for i in candidates if inside(actual, goals[i], travel[i])), None)
                    if checked is None:
                        raise JogFallback('Feedback left the checked sweep clearance box at square endpoint')
                    sweep_box_index = checked
                    travel_anchor = (goals[checked], travel[checked])
                    if not reached:
                        arrival_data = dict(clearance_index=checked, clearance_anchor=goals[checked],
                                            arrival_tolerance_ticks=bounds or TRACK_TICKS)
                elif not reached:
                    raise JogFallback('Arm drifted outside the checked square endpoint')
                if final_range:
                    if controller.raw(controller.goal) != held or not in_box(held, waypoint, bounds):
                        raise JogFallback('The final sweep hold is outside the checked endpoint or its goal changed')
                    arrival_data.update(final_checkpoint=True, arrival_tolerance_ticks=bounds, held_goal=held)
                error = {joint: waypoint[joint] - actual[joint] for joint in JOINTS}
                event = 'empty_sweep_arrival' if reached else 'empty_sweep_arrival_miss'
                if not controller.emit(event, **square_ends[index], raw=actual, goal=waypoint,
                                       error_ticks=error, **arrival_data):
                    raise JogFallback('Both fresh camera frames are required at each square')
                if final_range:
                    if not reached:
                        raise JogFallback('The final sweep checkpoint missed its arrival tolerance')
                    # The guarded endpoint read and camera check finish this sweep.
                    # There is no following motion that needs a tighter joint match.
                    return actual
                if settle_at_b8 and index == len(goals) - 1:
                    if sweep_square != 'b8' or not bounds or not reached or travel_anchor is None:
                        raise JogFallback('The short check requires a certified b8 arrival before settling')
                    anchor, allowed = travel_anchor
                    actual, _ = cycle()
                    if (controller.raw(controller.goal) != held or not inside(actual, anchor, allowed)
                            or abs(actual['gripper'] - waypoint['gripper']) > TRACK_TICKS):
                        raise JogFallback('Feedback left the checked b8 hold during the final settle')
                    if not inside(actual, waypoint, bounds):
                        raise JogFallback('The b8 hold exceeded its certified arrival tolerance during the final settle')
                    if not controller.emit('empty_sweep_b8_settled', square=sweep_square, waypoint_index=index,
                                           raw=actual, goal=waypoint, arrival_tolerance_ticks=bounds,
                                           clearance_index=sweep_box_index):
                        raise JogFallback('Both fresh camera frames are required at the b8 settle')
                    return actual
        if phase == 'clamp':
            if full_move:
                raise TaskCheck('Jaw reached its calibrated closing limit without a repeatable loaded stop')
            raise JogFallback('Jaw reached the archived closing limit without a repeatable loaded stop')
        if opening_from is not None:
            actual = wait_near(result['goals'][-1], jaw_moves=True, opening_from=opening_from)
        if travel_anchor is not None:
            anchor, allowed = travel_anchor
            # Descent is replanned from the settled measured hover. A verified
            # hover inside its clearance box need not match the nominal ticks.
            actual = settle_travel(anchor, actual, allowed, measured_endpoint=game_demo and phase == 'approach')
        if phase == 'open' and abs(actual['gripper'] - result['goals'][-1]['gripper']) > TRACK_TICKS:
            raise TaskCheck('Jaws did not reach the release opening')
        return actual

    def align_descent(result, actual):
        from manipulation.controller.pickup_alignment import review_open_jaws

        def stage(plan, measured, *, before_tightening=False, resume_at=0):
            bounds = plan['approach_tracking_ticks']
            split = next((i for i, cap in enumerate(bounds) if cap == 0), len(bounds))
            if before_tightening:
                split = next((i for i in range(1, split) if bounds[i] != APPROACH_TRIM_TICKS), split)
            if not 0 < split < len(bounds):
                raise JogFallback('The descent has no checked open-jaw review stage')
            prefix = plan | {'goals': plan['goals'][:split], 'approach_tracking_ticks': bounds[:split]}
            return checked_steps(prefix, measured, resume_at=resume_at), split

        def review(measured, *, select_shift):
            held = controller.raw(controller.goal)
            anchor = measured

            def poll():
                current, _ = cycle()
                if (inspect(current, anchor, JOINTS) > controller.arm.recovery.drift_ticks
                        or inspect(current, held, JOINTS) > TRACK_TICKS or controller.raw(controller.goal) != held):
                    raise JogFallback('Arm drifted during open-jaw alignment review')
                return current

            views = ('fixed', 'wrist')
            initial = {view: video.cameras[view].latest_sample for view in views}
            while True:
                actual = poll()
                pair = {view: video.cameras[view].latest_sample for view in views}
                if (all(pair[v] is not None and (initial[v] is None or pair[v][0] > initial[v][0]) for v in views)
                        and abs(pair['fixed'][1] - pair['wrist'][1]) <= .15
                        and controller.emit('automatic_pickup_alignment_review', raw=actual, select_shift=select_shift)):
                    break
            try:
                shift = review_open_jaws({view: sample[2] for view, sample in pair.items()},
                                         registration, poll, select_shift=select_shift)
            except (OSError, ValueError) as exc:
                raise JogFallback(f'Could not review alignment: {exc}') from exc
            actual = poll()
            controller.emit('automatic_pickup_alignment_selected', raw=actual, jaw_shift_mm=shift,
                            review_frames={view: sample[0] for view, sample in pair.items()})
            return actual, shift

        actual, split = stage(result, actual, before_tightening=True)
        actual, shift = review(actual, select_shift=True)
        if any(shift):
            result = plan_motion(context | dict(phase='descend', start=actual, jaw_shift_mm=shift),
                                output / 'aligned-descent', cycle)
            actual, split = stage(result, cycle()[0])
            actual, _ = review(actual, select_shift=False)
        elif result['approach_tracking_ticks'][split] != 0:
            actual, split = stage(result, actual, resume_at=split)
            actual, _ = review(actual, select_shift=False)
        return checked_steps(result, actual, resume_at=split)

    def open_from_measured_pose(result):
        nonlocal phase, loaded_raw, transit_hold, travel_checkpoint, placement_span, placement_holds
        last_high_hold = None
        loaded_at_entry = loaded_raw
        adjustments = 0
        while True:
            window = result['release_window']
            if profiled:
                # The measured piece profile commands release at its placement endpoint.
                action = None
                actual, _ = cycle()
            else:
                action, (actual, _) = placement_action(cycle, window)
            held = controller.raw(controller.goal)
            if opening_region(result, actual, held) is None:
                adjustments += 1
                result = plan_motion(context | dict(phase='open', start=actual) | held_for_phase('open'),
                                     output / f'open-feedback-{adjustments}', cycle)
                if opening_region(result, actual, held) is None:
                    path = active_path()
                    if path is None or not path(actual, held):
                        raise JoggerHandoff('Fresh release plan lacks clearance for the measured and held pose')
                    controller.emit('automatic_release_wait', raw=actual, goal=held)
                    while True:
                        fresh, _ = cycle()
                        if controller.raw(controller.goal) != held:
                            raise JogFallback('Latched goals changed during the release hold')
                        if fresh != actual:
                            break
                continue
            if action is None or action['intent'] == 'open':
                if not release_height_ok(controller, actual, window):
                    if profiled:
                        fresh, _ = cycle()
                        if (inspect(fresh, actual) > 1 or release_height_ok(controller, fresh, window)
                                or (fresh, held) == last_high_hold):
                            continue
                        # The jaws are still loaded. If settling did not reach the
                        # release height, re-enter the same checked lowering phase.
                        last_high_hold = fresh.copy(), held.copy()
                        adjustments += 1
                        phase = 'lower'
                        lower = plan_motion(context | dict(phase=phase, start=fresh) | held_for_phase(phase),
                                            output / f'lower-release-{adjustments}', cycle)
                        transit_hold = None
                        actual, transit_hold = transit_steps(controller, lower, cycle()[0], cycle,
                            replan_hold=replan_powered_hold, refine_carry=refine_carry)
                        travel_checkpoint = transit_hold, 'lower'
                        phase = 'open'
                        result = plan_motion(context | dict(phase=phase, start=actual) | held_for_phase(phase),
                                             output / f'open-after-lower-{adjustments}', cycle)
                    continue
                previous = actual.copy()
                confirmed, _ = cycle()
                if not stable_release_read(controller, previous, confirmed, window) or not decision_current(action):
                    continue

                if contact is not None:
                    message = ('Confirm the piece is upright and supported for ACT release.' if contact.policies.mode == 'act'
                               else 'Confirm the piece is upright and supported. Enter to authorize operator release.')
                    supported = confirm(message, require_operator=True)
                    if not stable_release_read(controller, confirmed, supported, window) or opening_region(result, supported, held) is None:
                        continue
                    ready, action = contact.release(cycle, decision_current)
                    confirmed, _ = cycle()
                    if (not ready or not stable_release_read(controller, supported, confirmed, window)
                            or opening_region(result, confirmed, held) is None):
                        continue

                def first_open_current(sample):
                    return decision_current(action) and (sample == confirmed or
                        stable_release_read(controller, confirmed, sample, window))

                previous_hold = transit_hold
                previous_placement, placement_holds = placement_holds, []
                loaded_raw = None
                transit_hold = None
                try:
                    # At a sagged set-down, leave room to withdraw the fixed finger.
                    # Finish the profiled, checked jaw stroke with the arm goals latched.
                    opening = result
                    if (profiled and round_trip_profile(trial['piece'])['place'].get('finish_open_stroke_on_sag')
                            and sagged_into_release_window(controller, confirmed, held, window)):
                        opening = result | {'finish_open_stroke': True}
                    opened, region = transit_steps(controller, opening, confirmed, cycle,
                                                  first_open_current=first_open_current)
                except RecheckTap:
                    if contact is not None:
                        contact.record('open', 'dispatch vetoed', confirmed)
                    transit_hold = previous_hold
                    placement_holds = previous_placement
                    loaded_raw = loaded_at_entry
                    continue
                if contact is not None:
                    contact.record('open', 'opened', opened, command=controller.raw(controller.goal))
                context['before_open'] = confirmed
                controller.emit('automatic_release_confirmed', previous=previous, raw=confirmed)
                return opened, region
            if action['intent'] != 'hold':
                raise JoggerHandoff('Placement ACT did not authorize a release in range')
            adjustment = release_hold_tap(controller, profile, result, actual, held, action)
            if adjustment is not None:
                if adjustments >= 12 and not trial.get('square_transfer'):
                    raise JoggerHandoff('Placement exhausted its screened adjustment budget')
                goal, region = adjustment
                try:
                    fresh_tap(controller, goal, actual, cycle,
                              contains=lambda *p: descent_box_covers(*region, *p, jaw_ticks=OPENING_TRACK_TICKS),
                              decision_current=lambda: decision_current(action))
                except RecheckTap as refresh:
                    actual = refresh.actual
                    continue
                adjustments += 1
                placement_holds = [(*region, goal)]
                placement_span = tuple({j: f(actual[j], held[j], goal[j]) for j in JOINTS} for f in (min, max))
                transit_hold = None
                actual, _ = cycle()
                # A policy adjustment changes the arm goal that will stay latched
                # throughout jaw opening. Recheck that path before the next decision.
                result = plan_motion(context | dict(phase='open', start=actual) | held_for_phase('open'),
                                    output / f'open-adjustment-{adjustments}', cycle)
                actual, _ = cycle()

    context = dict(trial=trial, registration=registration, calibration=hardware['calibration'],
                   profile=profile, limits=controller.limits)
    if aligned_pickup:
        context['aligned_d4_pickup'] = True
    if act_close is not None:
        if not aligned_pickup:
            raise ValueError('The from-above ACT close requires the aligned d4 pickup limits')
        context['d4_from_above'] = True
    if full_move:
        if (act_close is None or act_place is None or not game_demo
                or not trial.get('square_transfer') and trial['destination'] != 'b5'):
            raise ValueError('The full b5 move requires both the pickup and placement policies')
        if not trial.get('square_transfer'):
            context['d4_b5_move'] = True
    planner = PhasePlanner()
    jog_owns_planner = False

    def plan_motion(request, directory, poll, **options):
        requested_phase = request['phase']
        if (checked_move and requested_phase in POST_LIFT_PHASES
                or profiled and requested_phase in ('descend', 'descend-clearance')):
            options['planner_session'] = planner
        elif (act_close is not None and trial.get('square_transfer') and 'jaw_shift_mm' not in request
              and requested_phase in ('descend', 'grasp-correction')):
            options['descent_planner'] = planner
        return plan_phase(request, directory, poll, **options)

    try:
        if empty_sweep is not None:
            phase = 'approach'
            ends = {visit['index']: visit for visit in empty_sweep['visits']}
            checked_steps(empty_sweep, cycle()[0], square_ends=ends)
            return 0
        phases = [p for p in PHASES if p[0] in ('clamp', 'test-lift')] if aligned_pickup else PHASES
        if act_close is not None:
            phases = PHASES if full_move else PHASES[:4]
        if trial.get('square_transfer') or trial.get('profiled_square_transfer'):
            phases = SQUARE_PHASES
        if trial.get('bench_pickup_only'):
            if contact is None or not profiled or after_withdraw is not None:
                raise ValueError('Pickup-only requires a supervised single-piece bench trial')
            phases = phases[:next(i for i, p in enumerate(phases) if p[0] == 'test-lift') + 1]
        if placement_restart is not None:
            if not full_move or not review_b5_wrist:
                raise ValueError('Placement restart requires a supervised destination wrist review')
            context.update(clamped_at=placement_restart['clamped_at'], clamp_registration=placement_restart['registration'])
            loaded_raw = placement_restart['loaded_jaw']
            loaded_goal = controller.raw(controller.goal)['gripper']
            opened_width = placement_restart.get('opened_width')
            phases = [p for p in phases if p[0] in ('lower', 'open', 'withdraw', 'observe-end')]
        if withdrawal_restart is not None:
            if not full_move or placement_restart is not None or not trial.get('square_transfer'):
                raise ValueError('Withdrawal restart requires a released square transfer')
            for key in ('clamped_at', 'clamp_registration', 'before_open'):
                context[key] = withdrawal_restart[key]
            sized_window = withdrawal_restart['opening_window']
            phases = [p for p in SQUARE_PHASES if p[0] in ('withdraw', 'observe-end')]
        for phase, prompt in phases:
            if contact is not None:
                contact.phase = phase
                contact.action = None
            handoff = profiled or full_move and (phase in ('clamp', 'carry', 'open') or phase == 'test-lift' and has_loaded_lift())
            if phase == 'test-lift' and grasp_hold is not None:
                handoff = False  # prepare_lift owns its correction and any interrupted tap.
                actual = grasp_hold.prepare_lift(controller, cycle)
                handoff = True
            else:
                actual, _ = cycle()
            if aligned_pickup and phase not in OBSERVATION_PHASES:
                source = trial.get('source', 'd4')
                destination = trial.get('destination', 'b5')
                message = {'approach': f'Hands clear. Enter to size the empty jaws and align above {source}.',
                           'descend': 'Check the fixed pad will pass beside the head and the moving pad is clear. Enter to descend.',
                           'clamp': 'Check both pads flank the body and clear the board. Enter for automatic close.',
                           'test-lift': f'Check the knight is upright between both pads with its base still seated on {source}. Enter for the 4 mm lift.',
                           'carry': f'Verify the knight lifted clear and is still held upright. Enter to carry to {destination}.',
                           'lower': f'Check the knight is over empty {destination} with visible air below its base. Enter for centering and placement ACT.',
                           'open': f'Verify the knight is upright and supported on {destination}. Enter for ACT release.',
                           'withdraw': f'Verify the knight is free of both pads and upright on {destination}. Enter to withdraw.'}[phase]
                actual = confirm(message, pickup_hold=actual)
            elif contact is not None and phase == 'clamp':
                actual = confirm('Verify both pads straddle the piece and clear the board. Enter for supervised ACT close.',
                                 require_operator=True)
                contact.record(phase, 'operator confirmed straddle', actual)
            elif game_demo and not checked_move and phase == 'clamp':
                next_action = 'close and test the lift' if review_test_lift else 'close, lift, carry and place'
                actual = confirm('Verify the pads straddle the piece and the destination and path are clear. '
                                 f'Enter to {next_action}.', pickup_hold=actual)
            if profiled and phase == 'clamp':
                straddle = actual.copy()
            print(f'Checking {phase} from the measured pose…', flush=True)
            for attempt in count():
                revision = path_revision
                def plan_poll():
                    reading = cycle()
                    if revision != path_revision:
                        raise RecheckTap(reading[0])
                    return reading
                if phase == 'test-lift' and loaded_elbow is not None:
                    context['clamped_at'] = actual.copy()
                    context['held_elbow'] = controller.raw(controller.goal)['elbow_flex']
                directory = output / (phase if not attempt else f'{phase}-handoff-{attempt}')
                try:
                    result = plan_motion(context | dict(phase=phase, start=actual) | held_for_phase(phase),
                                         directory, plan_poll if handoff else cycle)
                    if handoff:
                        actual, _ = plan_poll()
                        if profiled and needs_fresh_start(result, actual):
                            raise RecheckTap(actual)
                        if profiled and phase == 'clamp':
                            held = controller.raw(controller.goal)
                            grasp_hold = profiled_grasp_hold(result)
                            transit_hold = None  # The screened clamp stroke now owns the hold.
                            if not grasp_hold.contains(actual, held):
                                if not grasp_hold.clearance(actual, held):
                                    raise JoggerHandoff('Clamping entry lacks clearance for the measured and held pose')
                                miss = placement_guards.CheckedPathDeparture(actual, held)
                                actual = grasp_hold.recover_close(controller, miss, cycle, before_close=True)
                                if held != controller.raw(controller.goal):
                                    raise RecheckTap(actual)  # Screen the jaw stroke around the corrected arm.
                        if phase == 'test-lift' and actual != result['start']:
                            held = controller.raw(controller.goal)
                            if not any(descent_box_covers(a, c, actual, held) for a, c in result.get('lift_regions', ())):
                                raise RecheckTap(actual)
                    break
                except RecheckTap as refresh:
                    if not handoff:
                        raise
                    actual = refresh.actual
                    controller.emit('automatic_handoff_replan', phase=phase, raw=actual,
                                    goal=controller.raw(controller.goal))
            if checked_move and phase == 'withdraw':
                withdrawal_route = result
                withdrawal_open_limit = max(withdrawal_open_limit, result.get('withdraw_open_limit', 0))
            if phase == 'lower' and transit_hold is not None and isinstance(transit_hold[1], dict):
                # The carry ends here. Hold using the R32 landing region already
                # verified by the lower planner for this start and latched goal.
                held = result['held_start']
                regions = ((result['start'], result['transit_clearance_rows'][0]),
                           (result['landing_centers'][0], result['landing_rows'][0]))
                transit_hold = landing_hold(result['start'], held, regions)
                if transit_hold is None:
                    raise JogFallback('Measured and latched landing start lack common clearance')
                if full_move:
                    act_started = False
                    spec = result['placement_window']
                    placement_holds = [(*region, held) for region in regions]
                    placement_span = tuple({j: f(result['start'][j], held[j]) for j in JOINTS}
                                           for f in (min, max))
                    transit_hold = None
            live_lift = phase == 'test-lift' and has_loaded_lift()
            if phase == 'test-lift' and loaded_elbow is not None and not live_lift:
                if result.get('held_elbow') != context['held_elbow'] or 'lift_elbow_range' not in result:
                    raise JogFallback('Missing clearance check for the held pickup elbow')
                lift_elbow_range = result['lift_elbow_range']
                if full_move:
                    lift_shoulder_range = sorted((result['start']['shoulder_lift'], result['goals'][-1]['shoulder_lift']))
            if not handoff:
                actual = cycle()[0] if game_demo else confirm(prompt)
            handoff = False
            if phase in ('approach', 'observe-start') and transit_hold is not None:
                # The previous phase owns the hold through planning. The new
                # route checks the measured and latched poses for its first tap.
                transit_hold = None
            if phase == 'approach' and 'jaw_setup' in result:
                for attempt in count():
                    if 'jaw_setup' in result:
                        transit_hold = None  # The sizing plan checks its own entry before writing.
                        actual, transit_hold = transit_steps(controller, result['jaw_setup'], actual, cycle)
                        controller.emit('automatic_jaw_sized', phase=phase, raw=actual,
                                        opening_window=result['opening_window'])
                    directory = output / ('approach-sized' if not attempt else f'approach-sized-{attempt}')
                    result = plan_motion(context | dict(phase=phase, start=actual), directory, cycle)
                    actual, _ = cycle()
                    if profiled and ('jaw_setup' in result or needs_fresh_start(result, actual)):
                        # A changed jaw or arm position needs a fresh sized route.
                        continue
                    transit_hold = None
                    if 'jaw_setup' in result:
                        raise JoggerHandoff('Measured opening changed during approach planning')
                    break
            if phase == 'approach' and 'opening_window' in result:
                pickup_hover_spec = result.get('pickup_hover')
                sized_window = result['opening_window']
                if not sized_window[0] <= actual['gripper'] <= sized_window[1]:
                    raise JoggerHandoff('Approach start no longer has the measured rook opening')
            if phase == 'open' and not checked_move:
                placement_holds.clear()
                context['before_open'] = actual
                loaded_raw = None
            if act_close is not None and phase == 'descend':
                if (hover_hold is not None or transit_hold is not None) and inspect(actual, result['start'], JOINTS) > 1:
                    result = plan_motion(context | dict(phase=phase, start=actual), output / 'descend-refreshed', cycle)
                    actual, _ = cycle()
                if hover_hold is not None:
                    anchor, bounds, held = hover_hold
                    hover_hold = None
                    # Check normal motor tracking on a fresh read before the
                    # first descent command, while still inside the hover box.
                    actual, _ = cycle()
                    if controller.raw(controller.goal) != held or not in_box(actual, anchor, bounds):
                        raise JogFallback('Open pickup hover shifted at descent entry')
                transit_hold = None  # The descent now checks its own contact envelope.
                def screen_correction(measured, held, attempt, **options):
                    request = context | dict(phase='grasp-correction', start=measured, held=held) | options
                    directory = output / f'grasp-correction-{attempt}'
                    path = getattr(controller, 'path_contains', None)
                    poll = (lambda: feedback_cycle(return_check=path)) if getattr(path, 'read_only', False) else cycle
                    if 'rank_spans' in options:
                        return plan_motion(request, directory, poll, optional_route=True,
                                          optional_seconds=PICKUP_RANK_SCREEN_SECONDS)
                    if 'span' in options:
                        return plan_motion(request, directory, poll, optional_route=True)
                    return plan_motion(request, directory, poll)

                actual = descend_to_range(controller, result, actual, cycle, sweep_travel=full_move,
                                          screen_correction=screen_correction,
                                          **({'on_grasp_hold': keep_grasp_hold} if full_move else {}))
                planner.close()
                descent_plan = result
            elif full_move and phase == 'lower':
                act_started = False
                last_screen = None
                spec = result['placement_window']
                taps = 0
                for attempt in count():
                    geometry = placement_geometry(controller, actual, spec, hover=True)
                    held = controller.raw(controller.goal)
                    proposed = None
                    accepted = at_b5_hover(geometry, knight_heading_deg(held_board_pose(controller, actual, spec)))
                    if not act_started and not accepted:
                        proposed = b5_tap(controller, profile, result, actual, held)
                    action = None
                    if act_started or (proposed is None and accepted):
                        if not act_started:
                            # Recheck at the policy observation, including after camera reconnects.
                            reviewed_pose = None
                            def hover_poll():
                                sample, event = cycle()
                                if reviewed_pose is not None and (
                                        inspect(sample, reviewed_pose) > controller.arm.recovery.drift_ticks
                                        or wrist.connection_generation != generation):
                                    raise HoverShifted
                                if not at_b5_hover(placement_geometry(controller, sample, spec, hover=True),
                                                   knight_heading_deg(held_board_pose(controller, sample, spec))):
                                    raise HoverShifted
                                return sample, event
                            try:
                                if review_b5_wrist:
                                    import cv2
                                    wrist = video.cameras['wrist']
                                    while True:
                                        reviewed, _ = hover_poll()
                                        sample = wrist.latest_sample
                                        if sample is not None and time.monotonic() - (wrist.origin + sample[1]) <= .15:
                                            break
                                    frame, _, image = sample
                                    reviewed_pose = reviewed.copy()
                                    generation = wrist.connection_generation
                                    path = output / f'{destination}-hover-wrist-{frame}.png'
                                    if not cv2.imwrite(str(path), image):
                                        raise JoggerHandoff('Could not save the destination wrist inspection frame')
                                    low, high, radius, _ = placement_geometry(controller, reviewed, spec, hover=True)
                                    controller.emit('b5_wrist_review', wrist_frame=frame, raw=reviewed,
                                                    center_error_mm=1000 * radius, base_gap_mm=[1000 * low, 1000 * high],
                                                    heading_deg=knight_heading_deg(held_board_pose(controller, reviewed, spec)))
                                    print('Inspect the wrist image on the bench screen. Click “Centered and facing rank 8 — lower with ACT” '
                                          'when ready. S in this terminal stops.', flush=True)
                                    keys.terminal.discard_pending()
                                    panel = subprocess.Popen([sys.executable, '-m', 'manipulation.controller.b5_wrist_review', str(path), destination])
                                    try:
                                        while True:
                                            current, _ = hover_poll()
                                            decision = panel.poll()
                                            if decision is None:
                                                continue
                                            if decision == 1:
                                                raise InterruptedError('Stopped in the local destination wrist review')
                                            if decision != 0:
                                                raise JoggerHandoff('Local destination wrist review closed without approval')
                                            controller.emit('b5_wrist_review_confirmed', wrist_frame=frame, raw=current)
                                            break
                                    finally:
                                        if panel.poll() is None:
                                            panel.terminate()
                                        panel.wait()
                                action, (actual, _) = placement_action(hover_poll, spec)
                            except HoverShifted:
                                actual, _ = cycle()
                                continue
                            low, high, radius, _ = placement_geometry(controller, actual, spec, hover=True)
                            controller.emit('automatic_placement_act_handoff', phase=phase, raw=actual,
                                            center_error_mm=1000 * radius, base_gap_mm=[1000 * low, 1000 * high],
                                            heading_deg=knight_heading_deg(held_board_pose(controller, actual, spec)))
                            act_started = True
                        else:
                            action, (actual, _) = placement_action(cycle, spec)
                        # The height ceiling permits opening only when the policy asks for it.
                        if action['intent'] == 'open':
                            if release_height_ok(controller, actual, spec):
                                break
                            continue  # Keep the jaw closed and query again at the measured height.
                        if action['intent'] != 'hold':
                            raise JoggerHandoff('Unexpected placement ACT intent')
                    held = controller.raw(controller.goal)
                    if action is not None:
                        proposed = b5_tap(controller, profile, result, actual, held, action)
                        if proposed is None:
                            proposed = b5_tap(controller, profile, result, actual, held, action, settle_down=True)
                            if proposed is not None:
                                controller.emit('b5_screened_lowering_assist', raw=actual, held=held, goal=proposed[0])
                    if proposed is None:
                        if last_screen == (actual, held):
                            if (trial.get('square_transfer') and act_started and action['intent'] == 'hold'
                                    and release_height_ok(controller, actual, spec)):
                                # The verified hold permits another observation without a motor tap.
                                actual, _ = cycle()
                                continue
                            raise JoggerHandoff('No checked placement correction from the measured pose')
                        last_screen = (actual.copy(), held.copy())
                        result = plan_motion(context | dict(phase='lower', start=actual, held=held),
                                            output / f'{destination}-correction-{attempt}', cycle)
                        # Replanning changes clearance coverage. Preserve the same height
                        # and tilt reference for deciding when this placement is in range.
                        result['placement_window'] = spec
                        actual, _ = cycle()
                        continue
                    if taps >= 96 and not trial.get('square_transfer'):
                        raise JoggerHandoff('Destination centering or placement exhausted its tap budget')
                    goal, proposed_holds = proposed
                    def proposed_clearance(*poses):
                        return placement_span_covered(proposed_holds,
                            {j: min(p[j] for p in poses) for j in JOINTS},
                            {j: max(p[j] for p in poses) for j in JOINTS})
                    try:
                        fresh_tap(controller, goal, actual, cycle, contains=proposed_clearance,
                                  decision_current=lambda: decision_current(action))
                    except RecheckTap as refresh:
                        actual = refresh.actual
                        continue
                    taps += 1
                    # Publish the new hold only after the owner has sent its goal.
                    placement_holds = proposed_holds
                    placement_span = ({j: min(actual[j], held[j], goal[j]) for j in JOINTS},
                                      {j: max(actual[j], held[j], goal[j]) for j in JOINTS})
                    transit_hold = None
                    actual, _ = cycle()
            elif phase == 'approach' and 'empty_travel' in result:
                actual, transit_hold = transit_steps(controller, result['empty_travel'], actual, cycle,
                                                    replan_hold=replan_powered_hold if checked_move else None,
                                                    refine_carry=refine_carry)
            elif (phase in OBSERVATION_PHASES or checked_move and phase in ('carry', 'open', 'withdraw')
                  or profiled and phase in ('descend', 'lower')
                  or phase == 'open' and 'opening_window' in result):
                if phase == 'carry':
                    loaded_elbow = lift_elbow_range = lift_shoulder_range = None
                if phase == 'open' and checked_move:
                    actual, transit_hold = open_from_measured_pose(result)
                else:
                    if phase == 'descend' and result.get('contact_phase') != 'descend':
                        raise JogFallback('Missing checked pickup descent for the open jaws')
                    transit_hold = None
                    actual, transit_hold = transit_steps(controller, result, actual, cycle,
                        replan_hold=replan_powered_hold if checked_move or phase in OBSERVATION_PHASES else None,
                        refine_carry=refine_carry if phase in ('descend', 'carry', 'lower', 'withdraw', *OBSERVATION_PHASES) else None)
                if phase == 'open':
                    if not result['opening_window'][0] <= actual['gripper'] <= result['opening_window'][1]:
                        raise TaskCheck('Jaw encoder did not confirm the screened release opening')
                    if sized_window is not None or trial.get('pickup_geometry'):
                        # The verified release width caps travel during withdrawal.
                        sized_window = result['opening_window']
            elif live_lift:
                if not result.get('lift_regions') or result.get('held_start') != controller.raw(controller.goal):
                    raise JoggerHandoff('Missing test-lift clearance for the current holding goals')
                held = controller.raw(controller.goal)
                if not any(descent_box_covers(a, c, actual, held) for a, c in result['lift_regions']):
                    raise JoggerHandoff('Loaded lift plan does not cover its measured start and held goals')
                grasp_hold = None
                # The loaded stroke now owns the measured elbow and every latched goal.
                loaded_elbow = None
                def screen_lift(raw, goal, *, span=None):
                    nonlocal carry_checks
                    carry_checks += 1
                    name = 'test-lift-clearance' if span is None else 'test-lift-tap-clearance'
                    request = context | dict(phase=name, start=raw, held=goal)
                    if span is not None:
                        request['span'] = span
                    proof = plan_motion(request, output / f'{name}-{carry_checks}', cycle, optional_route=True)
                    return proof['region'] if proof else None
                actual, transit_hold = lift_from_grasp(controller, result, actual, cycle, screen_lift)
                lift_exit_regions.clear()
                travel_checkpoint = transit_hold, 'test-lift'
            elif phase == 'clamp' and (grasp_hold is not None or profiled):
                actual = close_checked_stroke(result, actual)
            elif align_open_jaws and phase == 'descend':
                actual = align_descent(result, actual)
            else:
                transit_hold = None
                if full_move and phase == 'clamp' and descent_plan is not None and sized_window is not None:
                    held = controller.raw(controller.goal)
                    if (abs(held['gripper'] - actual['gripper']) > TRACK_TICKS and
                            all(sized_window[0] <= p['gripper'] <= sized_window[1] for p in (actual, held))):
                        spec = descent_plan['descent_range']
                        for anchor, cert in zip(reversed(descent_plan['goals']), reversed(spec['clearance_rows']), strict=True):
                            if descent_box_covers(anchor, cert, actual, held, jaw_ticks=spec['jaw_ticks']):
                                result, actual = replan_powered_hold(actual, (anchor, cert, held.copy()))
                                break
                actual = checked_steps(result, actual)
            if phase == 'approach' and pickup_hover_spec is not None:
                actual = trim_pickup_hover(controller, pickup_hover_spec, actual, cycle, keep_pickup_hover)
            if phase == 'clamp':
                context['clamped_at'] = actual
                loaded_raw = actual['gripper']
                if act_close is not None or profiled:
                    loaded_elbow = actual['elbow_flex']
                loaded_goal = controller.raw(controller.goal)['gripper']
                opened_width = result['start']['gripper']
                if not has_loaded_lift():
                    actual = latch_pickup_hold(actual)
            if checked_move and transit_hold is not None and (
                    phase in ('approach', 'carry', 'withdraw', *OBSERVATION_PHASES) or profiled and phase in ('descend', 'lower', 'open')):
                # After opening the piece is resting at the destination. Any new clearance
                # proof for that hold must use the released-piece withdrawal scene.
                travel_checkpoint = transit_hold, 'withdraw' if phase == 'open' else phase
            handoff = checked_move and phase in ('descend', 'clamp') and grasp_hold is not None
            while not controller.emit('automatic_phase_complete', phase=phase, raw=actual,
                                      minimum_board_gap_mm=result['clearance']['minima']['arm_board']['gap_mm']):
                if side_camera is None and not trial.get('profiled_square_transfer'):
                    raise JogFallback('Camera or encoder samples were stale at the phase endpoint')
                actual, _ = cycle()
            if contact is not None and phase == 'test-lift':
                actual = confirm('Enter only if you see the piece lifted clear and retained upright. S for a failed or uncertain lift.',
                                 require_operator=True)
                contact.record(phase, 'operator verified visible retention', actual)
                if trial.get('bench_pickup_only'):
                    contact.record(phase, 'verified pickup only; supported recovery', actual)
                    return 0
            if phase == 'withdraw':
                planner.close()
            if aligned_pickup and phase == 'test-lift' and not full_move:
                print('Lift ended. Use the local jogger to set the knight down on d4 and open once supported.', flush=True)
                return JOGGER_HANDOFF
            if phase == 'test-lift' and review_test_lift and not checked_move:
                phase = 'lift-review'
                controller.emit('lift_review_pending', raw=actual)
                confirm('Press Enter only if you saw the piece rise with the pads and it is still upright '
                        'and clear of the board. If the lift is empty, slipping or unclear, press S.',
                        pickup_hold=actual, require_operator=True)
        if contact is not None:
            phase = 'landing-review'
            actual = confirm('Confirm the piece remains upright and clear of both pads after withdrawal. S if uncertain.',
                             require_operator=True)
            outcome = 'operator verified ACT release' if contact.policies.mode == 'act' else 'operator verified assisted release'
            contact.record(phase, outcome, actual)
        if after_withdraw is not None:
            phase = 'waiting-for-board'
            after_withdraw(cycle, transit_hold)
        if not game_demo:
            phase = 'landing-review'
            confirm('Verify the piece stayed settled through withdrawal. Enter to finish the recording.')
        return 0
    except (JoggerHandoff, JogFallback) as exc:
        if contact is not None:
            contact.record(phase, 'stopped for supported recovery', controller.raw_measured, failure=str(exc))
            controller.emit('automatic_check_failed', phase=phase, reason=str(exc))
            return 4
        if isinstance(exc, JoggerHandoff) or (checked_move and isinstance(exc, TaskCheck)):
            if checked_move and phase == 'withdraw':
                if withdrawal_route is None:
                    # The automatic transition can fail even when there is a clear
                    # nominal retreat. Obtain its geometry for the local jogger.
                    try:
                        measured, _ = cycle()
                        withdrawal_route = plan_motion(context | dict(phase='withdraw', start=measured),
                                                      output / 'withdraw-jog-corridor', cycle)
                    except TaskCheck as reason:
                        print(f'No verified withdrawal route for manual free travel: {reason}', flush=True)
                        controller.emit('automatic_check_failed', phase=phase, reason=str(reason))
                        return 4
                def screen_jog(measured, span, poll=None):
                    nonlocal carry_checks
                    carry_checks += 1
                    request = context | dict(phase='withdraw-clearance', start=measured, span=span, withdrawal_jog=True)
                    result = plan_motion(request, output / f'withdraw-jog-{carry_checks}', poll or jog.poll, optional_route=True)
                    return result['region'] if result else None

                jog = WithdrawalJogClearance(withdrawal_route, screen_jog, close_planner=planner.close)
                measured, _ = cycle()
                held = controller.raw(controller.goal)
                if not jog.contains(measured, held):
                    span = [{j: bound(measured[j], held[j]) for j in JOINTS} for bound in (min, max)]
                    region = screen_jog(measured, span, cycle)
                    if region:
                        jog.regions.append(region)
                    measured, _ = cycle()
                    if controller.raw(controller.goal) != held or not jog.contains(measured, held):
                        jog.close()
                        controller.emit('automatic_check_failed', phase=phase, reason='Withdrawal jog lacks a checked hold')
                        return 4
                jog_owns_planner = True
                controller.withdrawal_clearance = jog
                controller.path_contains = jog.contains
            if full_move:
                print(f'{phase} handoff: {exc}. Automatic motion paused. Use the local jogger '
                      'to inspect or finish the move in this powered session. S stops.', flush=True)
            controller.emit('automatic_jogger_handoff', phase=phase, reason=str(exc))
            return JOGGER_HANDOFF
        controller.emit('automatic_check_failed', phase=phase, reason=str(exc),
                        **({'square': sweep_square, 'raw': controller.raw_measured,
                            'goal': controller.raw(controller.goal)} if empty_sweep is not None else {}))
        print(f'{phase}: {exc}. The jogger is available after supervised recovery.', flush=True)
        return 4
    except InterruptedError as exc:
        if contact is not None:
            contact.record(phase, 'operator stopped or uncertain', controller.raw_measured, failure=str(exc))
        controller.emit('automatic_stopped', phase=phase, reason=str(exc))
        return 3
    except (OSError, RuntimeError, ValueError) as exc:
        if contact is not None:
            contact.record(phase, 'fault', controller.raw_measured, failure=str(exc))
        controller.emit('automatic_fault', phase=phase, reason=str(exc))
        print(f'{phase}: {exc}', flush=True)
        raise
    finally:
        if not jog_owns_planner:
            planner.close()
