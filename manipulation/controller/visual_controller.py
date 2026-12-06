"""Local Tk jog panel. Mock by default; hardware requires a reviewed session.

One worker owns the adapter. Input is a replaceable lease, never a trajectory
queue. Releasing cancels even an IK calculation that has not yet been sent.
"""
import argparse
import csv
import json
import math
import os
import re
import signal
import subprocess
import threading
import time
from pathlib import Path
from queue import Empty, SimpleQueue

import numpy as np
from scipy.spatial.transform import Rotation

from manipulation.calibration import arm_from_model, arm_to_model
from robot_calibration.records import ARM, JOINTS, read_json, sha256, write_json
from robot_calibration.kinematics import URDF, Robot, gripper_link_pose, pose_fk, solve_pose
from robot_calibration.collection.collect_robot_calibration import (LeRobotArm, MockArm, check_positions, read_limits, require_unowned_port)
from manipulation.controller import placement_guards as guards
from robot_calibration.collection.stop_recovery import StepKeys, TerminalOperator

PERIOD = .1
LEASE = .25
PIECES = {'pawn', 'knight', 'rook', 'bishop', 'queen', 'king'}


def load_transfer_trial(sheet, number):
    """Read the setup fields only. Simulation metrics are never motion inputs."""
    with Path(sheet).open(newline='') as stream:
        matches = [row for row in csv.DictReader(stream) if row.get('order') == str(number)]
    if not 1 <= number <= 12 or len(matches) != 1:
        raise ValueError('Choose one unique trial from 1 through 12')
    row = matches[0]
    try:
        piece, color = row['piece'], row['color']
        source, destination = row['source'], row['destination']
        role = row['role']
        offset = [float(row[f'source_offset_{axis}_mm']) for axis in ('x','y')]
        yaw = float(row['yaw_deg'])
        neighbors = row['neighbors'].split()
        if len(neighbors) % 2:
            raise ValueError('Expected square and piece for each neighbour')
        neighbors = list(zip(neighbors[::2], neighbors[1::2], strict=True))
        squares = [source, destination, *(square for square, _ in neighbors)]
        if (piece not in PIECES or color not in ('black','white')
                or role != ('reference' if number <= 6 else 'challenge')
                or len(set(squares)) != len(squares) or any(not re.fullmatch('[a-h][1-8]', s) for s in squares)
                or any(kind not in PIECES for _, kind in neighbors)
                or not all(math.isfinite(v) for v in (*offset,yaw))
                or row['layout'] != ('combined' if neighbors else 'clear')):
            raise ValueError('Invalid trial setup')
    except (KeyError, AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f'Invalid setup in trial {number}: {exc}') from exc
    trial = dict(order=number, role=role, piece=piece, color=color, source=source,
                 destination=destination, offset_mm=offset, yaw_deg=yaw, neighbors=neighbors)
    if row.get('notation') and row.get('game_total'):
        trial.update(notation=row['notation'], game_total=int(row['game_total']))
    return trial


def transfer_setup(trial):
    x, y = trial['offset_mm']
    neighbors = ', '.join(f'{kind} on {square}' for square,kind in trial['neighbors']) or 'none'
    title = (f"Game move {trial['order']}/{trial['game_total']} · {trial['notation']}" if 'game_total' in trial else
             f"Trial {trial['order']}/12 ({trial['role']})")
    return (f"{title} · {trial['color']} {trial['piece']} "
            f"· {trial['source']} → {trial['destination']}\n"
            f"Start offset {x:+.2f}, {y:+.2f} mm (board X/Y), yaw {trial['yaw_deg']:g}°\n"
            f"Neighbours: {neighbors}. Destination empty.\n"
            + ("Approach starts at the current encoders." if trial.get("square_transfer") or trial.get("profiled_square_transfer") else
               "Arm reference pose: 92 mm above board center."))


class WristIK:
    def __init__(self, profile):
        self.profile = profile
        self.robot = Robot(str(URDF))
        # Use the existing FK/IK at the wrist-roll axis, not the fingertip.
        self.robot.joints[-1] = dict(self.robot.joints[-1], origin=np.eye(4))

    def pose(self, measured):
        return gripper_link_pose(self.robot, np.asarray(arm_to_model(self.profile, measured)))

    def move(self, measured, axis, distance_mm, orientation, reference=None):
        seed = arm_to_model(self.profile, measured)
        target = self.pose(measured if reference is None else reference)[:3, 3].copy()
        target[axis] += distance_mm / 1000
        fit = solve_pose(self.robot, target, Rotation.from_matrix(orientation).as_quat(), seed)
        # solve_pose's downward-tool condition is for picking, not jogging.
        if (fit['error_mm'] > min(.3, abs(distance_mm) * .2)
                or fit['rot_error_deg'] > 3 or fit['margin_deg'] < 5):
            raise ValueError('Wrist move infeasible: position/orientation/joint margin')
        result = arm_from_model(self.profile, fit['q'])
        result['gripper'] = measured['gripper']
        return result


class PanelRecoveryOperator(guards.PowerOperator):
    """Bridge the local acknowledgement to the serial owner's recovery loop."""
    def __init__(self, wrapped):
        super().__init__(wrapped)
        self.awaiting = threading.Event()
        self.confirmed = threading.Event()

    def event(self, timeout):
        self.awaiting.set()
        if self.confirmed.is_set():
            self.awaiting.clear()
            self.confirmed.clear()
            return 'power-off-supported'
        return super().event(timeout)


def connect_square_transfer(arm, port, emit):
    """Wait for a missing motor supply before the passive screen, with the serial port released."""
    keys = None
    try:
        while True:
            try:
                hardware = arm.connect()
            except RuntimeError as exc:
                message = str(exc)
                if (arm.enabled or arm.bus.is_connected or 'Missing motor IDs:' not in message
                        or not message.endswith('Full found motor list (id: model_number):\n{}')):
                    raise
                if keys is None:
                    keys = StepKeys(TerminalOperator())
                    print('No motors answered. Check motor power and the USB connection. S stops.', flush=True)
                    emit('motor_discovery_wait', reason=message)
                if keys.event(1.) in ('stop', 'input-closed'):
                    raise InterruptedError('Stopped during passive motor discovery') from None
                require_unowned_port(port)
                continue
            if keys is not None:
                emit('motor_discovery_resumed')
            return hardware
    finally:
        if keys is not None:
            keys.close()


def confirmed_pose_ticks(bus):
    ticks = bus.sync_read('Present_Position', normalize=False, num_retry=0)
    if set(ticks) != set(JOINTS) or any(type(value) is not int for value in ticks.values()):
        raise RuntimeError(f'Incomplete confirmed-pose encoder readings: {ticks}')
    return ticks


class JogController:
    def __init__(self, arm, limits, ik, emit=lambda *a, **kw: None, clock=time.monotonic, *,
                 elbow_tracking_ticks=8, shoulder_lift_tracking_ticks=8, wait_for_cooling=False):
        self.path_contains = None
        self.withdrawal_clearance = None
        self.elbow_tracking_ticks = elbow_tracking_ticks
        self.shoulder_lift_tracking_ticks = shoulder_lift_tracking_ticks
        self.arm, self.limits, self.ik, self.emit, self.clock = arm, limits, ik, emit, clock
        self.lock = threading.RLock()
        self.wake = threading.Event()
        self.input = None
        self.horizontal_reference = None
        self.generation = 0
        self.heartbeat = clock()
        self.measured = arm.read()
        self.raw_measured = None
        check_positions(self.measured, limits)
        self.goal = dict(self.measured)
        self.status = 'Holding — ready'
        self.fault = False
        self.disconnected = threading.Event()
        self.exit = False
        self.arm_from = {}
        self.arm_settling = False
        self.jogger_handoff = False
        self.pan_ticks = None
        self.gripper_ticks = None
        self.gripper_from = None
        self.confirmed_jaw_hold = False
        self.close_blocked = False
        self.gripper_closing = False
        self.gripper_deadline = 0.0
        self.last_send = -float('inf')
        self.last_feedback = clock()
        self.awaiting_feedback = False
        self.wait_for_cooling = wait_for_cooling
        self.cool_polls = None  # Counts consecutive cool feedback polls during a temperature hold.

    def _hold_for_temperature(self, warm):
        if self.cool_polls is None:
            print(f'{warm}. Holding goals until all motors settle to {guards.TEMPERATURE_RESUME_MAX} °C '
                  'or below. S stops.', flush=True)
            self.emit('motor_temperature_hold', joint=warm.joint, temperature=warm.temperature)
        self.cool_polls = 0
        self.last_feedback = -float('inf')

    def press(self, mode, axis, direction, step, *, calibrated_tap=False):
        minimum = .25 if mode == 'joint' and axis in ARM and axis not in ('shoulder_pan', 'shoulder_lift') and not calibrated_tap else .05
        if (mode not in ('joint', 'wrist') or direction not in (-1, 1)
                or not np.isfinite(step) or not minimum <= step <= 1
                or (mode == 'joint' and axis not in JOINTS)
                or (mode == 'wrist' and axis not in (0, 1, 2))):
            raise ValueError(f'Select an increment from {minimum} to 1')
        with self.lock:
            if self.fault or self.exit:
                return
            self.generation += 1
            self.heartbeat = self.clock()
            horizontal = mode == 'wrist' and axis in (0, 1) and isinstance(self.arm, LeRobotArm)
            if not horizontal:
                self.horizontal_reference = None
            elif self.horizontal_reference is None or self.horizontal_reference['direction'] != (axis, direction):
                self.horizontal_reference = dict(direction=(axis, direction), height=self.ik.pose(self.measured)[2, 3],
                                                 goal=self.goal)
            reference = self.horizontal_reference['goal'] if horizontal else self.goal
            self.input = dict(mode=mode, axis=axis, direction=direction, step=step,
                              first=True, pan_repeats=0,
                              orientation=self.ik.pose(reference)[:3, :3] if mode == 'wrist' else None)
            self.wake.set()

    def release(self, reason='Released — holding', finish_tap=False):
        with self.lock:
            if self.exit:
                return
            if finish_tap and self.input is not None and self.input['first'] and not self.input.get('checking_clearance'):
                # A completed short click is one tap, not a held-input backlog.
                self.input['single'] = True
                self.wake.set()
                return
            self.input = None
            self.generation += 1
            if not self.fault:
                self.status = reason
            self.wake.set()

    def pulse(self):
        with self.lock:
            self.heartbeat = self.clock()

    def stop(self, reason='STOP — supervised recovery'):
        with self.lock:
            self.release(reason)
            self.exit = True

    def snapshot(self):
        with self.lock:
            return dict(measured=dict(self.measured), goal=dict(self.goal), status=self.status,
                        fault=self.fault, exit=self.exit,
                        wrist_mm=(self.ik.pose(self.measured)[:3, 3] * 1000).tolist())

    def raw(self, values):
        return self.arm.raw_positions(values)

    def level_shoulder_goal(self, measured, goal, target, height):
        """Only spend height already gained by the other joints on a lowering shoulder tap."""
        joint = 'shoulder_lift'
        held = self.raw(goal)[joint]
        wanted = self.raw(target)[joint]
        if held == wanted:
            return target

        def wrist_height(tick):
            return self.ik.pose(measured | self.arm.normalized_positions({joint: tick}))[2, 3]

        final_height = wrist_height(wanted)
        if final_height >= height or final_height >= wrist_height(held):
            return target
        direction = 1 if wanted > held else -1
        allowed = held
        for tick in range(held + direction, wanted + direction, direction):
            if wrist_height(tick) < height:
                break
            allowed = tick
        shoulder = {joint: goal[joint]} if allowed == held else guards.encode_raw(self.arm, {joint: allowed})
        return target | shoulder

    def apply_raw_arm_goal(self, requested, current):
        """Latch a corrected goal and verify SDK quantization before writing."""
        changed = {joint: value for joint, value in requested.items() if value != current[joint]}
        if not changed:
            return None
        if not changed.keys() <= set(ARM):
            raise ValueError('Raw arm correction cannot move the gripper')
        angles = self.arm.normalized_positions(changed)
        # LeRobot truncates on write. Aim inside the desired register bin.
        goal = self.goal | {joint: angle + .25 * 360 / 4095 for joint, angle in angles.items()}
        check_positions(goal, self.limits)
        if self.raw(goal) != requested:
            raise RuntimeError('Encoder correction failed conversion to the requested register')
        self.confirmed_jaw_hold = False
        self.arm.send(goal)
        self.goal = goal
        self.last_send = time.monotonic()
        return goal

    def feedback(self):
        try:
            self._read_feedback()
        except (ConnectionError, TimeoutError) as exc:
            if self.cool_polls is not None:
                self.cool_polls = 0
            # The SDK wraps an undecodable sync-read reply in ConnectionError.
            message = str(exc)
            unreadable_reply = message.startswith("Failed to sync read '") and message.endswith(': Parsing error')
            if not (unreadable_reply or guards.torque_reply_missing(exc)):
                raise
            if not self.awaiting_feedback:
                print(f'Waiting for motor feedback. Goals held. S stops. ({exc})', flush=True)
                self.emit('motor_feedback_wait', reason=str(exc))
                self.awaiting_feedback = True
            raise guards.FeedbackPending(str(exc)) from exc
        if self.awaiting_feedback:
            self.emit('motor_feedback_resumed')
            self.awaiting_feedback = False

    def _read_feedback(self):
        self.confirmed_jaw_hold = False
        confirmed_jaw = False
        if isinstance(self.arm, MockArm):
            # MockArm advances only on send; emulate settling between samples.
            for j in JOINTS:
                self.arm.position[j] += .8 * (self.arm.goal[j] - self.arm.position[j])
            measured = self.arm.read()
            sampled_at = self.clock()
        else:
            expected = self.raw(self.goal)
            if self.clock() - self.last_send >= PERIOD:
                self.arm_from.clear()
            for name, required in (('Operating_Mode', 0), ('Lock', 1)):
                values = self.arm.bus.sync_read(name, normalize=False, num_retry=0)
                if not set(values).issubset(JOINTS) or any(type(v) is not int or v != required for v in values.values()):
                    raise RuntimeError(f'{name} changed')
                if len(values) < len(JOINTS):
                    raise TimeoutError(f'Missing {name} replies from {sorted(set(JOINTS) - set(values))}')
            # Present_Position is read last. Timestamp it before logging or any
            # temperature corroboration, so slow validation cannot renew its age.
            sampled_at = None
            def record_sample(data):
                nonlocal sampled_at
                if 'Temperature_Confirmation' not in data:
                    sampled_at = self.clock()
                self.emit('feedback', registers=data, feedback_monotonic=sampled_at)

            row = guards.check_feedback(self.arm.bus, expected, expected,
                                        self.arm.recovery.bounds,
                                        record_sample,
                                        tracking_ticks=self.elbow_tracking_ticks, active=JOINTS,
                                        gripper_from=self.gripper_from, arm_from=self.arm_from,
                                        shoulder_lift_tracking_ticks=self.shoulder_lift_tracking_ticks,
                                        reread_jaw=not self.jogger_handoff,
                                        path_contains=self.path_contains, previous_position=self.raw_measured,
                                        on_warm_motor=self._hold_for_temperature if self.wait_for_cooling else None,
                                        on_path_miss=lambda pose, goal: self.emit(
                                            'checked_path_reread', raw=pose, goal=goal))
            confirmed_jaw = row.get('Jaw_Tracking_Confirmed', False)
            self.pan_ticks = row['Present_Position']['shoulder_pan']
            self.gripper_ticks = row['Present_Position']['gripper']
            self.raw_measured = row['Present_Position']
            measured = self.arm.normalized_positions(row['Present_Position'])
            tracking = {'elbow_flex': self.elbow_tracking_ticks, 'shoulder_lift': self.shoulder_lift_tracking_ticks}
            self.arm_settling = self.path_contains is None and any(abs(row['Present_Position'][j] - expected[j]) > limit
                                    for j in self.arm_from if (limit := tracking.get(j, 8)) is not None)
            if self.gripper_from is not None:
                error = abs(expected['gripper'] - row['Present_Position']['gripper'])
                if error <= 8:
                    if not self.close_blocked or not self.gripper_closing:
                        self.gripper_from = None
                        self.close_blocked = False
                elif self.gripper_closing and measured['gripper'] > self.goal['gripper']:
                    if self.clock() >= self.gripper_deadline and not self.close_blocked:
                        self.close_blocked = True
                        self.emit('gripper_close_blocked', tracking_error_ticks=error)
        check_positions(measured, self.limits)
        with self.lock:
            self.measured = measured
        if self.clock() - sampled_at > PERIOD:
            raise TimeoutError('Encoder sample aged during validation; refreshing before motion')
        if self.cool_polls is not None:
            temperatures = row['Present_Temperature']
            if max(temperatures.values()) <= guards.TEMPERATURE_RESUME_MAX:
                self.cool_polls += 1
            else:
                self.cool_polls = 0
            if self.cool_polls < guards.COOL_POLLS_REQUIRED:
                raise guards.FeedbackPending('Waiting for stable motor temperatures')
            self.cool_polls = None
            self.emit('motor_temperature_resumed', temperatures=temperatures.copy())
            print('Motor temperatures settled. Resuming the checked move.', flush=True)
        self.last_feedback = sampled_at
        self.confirmed_jaw_hold = confirmed_jaw

    def tick(self):
        try:
            self.feedback()
        except guards.FeedbackPending:
            return
        self.apply_jog_input()

    def apply_jog_input(self, *, check_tap=None):
        """Execute one pending input against the owner's fresh feedback sample."""
        with self.lock:
            if self.clock() - self.heartbeat > LEASE:
                if check_tap is not None and self.input is not None and not self.exit:
                    raise guards.ExpiredTapFeedback('Automatic tap expired before input processing')
                self.release('Input stale — holding; press again')
            request, generation = self.input, self.generation
            waiting_for_arm = self.arm_settling and (check_tap is None or self.path_contains is None)
            if request is None or self.exit:
                return
            checked_hold = (self.confirmed_jaw_hold and not self.jogger_handoff
                            and check_tap is not None and self.path_contains is not None
                            and request['mode'] == 'joint' and (request['axis'] in ARM or request['direction'] > 0))
            if waiting_for_arm or (self.gripper_from is not None and not self.close_blocked and not checked_hold):
                if check_tap is not None:
                    raise guards.ExpiredTapFeedback('Waiting for the previous tap to settle')
                return
            closing = request['axis'] == 'gripper' and request['direction'] < 0
            caught_up = (self.close_blocked and closing and check_tap is not None
                         and self.raw_measured['gripper'] <= self.raw(self.goal)['gripper'])
            if self.close_blocked and closing and not caught_up:
                self.release('Gripper close blocked — holding grip; open to reset')
                return
            # First tap has no repeat delay; holds start at the next feedback slot.
            if not request['first'] and self.clock() - self.last_send < PERIOD - .001:
                return
            measured = dict(self.measured)
            goal = dict(self.goal)
            horizontal = self.horizontal_reference
        amount = request['step'] if request['first'] else min(request['step'], .5)
        manual_travel = self.jogger_handoff and self.path_contains is not None
        pan_hold = request['axis'] == 'shoulder_pan' and not request['first']
        if pan_hold:
            # Cumulative servo goals: one encoder tick initially, then two per slot.
            tick_deg = 360 / 4095
            amount = tick_deg * (1 if request['pan_repeats'] < 3 else 2)
            ahead = (goal['shoulder_pan'] - measured['shoulder_pan']) * request['direction']
            if not manual_travel and ahead + amount > 6 * tick_deg:
                return  # Wait for feedback; never accumulate missed steps.
        amount *= request['direction']
        try:
            if request['mode'] == 'joint':
                target = dict(goal)
                target[request['axis']] += amount
            else:
                # Advance the latched wrist target even while the shafts take up small steps.
                # The latest measured angles still seed IK and bound the prospective write.
                reference = horizontal['goal'] if horizontal else goal
                target = self.ik.move(measured, request['axis'], amount, request['orientation'], reference)
                target['gripper'] = goal['gripper']
            check_positions(target, self.limits)
            cap = 1 if request['first'] else .5
            if horizontal:
                height = horizontal['height']
                if 1000 * (height - self.ik.pose(measured)[2, 3]) > request['step']:
                    raise ValueError('Measured wrist dropped during horizontal travel; inspect before continuing')
                # Finish the previous shoulder increment before its unsent part can accumulate.
                if reference['shoulder_lift'] != goal['shoulder_lift'] and abs(target['shoulder_lift'] - goal['shoulder_lift']) > cap:
                    target = reference
                nominal = target
                target = self.level_shoulder_goal(measured, goal, nominal, height)
                if target == goal and nominal != goal:
                    raise ValueError('Waiting for compensating joint motion; inspect before continuing')
            # At most one degree/unit per tap; holds <= 5 degrees/units per second.
            if max(abs(target[j] - goal[j]) for j in JOINTS) > cap + 1e-8:
                raise ValueError('Joint speed bound: select a smaller wrist increment')
            if self.jogger_handoff or (request['mode'] == 'wrist' and isinstance(self.arm, LeRobotArm)):
                requested = self.raw(target)
                if any(not lo <= requested[j] <= hi for j, (lo, hi) in self.arm.recovery.bounds.items()):
                    raise ValueError('Jog would leave the reviewed raw envelope')
                axis = request['axis']
                if manual_travel:
                    held = self.raw(goal)
                    if self.withdrawal_clearance is not None:
                        if not self.withdrawal_clearance.permits_tap(self.raw_measured, held, requested):
                            with self.lock:
                                if self.input is request and generation == self.generation:
                                    request['checking_clearance'] = True
                                    self.status = 'Checking withdrawal clearance — keep pressed or tap again'
                                    if request.get('single'):
                                        self.release(self.status)
                            return
                    elif not self.path_contains(self.raw_measured, held, requested):
                        raise ValueError('Jog would leave the 10 mm free-travel corridor')
                else:
                    for joint in ARM:
                        limit = (self.elbow_tracking_ticks if joint == 'elbow_flex'
                                 and self.elbow_tracking_ticks is not None else 8)
                        if request['mode'] == 'wrist' and joint == 'shoulder_lift' and self.shoulder_lift_tracking_ticks is not None:
                            limit = min(limit, self.shoulder_lift_tracking_ticks)
                        present = self.raw_measured[joint]
                        if abs(requested[joint] - present) <= limit:
                            continue
                        if request['mode'] != 'joint' or axis != joint or check_tap is not None:
                            raise ValueError(f'Jog would exceed the {joint} tracking limit')
                        held = self.raw(goal)[joint]
                        allowed = present + (limit if requested[joint] > present else -limit)
                        if (allowed - held) * request['direction'] <= 0:
                            blocked, backoff = ('+', '−') if request['direction'] > 0 else ('−', '+')
                            reason = (f'{joint} tracking limit blocks {blocked}: measured {present}, goal {held}, '
                                      f'allowance {limit} ticks. {backoff} backs the goal toward the encoder.')
                            # Keep a held button live. Releasing it must cancel even the first waiting tap.
                            with self.lock:
                                if generation != self.generation or self.input is not request:
                                    return
                                if request.get('single'):
                                    self.release(f'Rejected — {reason}')
                                    self.emit('rejected', reason=reason)
                                    return
                                if not request.get('waiting'):
                                    self.emit('jog_waiting_for_feedback', reason=reason)
                                request['waiting'] = True
                                request['first'] = False
                                self.status = f'Waiting for encoder — {reason}'
                            return
                        target.update(guards.encode_raw(self.arm, {joint: allowed}))
                        check_positions(target, self.limits)
        except ValueError as exc:
            self.release(f'Rejected — {exc}')
            self.emit('rejected', reason=str(exc), axis=request['axis'], direction=request['direction'])
            return
        with self.lock:
            # Recheck after feedback/IK. No obsolete command may leave this worker.
            if generation != self.generation or self.exit:
                return
            if self.clock() - self.heartbeat > LEASE:
                if check_tap is not None:
                    raise guards.ExpiredTapFeedback('Automatic tap expired before clearance')
                return
            if check_tap is not None:
                if self.clock() - self.last_feedback > PERIOD:
                    raise guards.ExpiredTapFeedback('Feedback expired before checking the tap')
                check_tap(self.raw(target), self.raw_measured)
            if generation != self.generation or self.exit:
                return
            if self.clock() - self.heartbeat > LEASE:
                if check_tap is not None:
                    raise guards.ExpiredTapFeedback('Automatic tap expired before dispatch')
                return
            if self.clock() - self.last_feedback > PERIOD:
                if check_tap is not None:
                    raise guards.ExpiredTapFeedback('Feedback expired before dispatch')
                return
            if isinstance(self.arm, LeRobotArm) and target['gripper'] != goal['gripper']:
                self.gripper_closing = target['gripper'] < goal['gripper']
                if caught_up:
                    self.close_blocked = False
                if not self.close_blocked:
                    self.gripper_from = self.raw(goal)['gripper']
                elif target['gripper'] >= measured['gripper']:
                    self.gripper_from = self.raw(measured)['gripper']
                    self.close_blocked = False
                self.gripper_deadline = self.clock() + .3
            if isinstance(self.arm, LeRobotArm):
                previous = self.raw(goal)
                self.arm_from = {j: previous[j] for j in ARM if target[j] != goal[j]}
            self.confirmed_jaw_hold = False
            self.arm.send(target)
            self.goal = target
            if horizontal:
                self.horizontal_reference = horizontal | {'goal': nominal}
            if pan_hold:
                request['pan_repeats'] += 1
            request['first'] = False
            request.pop('waiting', None)
            self.last_send = self.clock()
            self.status = f"Moving — {request['mode']}"
            if request.get('single'):
                self.input = None
                self.status = 'Tap complete — holding'
            self.emit('command', command=target)

    def run(self, transfer_keys=None):
        next_poll = self.clock()
        try:
            while not self.exit:
                self.wake.wait(max(0, next_poll - self.clock()))
                self.wake.clear()
                if isinstance(self.arm, LeRobotArm):
                    event = self.arm.operator.event(0)
                    if transfer_keys is not None and event in ('next', 'already_flat'):
                        self.release()
                        transfer_keys.put(event)
                    elif event in ('stop', 'input-closed') or (
                            event is not None and transfer_keys is None and not self.jogger_handoff):
                        self.stop('Terminal input — supervised recovery')
                tick_started = self.clock()
                self.tick()
                next_poll = tick_started + PERIOD
        except BaseException as exc:
            with self.lock:
                self.fault = True
                self.input = None
                self.status = f'FAULT — {exc}; use owner terminal'
                self.exit = True
            self.emit('fault', error=repr(exc))
        finally:
            if self.withdrawal_clearance is not None:
                self.withdrawal_clearance.close()
            if isinstance(self.arm, LeRobotArm):
                if self.arm.enabled:
                    if transfer_keys is not None or isinstance(self.arm.operator, StepKeys):
                        self.arm.operator.recovering = True
                    self.arm.operator = PanelRecoveryOperator(self.arm.operator)
                    self.arm.recover(self.status)
                self.arm.close()
                self.disconnected.set()
            else:
                self.arm.close()


def panel(controller, record_e4=False, validation_reset=False, *, setup=False, allow_gripped=False, f4_placements=False, low_hover=False, finish_on_landing=False, round_trip_pieces=None, correction_rows=None, board_contacts=False, board_23=False, board_start=1, repeat_60=False, transfer_trial=None, transfer_keys=None, jogger_handoff=False):
    import tkinter as tk
    from tkinter import ttk
    root = tk.Tk()
    root.title('SO-ARM101 • Local visual controller')
    root.geometry('760x710' if validation_reset or f4_placements or low_hover or board_contacts or transfer_trial or correction_rows else '760x650')
    frame = ttk.Frame(root, padding=20)
    frame.pack(fill='both', expand=True)
    title = 'MOCK — no hardware' if isinstance(controller.arm, MockArm) else 'HARDWARE — operator supervised'
    ttk.Label(frame, text=title, font=('', 18, 'bold')).pack(anchor='w')
    withdrawal_jog = jogger_handoff and controller.withdrawal_clearance is not None
    directions = ('Facing the front of the arm: your left is −Y, your right is +Y.' if withdrawal_jog else
                  'Base frame: forward +X, left +Y, up +Z; directions follow the model base axes.')
    ttk.Label(frame, text='Wrist point: wrist_roll axis / gripper_link origin (not fingertip).\n'
              + directions).pack(anchor='w', pady=10)
    status = tk.StringVar()
    ttk.Label(frame, textvariable=status, wraplength=710).pack(anchor='w')
    measurements = tk.StringVar()
    ttk.Label(frame, textvariable=measurements, font=('monospace', 11)).pack(anchor='w', pady=10)
    mode = tk.StringVar(value='wrist' if withdrawal_jog else 'joint')
    step = tk.StringVar(value='0.25')
    grip_step = tk.StringVar(value='0.5')
    toolbar = ttk.Frame(frame)
    toolbar.pack(fill='x')
    for name in ('joint', 'wrist'):
        ttk.Radiobutton(toolbar, text=name.title() + ' mode', variable=mode, value=name,
                        command=lambda: (controller.release('Mode changed — holding'), show_mode())).pack(side='left')
    ttk.Label(toolbar, text='  Per tap (degrees / mm):').pack(side='left')
    angle_box = ttk.Spinbox(toolbar, from_=.05, to=1, increment=.05, textvariable=step, width=6)
    angle_box.pack(side='left')
    controls = ttk.Frame(frame)
    controls.pack(fill='x', pady=12)
    pressed = set()
    key_release_job = [None]

    def release(event=None, finish_tap=False):
        if key_release_job[0] is not None:
            root.after_cancel(key_release_job[0])
            key_release_job[0] = None
        pressed.clear()
        controller.release(finish_tap=finish_tap)

    def button(parent, label, selected_mode, axis, direction, value):
        widget = ttk.Button(parent, text=label)
        widget.pack(side='left', padx=5, pady=3, fill='x', expand=True)
        def down(event):
            key = getattr(event, 'keysym', None) or 'pointer'
            if key_release_job[0] is not None:
                root.after_cancel(key_release_job[0])
                key_release_job[0] = None
            if key in pressed:
                return 'break'
            pressed.add(key)
            try:
                controller.press(selected_mode, axis, direction, float(value.get()))
            except ValueError as exc:
                controller.release(str(exc))
            return 'break'
        widget.bind('<ButtonPress-1>', down)
        widget.bind('<KeyPress-space>', down)
        def key_up(event):
            # X11 auto-repeat emits release/press pairs; coalesce those in idle.
            key_release_job[0] = root.after_idle(lambda: release(finish_tap=True))
            return 'break'
        widget.bind('<KeyRelease-space>', key_up)
        widget.bind('<Leave>', release)
        return widget

    # Upper row increases; the key directly below decreases.
    key_pairs = dict(zip(JOINTS, zip('asdfgh', 'qwerty')))
    def shortcut_down(event):
        key = event.keysym.lower()
        if mode.get() != 'joint':
            return
        if event.state & (0x4 | 0x8 | 0x40):  # Control, Alt, or Super shortcut
            return
        for axis, pair in key_pairs.items():
            if key not in pair:
                continue
            if key in pressed:
                if key_release_job[0] is not None:
                    root.after_cancel(key_release_job[0])
                    key_release_job[0] = None
                return 'break'
            if pressed:
                return 'break'
            pressed.add(key)
            try:
                value = grip_step if axis == 'gripper' else step
                controller.press('joint', axis, 1 if key == pair[1] else -1, float(value.get()))
            except ValueError as exc:
                controller.release(str(exc))
            return 'break'

    def shortcut_up(event):
        if event.keysym.lower() in pressed and event.keysym.lower() in 'asdfghqwerty':
            if key_release_job[0] is None:
                key_release_job[0] = root.after_idle(lambda: release(finish_tap=True))
            return 'break'

    root.bind('<KeyPress>', shortcut_down)
    root.bind('<KeyRelease>', shortcut_up)
    def show_mode():
        angle_box.configure(from_=.25 if mode.get() == 'joint' else .05)
        if mode.get() == 'joint':
            try:
                if float(step.get()) < .25:
                    step.set('0.25')
            except ValueError:
                step.set('0.25')
        for child in controls.winfo_children():
            child.destroy()
        if mode.get() == 'joint':
            for joint in ARM:
                row = ttk.Frame(controls)
                row.pack(fill='x')
                ttk.Label(row, text=f'{joint}  [{key_pairs[joint][0].upper()}− / {key_pairs[joint][1].upper()}+]', width=27).pack(side='left')
                button(row, '−', 'joint', joint, -1, step)
                button(row, '+', 'joint', joint, 1, step)
        else:
            lateral = ('Your left −Y', 'Your right +Y') if withdrawal_jog else ('Right −Y', 'Left +Y')
            for axis, negative, positive in ((2, 'Down −Z', 'Up +Z'), (1, *lateral),
                                               (0, 'Back −X', 'Forward +X')):
                row = ttk.Frame(controls)
                row.pack(fill='x')
                button(row, negative, 'wrist', axis, -1, step)
                button(row, positive, 'wrist', axis, 1, step)
    show_mode()
    grip = ttk.Frame(frame)
    grip.pack(fill='x')
    ttk.Label(grip, text='Gripper: calibrated 0–100\nJoint keys: H close / Y open\nStep in normalized units').pack(side='left')
    gripper_box = ttk.Spinbox(grip, from_=.05, to=1, increment=.05, textvariable=grip_step, width=6)
    gripper_box.pack(side='left')
    # Handle jog letters before Tk's spinbox class inserts them as text.
    for box in (angle_box, gripper_box):
        box.bind('<KeyPress>', shortcut_down)
    button(grip, 'Close −', 'joint', 'gripper', -1, grip_step)
    button(grip, 'Open +', 'joint', 'gripper', 1, grip_step)
    finish_bar = ttk.Frame(frame)
    finish_bar.pack(fill='x', pady=10)
    start_mode = None
    if setup:
        root.title('Position arm for supervised test')
        def finish_setup(mode):
            nonlocal start_mode
            controller.release('Setup complete — holding')
            start_mode = mode
            root.destroy()
        ttk.Button(finish_bar, text='Start test from this pose',
                   command=lambda: finish_setup('next')).pack(side='left', expand=True)
        if allow_gripped:
            ttk.Button(finish_bar, text='Start already gripping',
                       command=lambda: finish_setup('already_gripped')).pack(side='left', expand=True)
    elif transfer_trial:
        root.title(f"Supervised transfer {transfer_trial['order']}/12")
        steps = [('start', 'Mark takeover pose' if jogger_handoff else 'Mark board-center start'),
                 ('pickup_ready', 'Mark ready to grip'),
                 ('lift_clear', 'Mark visibly clear of board'),
                 ('placement_hover', 'Mark destination hover'),
                 ('release_height', 'Mark immediately before opening'),
                 ('released_upright', 'Mark upright release'),
                 ('withdrawn', 'Mark arm returned and piece settled')]
        index = 0
        bar = ttk.Frame(frame)
        bar.pack(before=controls, fill='x')
        ttk.Label(bar, text=transfer_setup(transfer_trial), wraplength=700).pack(anchor='w')
        message = tk.StringVar(value='Jog manually and record each observed phase.')
        ttk.Label(bar, textvariable=message, wraplength=700).pack(anchor='w')

        def mark_transfer(failed=False):
            nonlocal index
            with controller.lock:
                if controller.exit or controller.fault or index == len(steps):
                    return
                controller.release()
                phase = steps[index][0]
                saved = controller.emit('supervised_transfer_stage', trial=transfer_trial['order'],
                                        stage='attempt_failed' if failed else phase, expected_stage=phase)
                if failed or (saved and index == len(steps)-1):
                    controller.stop('Trial ended — supervise recovery')
                elif saved:
                    index += 1
                    advance.configure(text=steps[index][1])
                    message.set('Phase saved. Jog manually to the next phase.')
                    if transfer_keys is not None:
                        print(f'Phase saved. {steps[index][1]}', flush=True)
                else:
                    message.set('Wait for fresh encoder and camera samples, then mark the phase again.')
                    if transfer_keys is not None:
                        print(message.get(), flush=True)
                if controller.exit:
                    advance.configure(state='disabled')
                    failure.configure(state='disabled')

        advance = ttk.Button(bar, text=steps[0][1], command=mark_transfer)
        advance.pack(side='left')
        failure = ttk.Button(bar, text='Failed — stop', command=lambda: mark_transfer(True))
        failure.pack(side='left')
        def mark_transfer_key(_):
            mark_transfer()
            return 'break'
        root.bind('<Return>', mark_transfer_key)
        if transfer_keys is not None:
            print(f'Enter marks each observed phase. In the terminal, F marks a failure and S stops.\n{steps[0][1]}',
                  flush=True)
    elif correction_rows:
        from robot_calibration.collection.rank4_corrections import marker_panel
        bar = ttk.Frame(frame)
        bar.pack(before=controls, fill='x')
        marker_panel(root, bar, controller, correction_rows)
    elif round_trip_pieces:
        root.title('Manual e4–f4 round-trip recordings')
        steps = [('pickup_ready', 'Ready to grip'), ('lift_clear', 'Piece visibly clear'),
                 ('placement_hover', 'At destination hover'), ('release_height', 'Ready to open'),
                 ('released_upright', 'Released upright and centered')]
        sequence = [(piece, yaw) for piece in round_trip_pieces for yaw in (0, 90)]
        trial = stage_index = leg = 0
        attempt = 1
        prompt = tk.StringVar()
        bar = ttk.Frame(frame)
        bar.pack(before=controls, fill='x')
        ttk.Label(bar, textvariable=prompt, wraplength=700).pack(anchor='w')
        def refresh_trial():
            if trial == len(sequence):
                prompt.set('Ten round trips saved. Press STOP to finish.')
                advance.configure(state='disabled')
                retry.configure(state='disabled')
                return
            piece, yaw = sequence[trial]
            route = 'f4 to e4' if leg else 'e4 to f4'
            prompt.set(f'Trial {trial+1}/10 · {piece} · starting yaw {yaw}° · {route} · attempt {attempt}')
            advance.configure(text=steps[stage_index][1])
        def record_stage(failed=False):
            nonlocal trial, leg, stage_index, attempt
            if trial == len(sequence):
                return
            piece, yaw = sequence[trial]
            with controller.lock:
                if controller.exit or controller.fault:
                    return
                controller.release()
                if not controller.emit('manual_round_trip', trial=trial+1, piece=piece,
                                       initial_yaw_deg=yaw, attempt=attempt, leg=leg+1,
                                       source='f4' if leg else 'e4', destination='e4' if leg else 'f4',
                                       stage='attempt_failed' if failed else steps[stage_index][0],
                                       expected_stage=steps[stage_index][0]):
                    prompt.set('Waiting for fresh feedback and camera frames. Click the marker again.')
                    return
            if failed:
                attempt += 1
                leg = stage_index = 0
            else:
                stage_index += 1
                if stage_index == len(steps):
                    stage_index = 0
                    leg += 1
                    if leg == 2:
                        trial += 1
                        attempt, leg = 1, 0
            refresh_trial()
        advance = ttk.Button(bar, command=record_stage)
        retry = ttk.Button(bar, text='Failed — reset this trial to e4', command=lambda: record_stage(True))
        advance.pack(side='left')
        retry.pack(side='left')
        refresh_trial()
    elif board_contacts:
        # File/rank of the lower-left cell at each shared intersection.
        points = ['d4', 'd2', 'b2', 'a1', 'f2', 'g1', 'f4',
                  'f6', 'g7', 'd6', 'b6', 'a7', 'b4']
        points = [(cell, 0) for cell in points]
        if board_23:
            points.extend((cell, height) for height in (60, 92)
                          for cell in ('d4', 'a1', 'g1', 'g7', 'a7'))
        if repeat_60:
            points = [('d4', 60), ('g7', 60)] * 2
        index = board_start - 1
        last_save = -1.
        label = tk.StringVar()
        def prompt():
            cell, height = points[index]
            f, r = cell
            g, t = chr(ord(f)+1), int(r)+1
            return f'{index+1}/{len(points)}   {f}{r}, {g}{r}, {f}{t}, {g}{t}   •   {height} mm above board'
        label.set(prompt())
        bar = ttk.Frame(frame)
        bar.pack(before=controls, fill='x')
        ttk.Label(bar, textvariable=label).pack(side='left')
        def save_contact():
            nonlocal index, last_save
            with controller.lock:
                if controller.exit or controller.fault or index >= len(points) or time.monotonic()-last_save < 1:
                    return
                controller.release()
                cell, height = points[index]
                data = dict(number=index+1, lower_left_cell=cell, intersection=prompt(),
                            landmark='fixed fingertip', target_height_mm=height)
                if height == 0:
                    data['surface_height_mm'] = 0
                if not controller.emit('board_manual_hover' if height else 'board_contact', **data):
                    label.set(prompt() + ' — wait for fresh camera and joint feedback, then click again')
                    return
                last_save = time.monotonic()
                index += 1
            if index == len(points):
                button.configure(state='disabled')
                label.set(f'{len(points)}/{len(points)} saved. Lift clear manually, then press STOP.')
            else:
                label.set(prompt())
        button = ttk.Button(bar, text='Save measurement and advance', command=save_contact)
        button.pack(side='right')
    elif f4_placements or low_hover:
        root.title('Manual f4 low-hover release' if low_hover else 'Manual f4 placements')
        bar = ttk.Frame(frame)
        bar.pack(before=controls, fill='x')
        phase = tk.StringVar()
        ttk.Label(bar, textvariable=phase).pack(anchor='w')
        trial = 1
        stage = 'setup'

        def mark_f4(next_stage):
            nonlocal trial, stage
            if (stage, next_stage) not in (('setup', 'descent_start'), ('descent_start', 'flat_gripped'),
                                            ('flat_gripped', 'released_flat')):
                return
            with controller.lock:
                if controller.exit or controller.fault:
                    return
                controller.release()
                controller.emit('manual_f4_placement', trial=trial,
                                split='validation' if trial == 4 else 'train', stage=next_stage)
            stage = next_stage
            if stage == 'released_flat' and trial < 4:
                trial += 1
                stage = 'setup'
            start.configure(state='normal' if stage == 'setup' else 'disabled')
            released.configure(state='normal' if stage == 'flat_gripped' else 'disabled')
            update_prompt()

        def update_prompt():
            instruction = {'setup': 'Jog to a low hover holding the knight over f4, then click Start descent.',
                           'descent_start': 'Lower manually. Press Enter when flat and still gripped.',
                           'flat_gripped': 'Open manually, then click Released flat if the knight stayed flat.',
                           'released_flat': 'All four placements marked. Press STOP to finish.'}[stage]
            phase.set(f'Trial {trial}/4 ({"validation" if trial == 4 else "train"}) — {instruction}')
        if low_hover:
            phase.set('Jog to your release height above f4. Press Enter while still holding the knight.')
            def mark_hover(outcome=None):
                nonlocal stage, start_mode
                expected = 'setup' if outcome is None else 'hover_marked'
                with controller.lock:
                    if stage != expected or controller.exit or controller.fault:
                        return
                    controller.release()
                    stage = 'hover_marked' if outcome is None else 'landing_observed'
                    controller.emit('manual_f4_low_hover', stage=stage, outcome=outcome)
                if finish_on_landing and outcome is not None:
                    start_mode = outcome
                    root.destroy()
                    return
                for widget in buttons:
                    widget.configure(state='normal' if outcome is None else 'disabled')
                phase.set('Open manually and select the observed landing.' if outcome is None
                          else 'Outcome recorded. Press STOP to finish.')
            buttons = []
            for label, value in [('Stayed upright on f4', 'upright_on_f4'),
                                 ('Tipped or landed off f4', 'tipped_or_off_f4')]:
                widget = ttk.Button(bar, text=label, state='disabled', command=lambda v=value: mark_hover(v))
                widget.pack(side='left')
                buttons.append(widget)
        else:
            start = ttk.Button(bar, text='Start descent', command=lambda: mark_f4('descent_start'))
            released = ttk.Button(bar, text='Released flat', state='disabled', command=lambda: mark_f4('released_flat'))
            start.pack(side='left')
            released.pack(side='left')
            update_prompt()
        # Consume Enter before Tk can activate a focused button (including STOP).
        def mark_flat(event):
            if low_hover:
                mark_hover()
            else:
                mark_f4('flat_gripped')
            return 'break'
        for key in ('<Return>', '<KP_Enter>'):
            root.bind_class('F4FlatMarker', key, mark_flat)
        def bind_marker(event):
            tags = event.widget.bindtags()
            if 'F4FlatMarker' not in tags:
                event.widget.bindtags(('F4FlatMarker', *tags))
        root.bind('<Map>', bind_marker)
    elif validation_reset:
        phase_bar = ttk.Frame(frame)
        phase_bar.pack(before=controls, fill='x')
        phase = tk.StringVar(value='Setup: jog to the pickup start, then mark ready.')
        ttk.Label(phase_bar, textvariable=phase).pack(anchor='w')
        def mark(stage):
            with controller.lock:
                if controller.exit or controller.fault:
                    return
                controller.release()
                if stage == 'e4_released_flat':
                    controller.emit('placement_reset_confirmed', stage=stage)
                else:
                    controller.emit('operator_confirmed', stage=stage)
            placed.configure(state='normal' if stage == 'e4_clear' else 'disabled')
            ready.configure(state='disabled')
            active = stage == 'e4_pickup_start'
            for widget in (clear, empty):
                widget.configure(state='normal' if active else 'disabled')
            phase.set({
                'e4_pickup_start': 'Pickup: mark the first lift outcome.',
                'e4_clear': 'Lower, open when flat, then mark Released flat if the knight stays flat on e4.',
                'e4_empty': 'Reset the gripper, then press STOP to end.',
                'e4_released_flat': 'Placement marked. Reset the gripper, then press STOP to end.',
            }[stage])
        ready = ttk.Button(phase_bar, text='Ready on e4', command=lambda: mark('e4_pickup_start'))
        clear = ttk.Button(phase_bar, text='Knight clear', state='disabled', command=lambda: mark('e4_clear'))
        empty = ttk.Button(phase_bar, text='Empty lift', state='disabled', command=lambda: mark('e4_empty'))
        placed = ttk.Button(phase_bar, text='Released flat on e4', state='disabled',
                            command=lambda: mark('e4_released_flat'))
        for widget in (ready, clear, empty, placed):
            widget.pack(side='left')
    elif record_e4:
        def mark_clear():
            with controller.lock:
                if controller.exit or controller.fault:
                    return
                controller.stop('Operator observed knight clear of e4')
                controller.emit('operator_confirmed', stage='e4_clear')
        ttk.Button(finish_bar, text='Knight visibly clear — finish recording',
                   command=mark_clear).pack(side='left', fill='x', expand=True)
    tk.Button(finish_bar, text='STOP — End session', bg='#b02020', fg='white', font=('', 16, 'bold'),
              command=controller.stop).pack(side='left', fill='x', expand=True)
    ttk.Label(frame, text='Hold: 10 Hz; ≤5°/s, ≤5 mm/s, ≤5 gripper units/s.\n'
              'Release/focus loss cancels pending increments; torque stays on. Esc pauses. Stop ends the session.\n'
              'Short clicks send one tap; no held-motion queue. Focus loss cancels unsent taps.').pack(anchor='w')
    root.bind_all('<ButtonRelease-1>', lambda event: release(event, True))
    root.bind('<FocusOut>', release)
    # Keep held keys marked down so auto-repeat cannot restart a cancelled jog.
    root.bind('<Escape>', lambda event: controller.release('Paused — press a jog control to continue'))
    def close_window():
        controller.stop('Window closed — recovery')
        if isinstance(controller.arm, MockArm) or controller.disconnected.is_set():
            root.destroy()

    root.protocol('WM_DELETE_WINDOW', close_window)
    def acknowledge():
        from tkinter import messagebox
        operator = getattr(controller.arm, 'operator', None)
        if isinstance(operator, PanelRecoveryOperator) and operator.awaiting.is_set():
            if messagebox.askyesno('Finish recovery',
                    'Have you supported the arm and any held piece and physically switched off motor power?',
                    default='no', parent=root):
                operator.confirmed.set()
    confirmation = ttk.Button(frame, text='Confirm physical power is off…', command=acknowledge)
    def refresh():
        if controller.disconnected.is_set() or ((setup or finish_on_landing) and controller.exit):
            root.destroy()
            return
        operator = getattr(controller.arm, 'operator', None)
        if isinstance(operator, PanelRecoveryOperator) and operator.awaiting.is_set():
            confirmation.pack(fill='x')
        if transfer_keys is not None and not controller.exit:
            try:
                key = transfer_keys.get_nowait()
            except Empty:
                pass
            else:
                mark_transfer(key == 'already_flat')
        controller.pulse()
        view = controller.snapshot()
        status.set(f"Active mode: {mode.get()} | {view['status']}")
        measurements.set('\n'.join(f'{j:16} {view["measured"][j]:8.3f} {"units" if j == "gripper" else "deg"}'
                                   for j in JOINTS) + '\nWrist XYZ (mm): ' + ', '.join(f'{x:.2f}' for x in view['wrist_mm']))
        root.after(25, refresh)
    refresh()
    root.mainloop()
    return start_mode


def confirm_jog(trial, limits, *, console, automatic=False, elbow_hold=False, wrist_check=False, prepare=None, elbow_probe=False, aligned_pickup=False, from_above=False, d4_b5_move=False, placement_restart=False):
    import tkinter as tk
    from tkinter import messagebox

    dialog = tk.Tk()
    dialog.withdraw()
    try:
        ranges = '\n'.join(f'{j}: {lo:.2f} to {hi:.2f} '
                           + ('units' if j == 'gripper' else 'degrees')
                           for j, (lo, hi) in limits.items())
        trial_prompt = transfer_setup(trial) + '\n\n' if trial else ''
        readiness = 'Confirm the arm is supported, jog path clear and power switch accessible.'
        if console:
            terminal = TerminalOperator()
            try:
                keys = StepKeys(terminal)
            except BaseException:
                terminal.close()
                raise
            try:
                terminal.discard_pending()
                mode = 'supervised automatic phases' if automatic else 'manual jogging'
                if aligned_pickup:
                    mode = 'the supervised d4 close and short lift'
                    readiness = ('White knight alone on d4 facing d5, open pads aligned, arm supported, '
                                 'path clear and switch in reach. Separate prompts authorize closing and lifting.')
                if from_above:
                    mode = 'the d4 pickup from hover'
                    readiness = ('White knight alone on d4 facing d5, arm supported above the piece, '
                                 'path clear and switch in reach. There will be local checks before descent, close and lift.')
                if d4_b5_move:
                    mode = 'the supervised d4 to b5 move'
                    readiness += ' Keep b5 and the rest of the board clear. Confirm the lifted grip before carry and the landing before opening.'
                if trial and (trial.get('square_transfer') or trial.get('profiled_square_transfer')):
                    mode = f"the supervised {trial['source']} to {trial['destination']} move"
                    readiness = (trial_prompt + 'Confirm the displayed setup, empty gripper, supported arm, '
                                 'clear path and accessible power switch. The current pose will be screened.')
                if placement_restart:
                    mode = 'placement from the supported b5 hover'
                    readiness = ('Verify the knight remains in the same grip above b5. Support the arm and piece for startup. '
                                 'Keep power-off within reach. Review the wrist image before descent and verify support before release.')
                if prepare is not None:
                    readiness = (trial_prompt + 'Confirm the board matches this move, the gripper is empty, '
                                 'the motor supply is on with torque off, the arm is supported, '
                                 'the path is clear and motor power-off is within reach. '
                                 'Registration and clearance checks run before energizing.')
                    if trial['order'] > 1:
                        readiness += ' Verify the previous piece landed upright in its destination.'
                if elbow_hold:
                    mode = 'the stationary elbow check'
                    readiness = ('Clear the board and gripper. Support the arm at the indicated pose with power on '
                                 'and torque off. Keep a catch support underneath and power-off within reach.')
                if wrist_check:
                    mode = 'the supported wrist check'
                    readiness = ('Remove the knight from d4 and empty the gripper. Keep the board and base in place. '
                                 'Support the arm near the recorded stop with motor supply on and torque off. '
                                 'Keep the wrist path and catch support clear and power-off within reach.')
                if elbow_probe:
                    mode = ('the short d4 descent with up to nine elbow, shoulder and wrist taps'
                            if elbow_probe == 'd4' else 'an empty-arm elbow test with up to three small taps')
                    if elbow_probe == 'hover':
                        mode = 'the screened d4 ruler hover with the ruler outside the motion path'
                    readiness = ('Confirm the board and gripper are empty, the supported pose and clear path match '
                                 'the passive capture, torque is off, supply on, and power-off is accessible.')
                if elbow_probe in ('pickup','lateral','entry','lower','checkpoints','finish'):
                    mode = 'the open-jaw d4 sideways correction' if elbow_probe == 'lateral' else 'the open-jaw d4 knight approach'
                    if elbow_probe == 'entry':
                        mode = 'the short open-jaw d4 descent to 28 mm'
                    if elbow_probe == 'checkpoints':
                        mode = 'two short open-jaw descents with a powered inspection between them'
                    if elbow_probe == 'finish':
                        mode = 'the remaining open-jaw descent to the 20.3 mm d4 checkpoint'
                    if elbow_probe == 'lower':
                        mode = 'the next 2 mm open-jaw d4 descent'
                    readiness = ('Confirm the white knight alone is centered on d4 facing rank 8, the ruler is clear, '
                                 'the empty open gripper is supported, the path is clear, and power-off is accessible.')
                keys.notify(f'{readiness}\nEnter authorizes energizing for {mode}. S stops.')
                while True:
                    event = keys.event(.1)
                    if event in ('next', 'stop', 'input-closed'):
                        if event == 'next' and prepare is not None:
                            prepare(keys)
                        return event == 'next'
            finally:
                keys.close()
        return messagebox.askokcancel('Start manual jog',
            f'{trial_prompt}{readiness} '
            f'OK starts this session and authorizes energizing the arm.\n\n{ranges}',
            parent=dialog, default='cancel')
    finally:
        dialog.destroy()


def require_transfer_preflight(directory, order, *, pickup_only=False):
    report = read_json(directory / 'clearance.json')
    if report.get('scope', 'transfer') != ('pickup_only' if pickup_only else 'transfer'):
        raise ValueError('Preflight scope differs from the requested transfer')
    if report['trial'] != order:
        raise ValueError('Automatic phases require a passed preflight for this trial')
    if report.get('automatic_start_ready') is False:
        raise ValueError('The passive preflight measured the arm below the high-start floor')
    if report['simulation_passed'] is False and report.get('outcome') in ('blocked', 'failed'):
        from .pick_and_place import PreflightRejected
        raise PreflightRejected(f"{report['outcome']} during {report.get('failure_phase')}: {report.get('reason')}")
    if report['simulation_passed'] is not True:
        raise ValueError('Automatic phases require a passed preflight for this trial')
    return report


def capture_game_preflight(args, trial_args, keys):
    from manipulation.controller.transfer_preflight import capture

    def check_stop():
        if keys.event(0) in ('stop', 'input-closed'):
            raise InterruptedError('Stopped during passive preflight')

    sheet, order = trial_args
    directory = args.automatic_transfer
    check_stop()
    capture(argparse.Namespace(sheet=Path(sheet), trial=int(order), session=args.session, port=args.port,
                               robot_id=args.robot_id, output=directory, fixed_camera=args.fixed_camera,
                               wrist_camera=args.wrist_camera), check_stop=check_stop)
    return run_clearance_check(['--sheet', sheet, '--trial', order, '--live', str(directory)],
                               directory, int(order), check_stop)


def run_clearance_check(arguments, directory, order, check_stop, *, pickup_only=False):
    from manipulation.controller.supervised_transfer import planner_environment
    check_stop()
    with subprocess.Popen([os.getenv('CHESS_SIM_PYTHON', '.venv-control/bin/python'),
                           '-m', 'manipulation.controller.trial1_clearance', *arguments,
                           '--output', str(directory / 'clearance.json')],
                          env=planner_environment()) as preflight:
        try:
            while preflight.poll() is None:
                check_stop()
                time.sleep(PERIOD)
        finally:
            if preflight.poll() is None:
                preflight.terminate()
        if preflight.returncode:
            raise RuntimeError('Registered clearance check failed')
    check_stop()
    return require_transfer_preflight(directory, order, pickup_only=pickup_only)


def main(argv=None, *, square_trial=None, game=None, withdrawal_restart=None, bench_knight_act=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('mock', 'lerobot'), default='mock')
    parser.add_argument('--session', type=Path, help='Reviewed hardware/initial, profile and limits paths')
    recording = parser.add_mutually_exclusive_group()
    recording.add_argument('--record-transfer-trial', nargs=2, metavar=('SHEET','NUMBER'),
                           help='Record one supervised manual transfer from the selected trial sheet')
    recording.add_argument('--preview-transfer-trial', nargs=2, metavar=('SHEET','NUMBER'),
                           help='Show a selected transfer setup without opening any devices')
    from robot_calibration.collection.rank4_corrections import SPLITS, schedule
    recording.add_argument('--record-rank4-corrections', choices=SPLITS,
                           help='Record one manual Experiment 4 session with the displayed setup sheet')
    parser.add_argument('--correction-first', type=int, help='First scheduled trial of this recording (1–24)')
    recording.add_argument('--test-d4-entry', type=Path, help='Run the short open-jaw descent at the aligned d4 knight')
    recording.add_argument('--test-d4-lateral', type=Path, help='Run one screened constant-height pan correction over the d4 knight')
    recording.add_argument('--test-d4-pickup-approach', type=Path, help='Run a screened open-jaw approach to the d4 knight')
    recording.add_argument('--test-d4-ruler-hover', type=Path, help='Run the screened 60 mm empty-arm d4 hover and ruler hold')
    recording.add_argument('--test-d4-descent', type=Path, help='Test the screened empty d4 descent excerpt')
    recording.add_argument('--test-elbow-tap', type=Path, help='Run the empty-arm probe using a fresh passive screen directory')
    recording.add_argument('--record-elbow-comparison', action='store_true',
                           help='Record both views and ordinary manual jog inputs for the elbow shadow comparison')
    recording.add_argument('--record-round-trips', nargs=5, choices=('pawn','knight','bishop','rook','queen','king'),
                           metavar='PIECE', help='Two manual e4–f4 round trips per selected piece')
    recording.add_argument('--repeat-60', action='store_true', help='Jog two visits each to the center and g7/h7/g8/h8 intersections at 60 mm')
    recording.add_argument('--board-23', action='store_true', help='Manually mark 13 board contacts and ten elevated intersections in one session')
    recording.add_argument('--board-contacts', action='store_true', help='Record 13 board intersections in one manual jog session')
    recording.add_argument('--record-f4-low-hover', action='store_true', help='Mark one manual release height and landing on f4')
    recording.add_argument('--record-f4-placements', action='store_true', help='Record four manual f4 placements. Trial 4 is held out.')
    recording.add_argument('--record-e4-pickup', action='store_true', help='Record manual e4 pickup with fixed/wrist video and mark visible clearance')
    parser.add_argument('--validation-reset', action='store_true', help='Mark the scored pickup interval and keep jogging for manual reset')
    parser.add_argument('--console-transfer', action='store_true', help='Confirm and mark a supervised transfer with console keys')
    parser.add_argument('--aligned-d4-pickup', action='store_true', help='Close and test-lift an operator-aligned d4 knight, then jog the set-down')
    parser.add_argument('--review-b5-wrist', action='store_true',
                        help='Review centering and facing b6 on the wrist image (included in --d4-b5-move)')
    parser.add_argument('--d4-b5-move', action='store_true', help='Continue the supervised d4 pickup through placement and withdrawal at b5')
    parser.add_argument('--resume-b5-placement', type=Path, help='Prior recording stopped at b5 while still gripping the knight')
    parser.add_argument('--d4-from-above', action='store_true', help='Start the supervised d4 knight pickup at the registered hover')
    parser.add_argument('--automatic-transfer', type=Path, help='Execute checked phases after console confirmation using a passed preflight')
    parser.add_argument('--capture-automatic-preflight', action='store_true',
                        help='Capture the game preflight after the single bench readiness confirmation')
    parser.add_argument('--compact-start', action='store_true',
                        help='Use the measured compact opening and supervised open-jaw alignment')
    parser.add_argument('--check-elbow-hold', action='store_true', help='Check the stationary hold at the archived Trial 1 approach pose')
    parser.add_argument('--check-wrist', action='store_true', help='Check the two empty-gripper wrist taps at the archived d4 stop')
    parser.add_argument('--fixed-camera', help='Fixed camera device or index')
    parser.add_argument('--angetube-camera',help='Optional side-view camera for open-jaw d4 entry')
    parser.add_argument('--wrist-camera', help='Wrist camera device or index')
    parser.add_argument('--wrist-resolution', type=int, nargs=2, default=(1280, 720),
                        metavar=('WIDTH', 'HEIGHT'))
    parser.add_argument('--registration', type=Path, help='Level-board calibration inputs for landmark recording')
    parser.add_argument('--port')
    parser.add_argument('--robot-id')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--resume-board-23', type=Path, help='Continue after the last saved mark in a previous board-23 directory')
    parser.add_argument('--resume-repeat-60', type=Path, help='Continue a four-mark 60 mm repeat session')
    args = parser.parse_args(argv)
    if args.correction_first is not None and (not args.record_rank4_corrections or not 1 <= args.correction_first <= 24):
        parser.error('--correction-first requires a rank 4 correction session and a number from 1 through 24')
    correction_rows = schedule(args.record_rank4_corrections)[(args.correction_first or 1)-1:] if args.record_rank4_corrections else None
    transfer_trial = square_trial
    trial_args = args.preview_transfer_trial or args.record_transfer_trial
    if trial_args:
        sheet, number = trial_args
        try:
            transfer_trial = load_transfer_trial(sheet, int(number))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    if args.preview_transfer_trial:
        print(transfer_setup(transfer_trial))
        return
    if args.test_d4_entry:
        args.test_elbow_tap = args.test_d4_entry
    if args.test_d4_lateral:
        args.test_elbow_tap = args.test_d4_lateral
    if args.test_d4_pickup_approach:
        args.test_elbow_tap = args.test_d4_pickup_approach
    if args.test_d4_ruler_hover:
        args.test_elbow_tap = args.test_d4_ruler_hover
    if args.test_d4_descent:
        args.test_elbow_tap = args.test_d4_descent
    if args.test_elbow_tap and not args.console_transfer:
        parser.error('--test-elbow-tap requires a local operator terminal')
    if args.console_transfer and not (transfer_trial or args.test_elbow_tap):
        parser.error('--console-transfer requires --record-transfer-trial')
    if args.automatic_transfer and not args.console_transfer:
        parser.error('--automatic-transfer requires --console-transfer')
    if args.capture_automatic_preflight and (not args.automatic_transfer or 'game_total' not in (transfer_trial or {})):
        parser.error('--capture-automatic-preflight requires an automatic game move')
    if args.compact_start and (not args.capture_automatic_preflight or transfer_trial['order'] != 1
                               or (transfer_trial['piece'], transfer_trial['source'], transfer_trial['destination'])
                               != ('knight', 'd4', 'b5')):
        parser.error('--compact-start requires live automatic preflight for the opening d4 to b5 knight move')
    if args.check_elbow_hold and (not args.console_transfer or transfer_trial['order'] != 1 or args.automatic_transfer):
        parser.error('--check-elbow-hold requires the Trial 1 console and runs on its own')
    if args.check_wrist and (not args.console_transfer or transfer_trial['order'] != 1
                            or args.automatic_transfer or args.check_elbow_hold):
        parser.error('--check-wrist requires the Trial 1 console and runs on its own')
    if args.review_b5_wrist and not args.d4_b5_move:
        parser.error('--review-b5-wrist requires --d4-b5-move')
    restart = None
    if args.resume_b5_placement and not args.d4_b5_move:
        parser.error('--resume-b5-placement requires --d4-b5-move and a fresh placement screen')
    choose_alternative = getattr(game, 'screen_before_pickup', False) is True
    profiled_square = bool(square_trial and square_trial.get('profiled_square_transfer'))
    full_move = bool((square_trial and not profiled_square) or args.d4_b5_move)
    from manipulation.piece_profiles import ROUND_TRIP_PIECES
    session_cameras = bool(full_move or game is not None or
                           (args.automatic_transfer and transfer_trial and transfer_trial['piece'] in ROUND_TRIP_PIECES))
    if full_move:
        if square_trial and (square_trial['piece'], square_trial['color'], square_trial['yaw_deg']) != ('knight', 'white', 90):
            parser.error('Powered square transfers require the rank-8-facing white knight ACT profile')
        args.review_b5_wrist = square_trial is None
        args.d4_from_above = True
        if not transfer_trial or not square_trial and transfer_trial['destination'] != 'b5':
            parser.error('--d4-b5-move requires b5 as the destination')
    if args.d4_from_above:
        args.aligned_d4_pickup = True
    sheet_preflight = None
    if args.aligned_d4_pickup and not square_trial:
        if (not args.automatic_transfer or args.capture_automatic_preflight or not args.angetube_camera
                or not transfer_trial or transfer_trial.get('game_total') != 1
                or (transfer_trial['source'], transfer_trial['piece'], transfer_trial['color']) != ('d4','knight','white')
                or transfer_trial['neighbors'] or transfer_trial['offset_mm'] != [0.,0.] or transfer_trial['yaw_deg'] != 90):
            parser.error('Aligned pickup requires the single centered white d4 knight setup and three cameras')
        passive = read_json(args.automatic_transfer / 'pose.json')
        if passive['torque'] != dict.fromkeys(JOINTS, 0):
            parser.error('Aligned pickup needs a torque-off start')
        expected = passive['final']
        phases = ('approach', 'descend', 'clamp', 'test-lift') if args.d4_from_above else ('clamp', 'test-lift')
        if args.d4_b5_move:
            phases += ('carry', 'lower', 'open', 'withdraw')
        if args.resume_b5_placement:
            previous = args.resume_b5_placement
            pickup = read_json(previous / 'lower' / 'request.json')
            with (previous / 'samples.jsonl').open() as stream:
                events = [json.loads(line) for line in stream]
            stop = next((i for i, e in enumerate(events) if e['event'] == 'automatic_jogger_handoff'
                         and e.get('phase') == 'lower'), None)
            if (stop is None or events[-1]['event'] != 'camera_recording_finished'
                    or not any(e['event'] == 'automatic_placement_act_handoff' for e in events[:stop])
                    or any(e['event'] == 'command' for e in events[stop:])
                    or pickup['trial'] != transfer_trial):
                parser.error('Resume requires a recorded b5 placement handoff with no later motor commands')
            loaded_jaw = next(e['raw']['gripper'] for e in events if e['event'] == 'automatic_phase_complete'
                              and e['phase'] == 'test-lift')
            opened_width = next((e['raw']['gripper'] for e in events if e['event'] == 'automatic_phase_complete'
                                 and e['phase'] == 'descend'), None)
            restart = dict(clamped_at=pickup['clamped_at'], registration=pickup['registration'], loaded_jaw=loaded_jaw,
                           opened_width=opened_width)
            phases = ('lower', 'open', 'withdraw')
        for phase in phases:
            folder = args.automatic_transfer / phase
            request = read_json(folder / 'request.json')
            screened = read_json(folder / 'plan.json')
            if (request['trial'] != transfer_trial or request['phase'] != phase or screened['phase'] != phase
                    or not screened['clearance']['clear'] or screened['start'] != request['start']
                    or bool(request.get('d4_b5_move')) != args.d4_b5_move
                    or bool(request.get('d4_from_above')) != args.d4_from_above
                    or any(request['start'][j] != expected[j] for j in (ARM if phase == 'test-lift' else JOINTS))):
                parser.error('Pickup screen does not match the passive start and trial')
            if restart and (request.get('clamped_at') != restart['clamped_at']
                            or request.get('clamp_registration') != restart['registration']):
                parser.error('Placement screen does not use the attachment from the recorded pickup')
            if restart and phase == 'lower' and screened.get('transit_clearance_rows'):
                # Use this fresh loaded start screen on the live encoder reread.
                regions = [(screened['start'], screened['transit_clearance_rows'][0])]
                if screened.get('landing_rows'):
                    regions.append((screened['landing_centers'][0], screened['landing_rows'][0]))
                restart['entry_regions'] = regions
            expected = screened['goals'][screened['screened_release_index'] if restart and phase == 'lower' else -1]
    elif args.automatic_transfer and not args.capture_automatic_preflight and not square_trial:
        try:
            sheet_preflight = require_transfer_preflight(args.automatic_transfer, transfer_trial['order'])
        except (OSError, ValueError, KeyError) as exc:
            parser.error(str(exc))
    if args.output is None:
        parser.error('--output is required for a jog or recording session')
    board_start = 1
    resume = args.resume_repeat_60 or args.resume_board_23
    if resume:
        if args.resume_repeat_60 and not args.repeat_60:
            parser.error('--resume-repeat-60 requires --repeat-60')
        if args.resume_board_23 and not args.board_23:
            parser.error('--resume-board-23 requires --board-23')
        previous = json.loads((resume/'metadata.json').read_text())
        with (resume/'samples.jsonl').open() as source:
            rows = [json.loads(line) for line in source if line.endswith('\n')]
        operation = 'repeat_60' if args.repeat_60 else 'board_23'
        if not any(r.get('operation') == operation for r in rows):
            parser.error(f'Previous recording is not a {operation} session')
        numbers = [r['number'] for r in rows if r['event'] in ('board_contact','board_manual_hover')]
        first = previous.get('board_start', 1)
        if numbers != list(range(first, first+len(numbers))):
            parser.error('Previous measurement numbering is discontinuous')
        board_start = first + len(numbers)
        if board_start > (4 if args.repeat_60 else 23):
            parser.error('All measurements are already saved')
    args.board_contacts = args.board_contacts or args.board_23 or args.repeat_60
    if args.backend == 'lerobot' and not all((args.session, args.port, args.robot_id)):
        parser.error('Hardware needs --session, --port, --robot-id in a local terminal')
    if args.record_round_trips and len(set(args.record_round_trips)) != 5:
        parser.error('Choose five distinct piece types')
    recording_enabled = (args.test_elbow_tap or args.record_elbow_comparison or transfer_trial or correction_rows or args.record_round_trips or args.board_contacts or args.record_e4_pickup
                         or args.record_f4_placements or args.record_f4_low_hover)
    if recording_enabled and args.backend != 'lerobot':
        parser.error('Camera recording needs the hardware backend')
    if recording_enabled and not (args.fixed_camera and args.wrist_camera):
        parser.error('Camera recording requires --fixed-camera and --wrist-camera')
    if min(args.wrist_resolution) <= 0:
        parser.error('Wrist resolution must be positive')
    if args.board_contacts and args.registration is None:
        parser.error('Landmark recording requires --registration')
    if args.validation_reset and not args.record_e4_pickup:
        parser.error('--validation-reset requires --record-e4-pickup')
    from robot_calibration.collection.start_registration import Registration, board_landmark, capture_registration, displacement, median_fit
    registration = Registration(args.registration) if args.registration is not None else None
    args.output.mkdir(parents=True, exist_ok=False)
    trace = (args.output / 'samples.jsonl').open('x', buffering=1)
    cameras = None
    trace_lock = threading.Lock()
    last_feedback = None
    transfer_complete = False
    automatic_stop_reason = None
    active_contact = None
    def emit(event, **data):
        nonlocal last_feedback, transfer_complete, automatic_stop_reason
        if event in ('automatic_check_failed', 'automatic_fault', 'automatic_stopped'):
            automatic_stop_reason = f'{data["phase"]}: {data["reason"]}'
        if cameras is not None and event == 'feedback':
            cameras.check()
        with trace_lock:
            now = time.monotonic()
            if args.test_elbow_tap or transfer_trial or correction_rows or args.record_round_trips or args.board_contacts or args.record_f4_placements or args.record_f4_low_hover:
                if event == 'feedback':
                    last_feedback = dict(feedback_monotonic=data.get('feedback_monotonic', now), ticks=data['registers']['Present_Position'].copy())
                elif (event == 'manual_round_trip'
                      or (event == 'rank4_correction' and data['stage'] != 'failed_or_uncertain')
                      or event in ('elbow_probe_confirmed', 'ruler_hover_marked', 'pickup_approach_observed', 'd4_inspection_hold', 'd4_manual_takeover', 'd4_tracking_resumed', 'automatic_operator_confirmed', 'automatic_phase_ready', 'automatic_tracking_settled', 'automatic_phase_complete',
                                   'wrist_check_operator_confirmed', 'automatic_powered_replan_start', 'automatic_powered_resumed',
                                   'automatic_pickup_alignment_review')
                      or (event == 'supervised_transfer_stage' and data['stage'] != 'attempt_failed')):
                    if last_feedback is None or now-last_feedback['feedback_monotonic'] > .3:
                        return False
                    samples = {v:cam.latest_sample for v,cam in cameras.cameras.items()}
                    fresh = {v: f for v, f in samples.items() if f is not None and 0 <= now-(origin+f[1]) <= .3}
                    if len(fresh) != len(samples):
                        if not (session_cameras and event.startswith('automatic_') and 'angetube' in fresh):
                            return False
                        data['missing_views'] = sorted(samples.keys() - fresh.keys())
                        samples = fresh
                    if event in ('pickup_approach_observed','d4_inspection_hold','d4_manual_takeover','d4_tracking_resumed') and max(f[1] for f in samples.values())-min(f[1] for f in samples.values()) > .15:
                        return False
                    data.update(last_feedback, frames={v:f[0] for v,f in samples.items()})
                elif event in ('board_contact', 'board_manual_hover'):
                    if last_feedback is None or now-last_feedback['feedback_monotonic'] > .3:
                        return False
                    sample = cameras.cameras['fixed'].latest_sample
                    if sample is None or now - (origin + sample[1]) > .3:
                        return False
                    index, frame_time, frame = sample
                    observation = registration.measure(frame, manual=True)
                    data.update(last_feedback, fixed_frame=index, frame_time_s=frame_time,
                                registration=observation,
                                target_board_m=board_landmark(data['lower_left_cell'], registration.pitch_m,
                                                              data['target_height_mm'] / 1000,
                                                              intersection=True)[:3].tolist())
                    message = f"Saved {data['number']}: {observation['status']}, markers {observation['ids']}"
                    print(message, flush=True)
                elif event in ('manual_f4_placement', 'manual_f4_low_hover') and last_feedback:
                    data.update(last_feedback)
            if active_contact is not None and event.startswith(('automatic_', 'supervised_piece_', 'act_')):
                trial = active_contact.trial
                data.update(piece=trial['piece'], source=trial['source'], destination=trial['destination'])
                data.setdefault('phase', active_contact.phase)
                action = active_contact.action or {}
                if data.get('model_digest') is None:
                    phase = data['phase']
                    actor = {'clamp': active_contact.policies.pickup, 'open': active_contact.policies.release}.get(phase)
                    data['model_digest'] = data.get('model_sha256') or action.get('model_sha256') or (actor and actor.digest)
                data.setdefault('predicted_action', data.get('intent', action.get('intent')))
                data.setdefault('raw', data.get('ticks') or (last_feedback and last_feedback['ticks']))
                if data.get('frames') is None:
                    data['frames'] = {v: f[0] for v,cam in cameras.cameras.items()
                                      if (f := cam.latest_sample) is not None}
                if event == 'automatic_jog_tap':
                    data.update(command=data['raw_target'], decision_frames=action.get('frames'),
                                observation_time=action.get('observation_time'),
                                observation_ticks=action.get('observation_ticks'), close_step=action.get('close_step'))
                data.setdefault('first_failure', active_contact.first_failure)
            trace.write(json.dumps(dict(event=event, time_monotonic=now, **data), allow_nan=False) + '\n')
            if event == 'supervised_transfer_stage' and data['stage'] == 'withdrawn':
                transfer_complete = True
            return True
    piece_policies = {}
    arm = None
    worker = None
    hold_result = None
    jogger_handoff = False
    recovery_reason = 'Startup failed'
    try:
        if args.backend == 'mock':
            profile = dict(joint_order=list(ARM), joint_mapping=dict(joints={
                j: dict(sign=1, scale=1, offset_deg=0) for j in ARM}))
            limits = {j: [-80, 80] for j in ARM} | {'gripper': [0, 100]}
            arm = MockArm()
            arm.connect()
            arm.enable(arm.read())
        else:
            session = read_json(args.session)
            profile = read_json(Path(session['profile']))
            limits = read_limits(Path(session['limits']))
            # Load model and verify the mapping before touching the serial bus.
            WristIK(profile).pose(session['initial'])
            if args.d4_from_above or game is not None:
                from manipulation.controller.e4_act import B5_PLACEMENT_MODEL, D4_PICKUP_MODEL, D4_PICKUP_SHA256, GraspACT, HeightAwareRelease, VIEWS
                model, digest = D4_PICKUP_MODEL, D4_PICKUP_SHA256
                if bench_knight_act:
                    from manipulation.controller.e4_act import BENCH_KNIGHT_PICKUP_MODEL, BENCH_KNIGHT_PICKUP_SHA256
                    model, digest = BENCH_KNIGHT_PICKUP_MODEL, BENCH_KNIGHT_PICKUP_SHA256
                grasp_actor = GraspACT(profile, model, expected_digest=digest)
                if full_move or game is not None:
                    place_actor = GraspACT(profile, B5_PLACEMENT_MODEL)
                    release_head = HeightAwareRelease(place_actor.digest)
            if square_trial is not None or game is not None:
                from manipulation.controller.piece_act import load_policies, RELEASE_MODE
                piece_policies = load_policies(session, profile, RELEASE_MODE if game is not None else [square_trial['piece']])
                if piece_policies:
                    emit('contact_policies_verified', policies={k:p.identity() for k,p in piece_policies.items()})
                if square_trial and square_trial.get('bench_pickup_only') and (game is not None or square_trial['piece'] not in piece_policies):
                    raise ValueError('Session 3 pickup-only requires its supervised contact policies')
            require_unowned_port(args.port)
            if args.check_elbow_hold:
                from manipulation.controller.supervised_transfer import ELBOW_HOLD_REFERENCE, check_elbow_hold_start, encode_raw, measure_elbow_hold
                print(f'Empty-arm pose for the Trial 1 hold check (ticks): {ELBOW_HOLD_REFERENCE}', flush=True)
            if args.check_wrist:
                from manipulation.controller.supervised_transfer import WRIST_CHECK_RUN, WRIST_CHECK_START, check_wrist_start, encode_raw, measure_wrist_check
                wrist_registration = read_json(WRIST_CHECK_RUN / 'registration.json')['observations']
                print(f'Recorded wrist-check pose (ticks) {WRIST_CHECK_START}', flush=True)
            if args.compact_start:
                print('Leave the arm supported in its current pose with torque off. The demo measures it and '
                      'checks whether it can start there before energizing.', flush=True)
            confirmation = dict(console=args.console_transfer, automatic=bool(args.automatic_transfer),
                                elbow_hold=args.check_elbow_hold, wrist_check=args.check_wrist)
            if args.aligned_d4_pickup:
                confirmation['aligned_pickup'] = True
                if args.d4_from_above:
                    confirmation['from_above'] = True
                    confirmation['d4_b5_move'] = full_move
                    if restart:
                        confirmation['placement_restart'] = True
            if args.test_elbow_tap:
                from robot_calibration.collection.elbow_tap_probe import checked_origin, run_probe
                hover = None
                if args.test_d4_entry:
                    from robot_calibration.collection.elbow_tap_probe import entry_steps
                    from robot_calibration.kinematics import fixed_tip_point
                    entry = read_json(args.test_d4_entry / 'entry-screen.json')
                    if entry.get('segment') in ('two-checkpoints','finish-checkpoint'):
                        passive = read_json(args.test_d4_entry / 'pose.json')
                        if passive.get('final') != entry['origin'] or passive.get('torque') != dict.fromkeys(JOINTS,0):
                            raise ValueError('Checkpoint session requires the matching torque-off passive capture')
                    hover = entry_steps(entry)
                    probe_origin = entry['origin']
                    tip = fixed_tip_point(read_json(Path('runs/robot-calibration/board23-tip-analysis/filtered/results.json')))
                elif args.test_d4_lateral:
                    from robot_calibration.collection.elbow_tap_probe import lateral_steps
                    from robot_calibration.kinematics import fixed_tip_point
                    lateral_plan = read_json(args.test_d4_lateral / 'lateral-screen.json')
                    probe_origin = lateral_plan['origin']
                    hover = lateral_steps(lateral_plan)
                    tip = fixed_tip_point(read_json(Path('runs/robot-calibration/board23-tip-analysis/filtered/results.json')))
                else:
                    probe_origin = checked_origin(read_json(args.test_elbow_tap / 'screen.json'), descent=bool(args.test_d4_descent))
                if args.test_d4_ruler_hover or args.test_d4_pickup_approach:
                    from robot_calibration.collection.elbow_tap_probe import hover_steps
                    report = read_json(args.test_elbow_tap / ('pickup-screen.json' if args.test_d4_pickup_approach else 'hover-screen.json'))
                    if checked_origin(report) != probe_origin:
                        raise ValueError('Hover screen and passive start differ')
                    hover = hover_steps(report, probe_origin, pickup=bool(args.test_d4_pickup_approach))
                confirmation['elbow_probe'] = {'two-checkpoints':'checkpoints','lower-two-mm':'lower','finish-checkpoint':'finish'}.get(entry.get('segment'),'entry') if args.test_d4_entry else 'lateral' if args.test_d4_lateral else 'pickup' if args.test_d4_pickup_approach else 'hover' if hover is not None else 'd4' if args.test_d4_descent else True
            if args.capture_automatic_preflight:
                def prepare(keys):
                    nonlocal sheet_preflight
                    sheet_preflight = capture_game_preflight(args, trial_args, keys)
                confirmation['prepare'] = prepare
            try:
                # Explicit execution of a square transfer starts the session.
                ready = (square_trial is not None and not profiled_square) or confirm_jog(transfer_trial, limits, **confirmation)
            except InterruptedError as exc:
                print(exc, flush=True)
                return 3
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                if not args.capture_automatic_preflight:
                    raise
                print(f'Game preflight blocked: {exc}', flush=True)
                return 4
            if not ready:
                return 3 if args.console_transfer else None
            if args.test_elbow_tap or args.automatic_transfer or args.check_elbow_hold or args.check_wrist:
                def interrupt_staged(*_):
                    raise KeyboardInterrupt('Supervised session interrupted')
                signal.signal(signal.SIGTERM, interrupt_staged)
            arm = LeRobotArm(args.port, args.robot_id)
            hardware = connect_square_transfer(arm, args.port, emit) if square_trial is not None else arm.connect()
            if hardware != session['hardware']:
                raise RuntimeError('Hardware/calibration/gains differ from reviewed passive snapshot')
            raw = confirmed_pose_ticks(arm.bus)
            check_positions(arm.read(), limits)
            # The square-transfer recovery trace 5cl8_edj settled four ticks from the hold.
            arm.prepare_recovery(Path(session['recovery']), limits, args.output,
                                 shoulder_settle_ticks=4 if square_trial is not None else None)
            if not args.capture_automatic_preflight and square_trial is None:
                arm.operator.discard_pending()
            arm.operator = StepKeys(arm.operator) if args.console_transfer else guards.PowerOperator(arm.operator)
            initial = arm.read()
            check_positions(initial, limits)
            emit('preflight', session=session, hardware=hardware)
            if recording_enabled:
                from manipulation.controller.powered_placement import StereoRecorder
                origin = time.monotonic()
                fixed_size = tuple(registration.lens['image_size_wh']) if registration else (1920, 1080)
                cameras = StereoRecorder(args.fixed_camera, args.wrist_camera, side_name='wrist',
                                         side_resolution=tuple(args.wrist_resolution), fixed_resolution=fixed_size)
                if args.angetube_camera:
                    from manipulation.controller.pickup_trial import VideoRecorder
                    cameras.cameras['angetube'] = VideoRecorder(args.angetube_camera,15,(1280,720))
                if session_cameras:
                    for name, camera in cameras.cameras.items():
                        camera.on_connection = lambda event, frame, view=name: emit(event, view=view, next_frame=frame)
                emit('camera_setup', origin_monotonic=origin, angetube=args.angetube_camera, fixed=args.fixed_camera, wrist=args.wrist_camera,
                     operation='d4_knight_entry' if args.test_d4_entry else 'd4_knight_lateral' if args.test_d4_lateral else 'd4_knight_pickup_approach' if args.test_d4_pickup_approach else 'd4_ruler_hover' if args.test_d4_ruler_hover else 'd4_descent_probe' if args.test_d4_descent else 'elbow_tap_probe' if args.test_elbow_tap else 'elbow_controller_comparison' if args.record_elbow_comparison else 'rank4_corrections' if correction_rows else 'supervised_transfer' if transfer_trial else 'manual_round_trips' if args.record_round_trips else 'repeat_60' if args.repeat_60 else 'board_23' if args.board_23 else 'board_contacts' if args.board_contacts else 'manual_f4_low_hover' if args.record_f4_low_hover else 'manual_f4_placements' if args.record_f4_placements else 'manual_e4_pickup', start_ticks=raw)
                def check_camera_start():
                    cameras.check()
                    event = arm.operator.event(0) if args.console_transfer else None
                    if event in ('stop', 'input-closed'):
                        raise InterruptedError('Stopped before energizing while waiting for cameras')
                    return event

                cameras.start(args.output, origin, **({'poll': check_camera_start} if session_cameras else {}))
                if (args.record_f4_placements or args.record_f4_low_hover) and registration:
                    index, frame_time, frame = cameras.cameras['fixed'].latest_sample
                    observation = registration.measure(frame, manual=True)
                    emit('registration_preview', frame=index, frame_time_s=frame_time,
                         observation=observation)
                if args.test_elbow_tap or args.record_elbow_comparison or correction_rows or transfer_trial or args.record_e4_pickup or args.record_round_trips:
                    if args.console_transfer:
                        print('Capturing fresh board and base markers before energizing. Keep the setup still.', flush=True)
                    if square_trial:
                        from manipulation.controller.pick_and_place import screen_move
                        def poll_screen(*, prompt=False):
                            event = check_camera_start()
                            time.sleep(PERIOD)
                            if prompt:
                                return None, event

                        def passive_start(candidate, directory):
                            directory.mkdir(parents=True)
                            capture_registration(cameras.cameras['fixed'], [], directory, check_session=check_camera_start,
                                                 square=candidate['source'], wait_for_markers=True)
                            passive = dict(final=confirmed_pose_ticks(arm.bus),
                                           torque=arm.bus.sync_read('Torque_Enable', normalize=False, num_retry=0))
                            write_json(directory / 'pose.json', passive)
                            return passive, read_json(directory / 'registration.json')['observations']

                        if withdrawal_restart is None and choose_alternative:
                            def screen_first(candidate):
                                directory = game.turn_dir() / 'preflight'
                                passive, markers = passive_start(candidate, directory)
                                screen_move(candidate, passive, markers, hardware, profile, limits, directory, poll_screen)
                                return passive, directory
                            square_trial, (passive, args.automatic_transfer) = game.screen_candidates(
                                square_trial, screen_first, poll_screen)
                            transfer_trial = square_trial
                            if not profiled_square and square_trial.get('profiled_square_transfer'):
                                # An initial knight skips the profile startup prompt.
                                # Preserve that readiness check if the replacement needs it.
                                if not confirm_jog(square_trial, limits, console=args.console_transfer, automatic=True):
                                    return 3
                            args.aligned_d4_pickup = bool(square_trial.get('square_transfer'))
                        else:
                            directory = args.automatic_transfer
                            passive, screened = passive_start(square_trial, directory)
                            if withdrawal_restart is None:
                                screen_move(square_trial, passive, screened, hardware, profile, limits, directory, poll_screen)
                        if withdrawal_restart is not None:
                            from manipulation.controller.supervised_transfer import plan_phase
                            if passive['torque'] != dict.fromkeys(JOINTS, 0):
                                raise ValueError('Withdrawal preflight requires six torque-off readings')
                            if hardware['calibration'] != withdrawal_restart['calibration']:
                                raise ValueError('Calibration changed since the recorded release')
                            low, high = withdrawal_restart['opening_window']
                            if not low <= passive['final']['gripper'] <= high:
                                raise ValueError(f"Measured jaw {passive['final']['gripper']} outside release window {low}–{high}")
                            shift, yaw = displacement(median_fit(withdrawal_restart['release_registration']),
                                                      median_fit(screened), square_trial['destination'])
                            if np.linalg.norm(shift) > .001 or abs(yaw) > np.deg2rad(.4):
                                raise ValueError('Board moved relative to the arm since release')
                            request = dict(trial=square_trial, registration=screened, profile=profile, limits=limits,
                                           calibration=hardware['calibration'], aligned_d4_pickup=True, d4_from_above=True,
                                           phase='withdraw', start=passive['final'], held=passive['final'])
                            for key in ('clamped_at', 'clamp_registration', 'before_open'):
                                request[key] = withdrawal_restart[key]
                            retreat = plan_phase(request, directory / 'withdraw', poll_screen)
                            endpoint = retreat['goals'][-1]
                            plan_phase(request | dict(phase='observe-end', start=endpoint, held=endpoint),
                                       directory / 'observe-end', poll_screen)
                        if game is not None:
                            game.verify_before_start(poll_screen)
                    registered_output = game.turn_dir() if choose_alternative else args.output
                    capture_registration(cameras.cameras['fixed'], [], registered_output,
                                         check_session=check_camera_start,
                                         **({'square': transfer_trial['source'], 'wait_for_markers': True} if session_cameras else {}))
                    if args.automatic_transfer or args.test_elbow_tap:
                        observations = read_json(registered_output / 'registration.json')['observations']
                        screened = read_json((args.automatic_transfer or args.test_elbow_tap) / 'registration.json')['observations']
                        shift, yaw = displacement(median_fit(screened), median_fit(observations),
                                                  transfer_trial['source'] if session_cameras else 'd4')
                        if np.linalg.norm(shift) > .001 or abs(yaw) > np.deg2rad(.4):
                            raise ValueError('Board or arm base moved since the preflight. Register and check again')
                    if args.check_wrist:
                        observations = read_json(args.output / 'registration.json')['observations']
                        shift, yaw = displacement(median_fit(wrist_registration), median_fit(observations), 'd4')
                        if np.linalg.norm(shift) > .001 or abs(yaw) > np.deg2rad(.4):
                            print('Board or arm base moved relative to the recorded wrist-check setup.', flush=True)
                            return 4
                cameras.check()
                if session_cameras:
                    while any((sample := cam.latest_sample) is None or time.monotonic() - (origin + sample[1]) > .3
                              for cam in cameras.cameras.values()):
                        check_camera_start()
                        time.sleep(PERIOD)
                initial = arm.read()
                check_positions(initial, limits)
            if args.test_elbow_tap or args.automatic_transfer or args.check_elbow_hold or args.check_wrist:
                raw = confirmed_pose_ticks(arm.bus)
                initial = arm.normalized_positions(raw)
                check_positions(initial, limits)
            if args.test_elbow_tap:
                if any(abs(raw[j] - probe_origin[j]) > 2 for j in JOINTS):
                    raise ValueError('Arm moved since the passive screen. Capture the supported pose again.')
                initial = guards.encode_raw(arm, raw)
                check_positions(initial, limits)
            if args.check_elbow_hold:
                emit('elbow_hold_start', raw=raw, reference=ELBOW_HOLD_REFERENCE)
                if not check_elbow_hold_start(raw):
                    return 4
                initial = encode_raw(arm, raw, limits)
            if args.check_wrist:
                emit('wrist_check_start', raw=raw, reference=WRIST_CHECK_START)
                if not check_wrist_start(raw):
                    print(f'Measured pose {raw} is outside the wrist-check start. Reposition with support.', flush=True)
                    return 4
                initial = encode_raw(arm, raw, limits)
            if args.automatic_transfer:
                if args.aligned_d4_pickup:
                    if any(abs(raw[j] - passive['final'][j]) > 2 for j in JOINTS):
                        raise ValueError('Aligned pose shifted since the passive check')
                    initial = guards.encode_raw(arm, raw)
                from robot_calibration.collection.start_registration import transfer_start_message, transfer_start_setup
                setup = transfer_start_setup(transfer_trial, observations, profile, hardware['calibration'], raw)
                emit('automatic_start_setup', raw=raw, **setup)
                print(transfer_start_message(setup), flush=True)
                if not setup['automatic_start_ready']:
                    return 4
            if args.capture_automatic_preflight and arm.operator.event(0) in ('stop', 'input-closed'):
                return 3
            try:
                def poll_seed():
                    if arm.operator.event(0) in ('stop', 'input-closed'):
                        raise InterruptedError('Operator stopped startup verification')
                guards.seed_and_verify(arm, initial, JOINTS, lambda event, values: emit(event, values=values),
                                       **({'poll': poll_seed} if square_trial else {}))
            except (OSError, RuntimeError) as exc:
                recovery_reason = f'Startup verification failed: {exc}'
                emit('startup_failed', error=repr(exc))
                print(recovery_reason, flush=True)
                raise
        controller = JogController(arm, limits, WristIK(profile), emit, wait_for_cooling=session_cameras)
        if args.backend == 'lerobot':
            controller.goal = dict(initial)  # Seeded goal is distinct from measured feedback.
        (args.output / 'metadata.json').write_text(json.dumps(dict(backend=args.backend,
            physical_validation=False, profile=profile, limits=limits,
            automatic_release=(piece_policies[transfer_trial['piece']].mode == 'act' and not transfer_trial.get('bench_pickup_only')
                               if transfer_trial and transfer_trial['piece'] in piece_policies else bool(args.automatic_transfer)),
            **({'contact_policies': {k:p.identity() for k,p in piece_policies.items()}} if piece_policies else {}),
            **({'placement_restart_from': str(args.resume_b5_placement)} if restart else {}),
            **({'supervised_transfer': transfer_trial} if transfer_trial else {}),
            **({'trial_sheet_sha256': sha256(Path(trial_args[0]))} if trial_args else {}),
            **({'rank4_correction_schedule': correction_rows} if correction_rows else {}),
            **({'round_trip_pieces':args.record_round_trips, 'initial_yaws_deg':[0,90]} if args.record_round_trips else {}),
            **({'trial_splits': ['train', 'train', 'train', 'validation']} if args.record_f4_placements else {}),
            **({'board_start':board_start, 'continued_from':str(resume.resolve()) if resume else None} if args.board_23 or args.repeat_60 else {}),
            source_sha256=sha256(Path(__file__)),
            git_revision=subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True,
                                        text=True).stdout.strip()), indent=2))
        if args.test_elbow_tap:
            recovery_reason = 'Empty-arm elbow probe interrupted'
            lateral_height = None
            pan_limit = 3
            if args.test_d4_lateral:
                pan_limit = min(b['shoulder_pan'] if isinstance(b,dict) else b for b in lateral_plan['widths'])
                def lateral_height(raw):
                    return 1000*(controller.ik.pose(arm.normalized_positions(raw)) @ tip)[2]
            entry_point = None
            if args.test_d4_entry:
                def entry_point(raw):
                    return 1000*(controller.ik.pose(arm.normalized_positions(raw)) @ tip)[:3]
            result = run_probe(controller, probe_origin, descent=bool(args.test_d4_descent), hover=hover,
                               pickup=bool(args.test_d4_pickup_approach or args.test_d4_lateral or args.test_d4_entry),
                               lateral_height=lateral_height, pan_limit=pan_limit, entry_point=entry_point,
                               lower_two_mm=bool(args.test_d4_entry and entry.get('segment') in ('lower-two-mm','two-checkpoints','finish-checkpoint')),
                               entry_report=entry if args.test_d4_entry else None,
                               offer_end_handoff=bool(args.test_d4_entry and args.angetube_camera
                                                      and entry.get('segment') in ('two-checkpoints','finish-checkpoint')))
            recovery_reason = result.get('reason', result['outcome'])
            emit('elbow_probe_finished', **result)
            write_json(args.output / 'elbow-probe.json', result)
            if result['outcome'] != 'manual_takeover':
                print(f'Elbow test result: {recovery_reason}. Follow the supported power-off prompt.', flush=True)
                return 0 if result['outcome'] in ('followed', 'segment_followed', 'ruler_hold_marked', 'open_jaw_approach_recorded') else 4
            jogger_handoff = True
            controller.jogger_handoff = True
            print('Automatic descent paused. Opening the guarded jogger on the existing powered connection.', flush=True)
        if args.check_elbow_hold:
            recovery_reason = 'Elbow hold check interrupted or faulted'
            hold_result = measure_elbow_hold(controller, lambda: last_feedback['ticks'])
            recovery_reason = hold_result['reason'] or 'Elbow hold check completed'
            emit('elbow_hold_finished', **hold_result)
            print(recovery_reason, flush=True)
        elif args.check_wrist:
            recovery_reason = 'Wrist check interrupted or faulted'
            result = measure_wrist_check(controller)
            recovery_reason = result['reason'] or 'Supported wrist check completed'
            emit('wrist_check_finished', **result)
            path = args.output / 'wrist-check.json'
            write_json(path, result)
            passed = result['tracking_passed']
            print(f'Wrist check {"PASS" if passed else "FAIL"}. Measured {result["final_raw"]["wrist_flex"]} ticks. '
                  f'{recovery_reason}. Report saved in {path}', flush=True)
            return 0 if passed else 4
        else:
            if args.automatic_transfer:
                from manipulation.controller.supervised_transfer import JOGGER_HANDOFF, run
                recovery_reason = 'Automatic transfer interrupted or faulted'
                def query_actor(actor, stage, cycle, *, return_action=False):
                    from manipulation.controller.e4_act import VIEWS
                    def observation():
                        return (last_feedback['feedback_monotonic'], last_feedback['ticks'],
                                [cameras.cameras[v].latest_sample for v in VIEWS])
                    return actor.query(stage, cameras.cameras, cycle, observation, hardware['calibration'],
                                       origin, lambda event, values: emit(event, **values), return_action=return_action,
                                       wait_for_cameras=full_move or active_contact is not None,
                                       **({'trace_contact': True} if active_contact is not None else {}))

                def act_close(cycle):
                    return query_actor(grasp_actor, 'grasp', cycle, return_action=True)
                next_turn = None
                initial_hold = None

                def after_withdraw(poll, observation_hold):
                    nonlocal next_turn
                    from manipulation.controller.pick_and_place import screen_from_encoders
                    next_turn = None
                    trial = game.while_holding(game.following, poll)
                    if trial is None:
                        return
                    def register(candidate, folder, cancel):
                        def check_cancel():
                            if cancel.is_set():
                                raise InterruptedError('Game stopped during registration')
                        capture_registration(cameras.cameras['fixed'], [], folder, check_session=check_cancel,
                                             square=candidate['source'], wait_for_markers=True)
                        return read_json(folder / 'registration.json')['observations']

                    def screen_next(candidate):
                        directory = game.turn_dir()
                        preflight = directory / 'preflight'
                        preflight.mkdir(parents=True)
                        markers = game.while_holding(lambda cancel: register(candidate, preflight, cancel), poll)
                        screen_from_encoders(candidate, poll()[0], markers, hardware, profile, limits, preflight, poll)
                        return directory, markers

                    if choose_alternative:
                        trial, (directory, markers) = game.screen_candidates(trial, screen_next, poll)
                    else:
                        directory, markers = screen_next(trial)
                    game.verify_before_start(poll)
                    observed = game.while_holding(lambda cancel: register(trial, directory, cancel), poll)
                    shift, yaw = displacement(median_fit(markers), median_fit(observed), trial['source'])
                    if np.linalg.norm(shift) > .001 or abs(yaw) > np.deg2rad(.4):
                        raise ValueError('Board or arm base moved since the preflight. Register and check again')
                    next_turn = trial, observed, directory, observation_hold

                turn_output = game.turn_dir() if choose_alternative else args.output
                if sheet_preflight and sheet_preflight.get('screened_carry_height_mm') is not None:
                    transfer_trial = transfer_trial | {'screened_carry_height_mm': sheet_preflight['screened_carry_height_mm']}
                try:
                    while True:
                        if game is not None:
                            full_move = bool(transfer_trial.get('square_transfer'))
                        aligned = full_move if game is not None else args.aligned_d4_pickup
                        use_pickup_act = full_move if game is not None else args.d4_from_above
                        contact_options = {}
                        active_contact = None
                        if transfer_trial['piece'] in piece_policies:
                            from manipulation.controller.piece_act import SupervisedContact
                            active_contact = SupervisedContact(
                                transfer_trial, piece_policies[transfer_trial['piece']], query_actor, emit)
                            contact_options['contact'] = active_contact
                        result = run(controller, cameras, turn_output, transfer_trial, observations, hardware, profile,
                                 lambda: last_feedback['ticks'], **contact_options, align_open_jaws=args.compact_start,
                                 review_test_lift=isinstance(arm, LeRobotArm) and 'game_total' in transfer_trial,
                                 **({'aligned_pickup': True} if aligned else {}),
                                 **({'act_close': act_close} if use_pickup_act else {}),
                                 **({'after_withdraw': after_withdraw, 'initial_hold': initial_hold} if game else {}),
                                 **({'placement_restart': restart} if restart else {}),
                                 **({'withdrawal_restart': withdrawal_restart} if withdrawal_restart else {}),
                                 **({'side_camera': cameras.cameras.get('angetube')} if session_cameras else {}),
                                 **({'d4_b5_move': args.d4_b5_move, 'review_b5_wrist': args.review_b5_wrist,
                                     'release_head': release_head, 'act_place': lambda poll: query_actor(place_actor, 'place', poll)}
                                    if full_move else {}))
                        if result != 0 or next_turn is None:
                            break
                        transfer_trial, observations, turn_output, initial_hold = next_turn
                except (OSError, RuntimeError, ValueError) as exc:
                    recovery_reason = f'Automatic transfer fault: {exc}'
                    raise
                if result != JOGGER_HANDOFF:
                    if transfer_trial.get('bench_pickup_only') and result == 0:
                        recovery_reason = 'Verified pickup. Support the piece and arm for supervised shutdown and set-down.'
                        print(recovery_reason, flush=True)
                        return 0
                    recovery_reason = {0: 'Automatic transfer recording complete', 3: 'Operator stopped the transfer',
                                       4: 'Automatic transfer check failed'}[result]
                    if result != 0 and automatic_stop_reason:
                        recovery_reason = automatic_stop_reason
                    if result == 0 and 'game_total' in transfer_trial:
                        print('Move sequence completed. Follow the supported power shutdown prompt.', flush=True)
                    return result
                jogger_handoff = True
                controller.jogger_handoff = True
                if aligned:
                    transfer_trial = None  # Plain local panel for set-down, no carry phases.
            transfer_keys = SimpleQueue() if args.console_transfer and (transfer_trial or not jogger_handoff) else None
            worker = threading.Thread(target=controller.run, args=(transfer_keys,), name='single-arm-owner')
            worker.start()
            signal.signal(signal.SIGTERM, lambda *_: controller.stop('Termination — recovery'))
            try:
                panel(controller, args.record_e4_pickup, args.validation_reset, round_trip_pieces=args.record_round_trips, correction_rows=correction_rows, f4_placements=args.record_f4_placements, low_hover=args.record_f4_low_hover, board_contacts=args.board_contacts, board_23=args.board_23, board_start=board_start, repeat_60=args.repeat_60, transfer_trial=transfer_trial, transfer_keys=transfer_keys, jogger_handoff=jogger_handoff)
            finally:
                controller.stop('Panel closed — recovery')
                worker.join()  # Hardware recovery waits for the operator in this terminal.
    finally:
        if (worker is None or worker.ident is None) and arm is not None:
            if isinstance(arm, LeRobotArm):
                if arm.enabled:
                    if args.console_transfer:
                        arm.operator.recovering = True
                    recovery = arm.recover(recovery_reason)
                if arm.bus.is_connected:
                    arm.close()
            else:
                arm.close()
        try:
            if cameras is not None:
                emit('camera_recording_finished', recordings=cameras.close())
        finally:
            trace.close()
    if args.check_elbow_hold:
        recovery_drift = next((event['reason'] for event in arm.recovery.events
                               if 'moved away from latched hold' in event.get('reason', '')), None)
        recovery_hold_verified = any(event['event'] == 'feedback_received' and event['state'] == 'holding'
                                     for event in arm.recovery.events)
        hold_result['recovery'] = recovery
        hold_result['recovery_drift'] = recovery_drift
        hold_result['recovery_hold_verified'] = recovery_hold_verified
        passed = (hold_result['hold_passed'] and recovery_hold_verified
                  and recovery_drift is None and not recovery['logging_failed'])
        hold_result['passed'] = passed
        path = args.output / 'hold-check.json'
        write_json(path, hold_result)
        elbow_error = hold_result['max_deviation_ticks']['elbow_flex']
        print(f"Elbow hold check {'PASS' if passed else 'FAIL'}. Peak elbow error {elbow_error} ticks. "
              f"Report saved in {path}", flush=True)
        return 0 if passed else 4
    if square_trial and jogger_handoff:
        return JOGGER_HANDOFF
    if args.aligned_d4_pickup:
        return 0 if controller.disconnected.is_set() and not controller.fault else 4
    if args.console_transfer and not (transfer_complete and controller.disconnected.is_set() and not controller.fault):
        return 3
    if jogger_handoff:
        (args.output / 'completed-by-jogger').touch(exist_ok=False)


if __name__ == '__main__':
    raise SystemExit(main())
