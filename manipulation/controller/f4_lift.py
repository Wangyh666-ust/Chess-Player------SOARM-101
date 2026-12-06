"""Supervised knight transfers between e4 and f4."""
import argparse
import json
import math
import threading
import time

import numpy as np
from pathlib import Path

from robot_calibration.records import JOINTS
from manipulation.controller import placement_guards as guards
from robot_calibration.collection.stop_recovery import StepKeys
from robot_calibration.collection.start_registration import capture_registration, joint_offsets
from robot_calibration.collection.collect_robot_calibration import LeRobotArm, check_positions, read_limits, require_unowned_port
from manipulation.controller.pickup_trial import VideoRecorder
from manipulation.controller.powered_placement import StereoRecorder
from manipulation.controller.visual_controller import JogController, PERIOD, WristIK, confirmed_pose_ticks, panel

RUNS = Path('runs/robot-calibration')
SESSION = RUNS / 'manual-jog-20261122-093731/session-calibrated.json'
PORT = '/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B7B014135-if00'
CAMERA = '/dev/v4l/by-id/usb-CN02KX4NLG0004ABK00_USB_Camera_CN02KX4NLG0004ABK00-video-index0'
WRIST_CAMERA = '/dev/v4l/by-id/usb-HD_Camera_Manufacturer_USB_2.0_Camera-video-index0'
RELEASE = dict(zip(JOINTS, (2201, 1775, 2480, 2753, 2027, 2100)))
# Addressed goals in the centered-hover and set-down feedback of the manual run.
CLOSED = 2084


def tap_to(controller, joint, target, cycle):
    """Use ordinary single-click inputs, keeping each tap within the app range."""
    delta = target - controller.goal[joint]
    distance = abs(delta)
    direction = 1 if delta > 0 else -1
    closing = joint == 'gripper' and direction < 0
    minimum = .05
    if distance < minimum:
        return
    count = math.ceil(distance / .5)
    for _ in range(count):
        controller.press('joint', joint, direction, distance / count, calibrated_tap=True)
        controller.release(finish_tap=True)
        while controller.input is not None:
            cycle()
        if controller.close_blocked and closing:
            return
        if controller.status != 'Tap complete — holding':
            raise RuntimeError(controller.status)
        # The app processes actuator settling on feedback ticks.
        cycle()
        while controller.gripper_from is not None and not controller.close_blocked:
            cycle()
        if controller.close_blocked and closing:
            return


def close_until_repeat(controller, cycle, log, start_ticks, check_hold=None, *, close_step=None, confirmed_close_target=None):
    """Compare measured ticks after distinct close taps at the same settling time."""
    previous = None
    confirming_hold = False
    lower = controller.limits['gripper'][0]
    while controller.goal['gripper'] - lower >= .05 and not controller.close_blocked:
        step = close_step() if close_step else .2
        target = max(lower, controller.goal['gripper'] - step)
        tap_to(controller, 'gripper', target, cycle)
        if not math.isclose(controller.goal['gripper'], target, abs_tol=1e-10):
            break
        # Give each tap the same settling interval used by the jog app for the jaw.
        deadline = controller.last_send + .3
        while controller.last_feedback < deadline:
            cycle()
        measured = controller.gripper_ticks
        if measured is None:
            raise RuntimeError('Missing gripper encoder reading')
        log('close_sample', dict(goal=target, measured_ticks=measured))
        if controller.raw(controller.goal)['gripper'] <= controller.arm.recovery.bounds['gripper'][0]:
            break
        lift_target = check_hold() if check_hold else None
        if (previous == measured and measured < start_ticks
                and (not check_hold or (confirming_hold and lift_target is not None
                                        and controller.gripper_ticks == measured))):
            travel = start_ticks - measured
            log('close_result', dict(start_ticks=start_ticks, end_ticks=measured, closed_ticks=travel))
            print(f'Gripper encoder {start_ticks} to {measured}. Net closure {travel} ticks.', flush=True)
            return lift_target
        confirming_hold = check_hold is not None and lift_target is not None
        if (check_hold and controller.close_blocked and measured < start_ticks
                and controller.gripper_ticks == measured):
            goal = dict(controller.goal)
            extra_tap = confirmed_close_target is not None and lift_target is None
            if extra_tap:
                goal['gripper'] = max(lower, goal['gripper'] - min(.25, close_step()))
                check_positions(goal, controller.limits)
                if controller.raw(goal)['gripper'] < controller.arm.recovery.bounds['gripper'][0]:
                    raise RuntimeError('Confirmation close exceeds calibrated jaw travel')
            # Send at most one deeper goal. If it produces travel, confirm the
            # new reading by repeating that same goal at the same settling time.
            for attempt in range(2 if extra_tap else 1):
                if extra_tap:
                    controller.gripper_from = measured
                controller.arm.send(dict(goal))
                controller.goal = dict(goal)
                controller.last_send = controller.clock()
                log('command', dict(command=dict(goal), phase='confirm_loaded_close'))
                while controller.last_feedback < controller.last_send + .3:
                    cycle()
                confirmed = controller.gripper_ticks
                log('close_confirmation', dict(before_ticks=measured, after_ticks=confirmed,
                                                goal_ticks=controller.raw(goal)['gripper']))
                if confirmed == measured:
                    lift_target = check_hold()
                    confirmation = 'repeated_loaded_close'
                    if lift_target is None and confirmed_close_target is not None:
                        lift_target = confirmed_close_target()
                        confirmation = 'accepted_act_confirmation_close'
                    if lift_target is None:
                        raise RuntimeError(f'Loaded close confirmation repeated {confirmed} ticks; ACT still requested close')
                    if controller.gripper_ticks == confirmed:
                        log('close_result', dict(start_ticks=start_ticks, end_ticks=confirmed,
                                                 closed_ticks=start_ticks-confirmed, confirmation=confirmation))
                        return lift_target
                    break
                if confirmed is None or confirmed > measured:
                    break
                measured = confirmed
            raise RuntimeError('Loaded close confirmation did not reproduce the encoder reading')
        previous = measured
    if previous is not None and previous >= start_ticks:
        raise RuntimeError(f'Jaw did not close from starting reading {start_ticks}; pickup cancelled')
    raise RuntimeError('Close sequence ended without two matching post-close readings')


# Raw goal registers from the manual transfer. Each destination has a
# hover shoulder, pan, wrist flex, wrist roll, supported shoulder and open jaw.
PLACEMENT = {
    'e4': (1765, 2095, 2771, 2024, 1771, 2171),
    # Coarse approach goal; finish at the measured pan target after wrist positioning.
    'f4': (1769, 2197, 2751, 2024, 1774, 2104),
}


# e4: 2094 measured was 1.5 mm toward a. Local e4 model gives about
# 0.25 mm per pan tick; +6 toward h is a provisional correction.
CENTER_TICKS = {'e4': 2100, 'f4': 2199}
# The e4 encoder settled two ticks past its target at the visually centered hover.
HOVER_INSPECTION_TICKS = 2


def hover_target(destination, recenter_e4):
    # Same-square pickup: trial 1795321285716310432 was 0.75 mm toward h at 2100.
    return 2097 if recenter_e4 else CENTER_TICKS[destination]


def carry_and_place(move, confirm, source, center_pan, recenter_e4=False, elbow_target=None):
    destination = 'e4' if recenter_e4 or source == 'f4' else 'f4'
    hover, pan, wrist, roll, supported, opened = PLACEMENT[destination]
    confirm(f'{source}_clear', f'Knight lifted clear at {source} and path to {destination} clear? Enter to carry.')
    if source == 'f4':
        move('shoulder_lift', hover)
    if not recenter_e4:
        move('shoulder_pan', pan)
    if elbow_target is not None:
        move('elbow_flex', elbow_target)
    move('wrist_flex', wrist)
    move('wrist_roll', roll)
    if source == 'e4' and not recenter_e4:
        # Keep the higher e4 lift through the lateral travel.
        move('shoulder_lift', hover)
    center_pan(hover_target(destination, recenter_e4))
    choice = confirm(f'{destination}_centered', f'At {destination}: Enter if centered and clear to lower; '
                     'F if already flat, centered and supported; S if off-center.')
    if choice != 'already_flat':
        move('shoulder_lift', supported)
    confirm(f'{destination}_supported', f'Knight flat and supported on {destination}? Enter to open. S to stop.')
    move('gripper', opened)


def pan_by_feedback(controller, move, cycle, log, target=2200, inspection_window=0):
    cycle()
    start = controller.pan_ticks
    direction = 1 if start < target else -1
    goal = controller.raw(controller.goal)['shoulder_pan']
    log('pan_correction_start', dict(start_ticks=start, target_measured_ticks=target))
    while direction * (target - controller.pan_ticks) > 0:
        next_goal = goal + direction
        # Single taps use the controller's eight-tick tracking window.
        # At its edge, poll for movement without advancing the goal.
        if abs(controller.pan_ticks - next_goal) > 8:
            for _ in range(10):
                cycle()
                if abs(controller.pan_ticks - next_goal) <= 8:
                    break
            else:
                raise RuntimeError(f'Pan did not reach {target} measured ticks; last reading {controller.pan_ticks}')
            continue
        move('shoulder_pan', next_goal)
        goal = next_goal
        for _ in range(3):
            cycle()
        log('pan_correction_sample', dict(goal_ticks=goal, measured_ticks=controller.pan_ticks))
    if abs(controller.pan_ticks - target) > inspection_window:
        raise RuntimeError(f'Pan passed {target} measured ticks; last reading {controller.pan_ticks}')
    event = 'pan_correction_reached' if controller.pan_ticks == target else 'pan_passed_target_for_inspection'
    log(event, dict(start_ticks=start, target_ticks=target, measured_ticks=controller.pan_ticks))
    print(f'Pan encoder moved from {start} to {controller.pan_ticks} ticks.', flush=True)


def lift_by_feedback(move, cycle, readings, target, limit, log, *, goal_limit=None):
    """Step the shoulder goal upward until measured travel reaches the ACT target."""
    joint = 'shoulder_lift'
    start, goal = readings()
    goal_limit = limit if goal_limit is None else goal_limit
    if not goal_limit <= limit <= target < start:
        raise RuntimeError(f'Invalid measured lift target {target} from {start}, limit {limit}')
    log('act_encoder_lift_start', dict(start_ticks=start, target_ticks=target, limit_ticks=limit, goal_limit_ticks=goal_limit))
    while True:
        measured, goal = readings()
        if measured <= target:
            if measured < limit:
                raise RuntimeError(f'Shoulder encoder passed the taught lift limit: {measured} < {limit}')
            log('act_encoder_lift_reached', dict(start_ticks=start, target_ticks=target,
                                                 measured_ticks=measured, travel_ticks=start-measured))
            print(f'Shoulder encoder {start} to {measured} ticks (target {target}).', flush=True)
            return
        if goal <= goal_limit or measured - (goal - 1) > 8:
            # At the taught stroke or tracking boundary, allow delayed feedback.
            for _ in range(10):
                cycle()
                measured, goal = readings()
                if measured <= target or (goal > goal_limit and measured - (goal - 1) <= 8):
                    break
            else:
                raise RuntimeError(f'Shoulder lift stalled: target {target}, measured {measured}, goal {goal}')
            continue
        move(joint, goal - 1)
        for _ in range(3):
            cycle()
        measured, confirmed_goal = readings()
        log('act_encoder_lift_sample', dict(goal_ticks=confirmed_goal, measured_ticks=measured))
        if confirmed_goal != goal - 1:
            raise RuntimeError(f'Shoulder goal read back as {confirmed_goal}, expected {goal - 1}')


def correct_hover(square, target, move, confirm, pan):
    confirm(f'{square}_hover_verified',
            f'Knight held clear at {square}, path clear? Enter to step toward the a-file to {target} measured pan ticks. S cancels.')
    pan()
    place_from_hover(square, move, confirm)


def level_return_hover(controller, confirm, cycle, move, log):
    confirm('e4_wrist_ready', 'Knight held clear over e4? Enter for one wrist-flex tap of -0.5 degrees. S stops.')
    cycle()
    before = controller.measured['wrist_flex']
    tap_to(controller, 'wrist_flex', controller.goal['wrist_flex'] - .5, cycle)
    for _ in range(3):
        cycle()
    log('wrist_flex_trial', dict(measured_before_deg=before, measured_after_deg=controller.measured['wrist_flex'],
                                 goal_deg=controller.goal['wrist_flex']))
    # About 1.3 mm locally, based on 0.25 mm per tick at e4.
    confirm('e4_wrist_inspection', 'Inspect the tilt. Enter ONLY if flat and ready for a five-tick pan toward a. S stops.')
    cycle()
    pan_by_feedback(controller, move, cycle, log, controller.pan_ticks - 5, HOVER_INSPECTION_TICKS)
    confirm('e4_pan_inspection', 'Inspect the hover. Enter to end in supervised recovery. S stops.')


def place_from_hover(square, move, confirm):
    confirm(f'{square}_corrected', f'Inspect the {square} hover. Enter ONLY when centered and ready to lower. S stops.')
    move('shoulder_lift', PLACEMENT[square][4])
    confirm(f'{square}_supported', f'Knight flat and supported on {square}? Enter to open. S stops.')
    move('gripper', PLACEMENT[square][5])


def run(output, source='f4', center_f4=False, place_only=False, round_trip=False, recenter_e4=False, center_e4=False, level_e4=False, level_from_board=False, pickup_e4=False, act_e4=False, act_return=False, checked_transfer=False, open_f4_only=False, d4_hover=False, raise_only=False, staged=False, validation=None, transfer=None, empty_carry=None, record_handoff=False):
    if record_handoff:
        transfer = ("e4", "f4")
    if empty_carry is not None:
        transfer = ("e4", "f4")
    staged = staged or (transfer is not None and empty_carry is None)
    planned_motion = d4_hover or raise_only or validation is not None
    if checked_transfer:
        from robot_calibration.analysis.knight_pickup_check import check as check_knight
        source = 'e4'
    act_return = act_return or staged
    act_e4 = act_e4 or act_return
    pickup_e4 = pickup_e4 or act_e4
    recenter_e4 = recenter_e4 or level_from_board or pickup_e4
    if recenter_e4:
        source = 'e4'
    hover_square = 'e4' if center_e4 or level_e4 else 'f4'
    hover_restart = center_f4 or place_only or center_e4 or level_e4
    destination = 'e4' if recenter_e4 or source == 'f4' else 'f4'
    session = json.loads(SESSION.read_text())
    actor = None
    if act_e4 and not staged:
        from manipulation.controller.e4_act import GraspACT
        actor = GraspACT(json.loads(Path(session['profile']).read_text()))
    limits = read_limits(Path(session['limits']))
    require_unowned_port(PORT)
    output.mkdir(parents=True, exist_ok=False)
    arm = LeRobotArm(PORT, 'yhwang_follower_arm')
    dual_camera = pickup_e4 or round_trip or checked_transfer or open_f4_only or planned_motion or empty_carry is not None
    video = (StereoRecorder(CAMERA, WRIST_CAMERA, side_name='wrist', side_resolution=(1280, 720))
             if dual_camera else VideoRecorder(CAMERA, 15, (1920, 1080)))
    stages = None
    if staged:
        from manipulation.controller.staged_knight import Stages
        stages = Stages(json.loads(Path(session['profile']).read_text()), video.cameras['wrist'], temporal_place=bool(transfer))
    registration_camera = video.cameras['fixed'] if dual_camera else video
    origin = time.monotonic()
    with (output / 'samples.jsonl').open('x', buffering=1) as trace:
        feedback_sample = None
        shoulder_registers = None

        measured_ticks = None
        setup_phase = False
        setup_worker = None
        setup_done = threading.Event()

        def log(event, values):
            nonlocal feedback_sample, shoulder_registers, measured_ticks
            if stages is not None and not setup_phase and event == 'command':
                stages.command(values['command'], time.monotonic()-origin,
                               repeated_close=values.get('phase') == 'confirm_loaded_close')
            if planned_motion and event == 'feedback':
                measured_ticks = values['registers']['Present_Position']
                if raise_only:
                    values['elbow_measured_ticks'] = measured_ticks['elbow_flex']
                    values['elbow_goal_ticks'] = values['registers']['Goal_Position']['elbow_flex']
            if (act_e4 or checked_transfer or empty_carry is not None) and event == 'feedback':
                regs = values['registers']
                shoulder_registers = (regs['Present_Position']['shoulder_lift'],
                                      regs['Goal_Position']['shoulder_lift'])
                when = time.monotonic()
                pair = [video.cameras[v].latest_sample for v in ('fixed', 'wrist')]
                feedback_sample = when, values['registers']['Present_Position'], pair
            if record_handoff and event in ('planner_handoff_ready', 'manual_f4_low_hover') and feedback_sample:
                when, ticks, pair = feedback_sample
                values = dict(values, ticks=dict(ticks), feedback_monotonic=when,
                              frames={v: f[0] if f is not None else None for v,f in zip(('fixed','wrist'),pair)})
            trace.write(json.dumps(dict(event=event, time_monotonic=time.monotonic(), values=values,
                                        **({'phase': 'setup_jog'} if setup_phase else {}))) + '\n')

        reason = 'Operator ended the session'
        try:
            hardware = arm.connect()
            log('preflight', hardware)
            if empty_carry is not None:
                log('empty_carry_comparison', dict(suppression=empty_carry))
            elif staged:
                log('operation', 'planner_handoff_placement_demo' if record_handoff else 'act_planned_round_trip' if transfer else 'act_e4_manual_carry_f4')
                log('models', stages.digests)
            elif raise_only:
                log('operation', 'raise_only_3mm')
            elif validation is not None:
                log('operation', f'fixed_tip_validation_{validation}')
            elif d4_hover:
                log('operation', 'd4_planned_hover')
            elif open_f4_only:
                log('operation', 'f4_open_only')
            elif hover_restart:
                operation = 'f4_place_only' if place_only else f'{hover_square}_hover_correction'
                log('operation', 'e4_return_wrist_trial' if level_e4 else operation)
            elif pickup_e4:
                log('operation', 'e4_act_pickup' if act_e4 else 'e4_pickup_only')
            else:
                log('transfer', dict(source=source, destination=destination))
            if hardware != session['hardware']:
                expected = session['hardware']
                differences = [key for key in hardware.keys() | expected.keys()
                               if key != 'registers' and hardware.get(key) != expected.get(key)]
                observed = hardware.get('registers', {})
                saved = expected.get('registers', {})
                differences.extend(f'{key}: expected {saved.get(key)}, read {observed.get(key)}'
                                   for key in sorted(observed.keys() | saved.keys())
                                   if observed.get(key) != saved.get(key))
                raise RuntimeError('Startup preflight mismatch: ' + '; '.join(differences))
            arm.prepare_recovery(Path(session['recovery']), limits, output)
            if dual_camera:
                log('camera_setup', dict(origin_monotonic=origin, fixed=CAMERA, wrist=WRIST_CAMERA))
            video.start(output, origin)
            video.check()
            arm.operator = StepKeys(arm.operator)
            arm.operator.terminal.discard_pending()
            if empty_carry is not None:
                print('Empty gripper hovering over e4, jaws clear of the board, clear path to f4, arm supported, switch in reach. J to jog, Enter to start, S stops.', flush=True)
            elif record_handoff:
                print('White knight flat on e4, pads aligned, f4 and carry path clear. Support arm, switch in reach. J for jogger, Enter for ACT pickup and planned carry to manual placement, S stops.', flush=True)
            elif transfer:
                print(f'White knight flat on {transfer[0]}, open pads aligned. Clear the adjacent square and carry path. '
                      'Support arm, switch in reach. J to jog setup; Enter to begin supervised round trip. S stops.', flush=True)
            elif staged:
                print('White knight flat on e4 with pads aligned, supported arm, clear e4-to-f4 path, switch accessible. '
                      'Enter to start ACT pickup. You jog the carry to f4; Enter there starts ACT placement. S stops.', flush=True)
            elif raise_only:
                print('Empty gripper, vertical path clear, arm supported, switch in reach. '
                      'Enter to read the joints and plan a 3 mm rise from this pose. S stops.', flush=True)
            elif validation is not None:
                from manipulation.controller.d4_hover import VALIDATION_HOVERS
                target_name, _, _, height = VALIDATION_HOVERS[validation]
                print(f'Trial {validation}: fixed fingertip over {target_name}, {height} mm above the board. '
                      'Empty gripper, clear board and path, supported arm, switch in reach. '
                      'Enter to register and plan. S stops.', flush=True)
            elif d4_hover:
                print('Empty gripper at the current pose. Clear knight and other obstacles from the path. '
                      'Arm supported, switch in reach. Enter to register and plan the d4 high hover. S cancels.', flush=True)
            elif open_f4_only:
                print('Knight flat and supported on f4, arm supported, jaw opening path clear, switch in reach. '
                      'Enter to hold the current pose and open the gripper only. S cancels.', flush=True)
            elif hover_restart:
                print(f'{hover_square} hover restart. Support the arm and held knight, keep power-off accessible. '
                      'Enter to verify and hold the existing pose. S cancels.', flush=True)
            elif checked_transfer:
                print('One-way taught e4 to f4 transfer with live wrist check. Knight flat on e4, pads aligned, arm supported, path clear, switch in reach. Enter to open, close and lift. S stops.', flush=True)
            elif pickup_e4:
                print('Knight flat on e4, pads aligned around it, arm supported, lift path clear, '
                      'power switch in reach. Enter to open, close and lift. S cancels.', flush=True)
            else:
                sequence = 'open, close and lift' if round_trip and source == 'e4' else 'close and lift'
                print(f'Knight resting on {source}, arm supported, path clear, power switch in reach. '
                      'If the pads already grip the knight, press G to lift at this opening. '
                      f'Enter to {sequence}. S stops at any stage.', flush=True)
            print('Press J to position the arm with the visual jogger first. '
                  'Support the arm, clear the jog path and keep the power switch in reach.', flush=True)
            ik = WristIK(json.loads(Path(session['profile']).read_text()))
            controller = None
            allow_gripped = not (hover_restart or pickup_e4 or checked_transfer or open_f4_only or planned_motion or empty_carry is not None)
            def make_controller():
                return JogController(arm, limits, ik, lambda event, **data: log(event, data),
                                     elbow_tracking_ticks=guards.TRACKING_TICKS if planned_motion else 8)

            def monitor_setup(done=setup_done):
                deadline = time.monotonic()
                try:
                    while not done.wait(max(0, deadline - time.monotonic())):
                        now = time.monotonic()
                        if now - deadline > .2:
                            raise RuntimeError('Setup feedback schedule deadline exceeded')
                        deadline = now + PERIOD
                        video.check()
                        if arm.operator.event(0) in ('stop', 'input-closed'):
                            controller.stop('Stopped from the operator terminal')
                        if controller.exit:
                            break
                        controller.tick()
                except BaseException as exc:
                    controller.stop(f'Setup jog stopped: {exc}')

            def check_setup():
                if controller is not None and controller.exit:
                    raise RuntimeError(controller.status)

            while True:
                key = arm.operator.event(.1)
                video.check()
                if key == 'setup_jog':
                    setup_phase = True
                    log('setup_jog_started', {})
                    controller = make_controller()
                    guards.seed_and_verify(arm, controller.goal, JOINTS, log)
                    setup_worker = threading.Thread(target=monitor_setup)
                    setup_worker.start()
                    key = panel(controller, setup=True, allow_gripped=allow_gripped)
                    check_setup()
                    if key is None:
                        return
                    log('setup_jog_finished', controller.snapshot()['measured'])
                if key == 'next' or (allow_gripped and key == 'already_gripped'):
                    start_mode = key
                    log('operator_start', start_mode)
                    break
                if key in ('stop', 'input-closed'):
                    return
            local_e4 = recenter_e4 or center_e4
            squares = (hover_square,) if hover_restart or open_f4_only or planned_motion else tuple(dict.fromkeys((source, destination)))
            keys = {sq: ('e4_local' if sq == 'e4' and local_e4 else sq) for sq in squares}
            if planned_motion or pickup_e4 or open_f4_only or empty_carry is not None:
                keys = {}  # These modes use current encoders and never apply taught arm targets.
            elif checked_transfer:
                keys = {'f4': 'f4'}  # Only the destination uses a taught board-relative pose.
            print('Registering the board and base markers 20 and 22. Keep the setup stationary.', flush=True)
            references = list(keys.values())
            changes = capture_registration(registration_camera, references, output, check_setup)
            offsets = {sq: joint_offsets(ik, hardware, sq, hover_target(sq, local_e4), changes[key])
                       for sq, key in keys.items()}
            log('registration_offsets_ticks', offsets)
            for sq, key in keys.items():
                dx, dy, _ = changes[key]['shift_m']
                print(f'{sq} board change in base coordinates: X {dx*1000:+.2f}, Y {dy*1000:+.2f} mm. '
                      f'Joint corrections (ticks): {offsets[sq]}', flush=True)
            def finish_setup_monitor():
                nonlocal setup_phase
                if setup_worker is not None:
                    setup_done.set()
                    setup_worker.join()
                    check_setup()
                    setup_phase = False

            video.check()
            if not planned_motion:
                finish_setup_monitor()
            if setup_done.is_set() or setup_worker is None:
                if arm.operator.event(0) in ('stop', 'input-closed'):
                    return
            if planned_motion:
                start_ticks = (dict(measured_ticks) if setup_worker is not None else
                               arm.bus.sync_read('Present_Position', normalize=False, num_retry=0))
                if set(start_ticks) != set(JOINTS) or any(type(v) is not int for v in start_ticks.values()):
                    raise RuntimeError('Incomplete measured start for planned motion')
                initial = {}
                for joint, ticks in start_ticks.items():
                    initial[joint] = arm.normalized_positions({joint: ticks})[joint]
                log('raise_only_start_ticks' if raise_only else 'd4_hover_start_ticks', start_ticks)
                print(f'Measured start (ticks): {start_ticks}', flush=True)
            else:
                initial = arm.read()
            check_positions(initial, limits)
            bus = arm.bus
            if controller is None:
                controller = make_controller()
                controller.goal = dict(initial)
            if not planned_motion:
                actual = confirmed_pose_ticks(bus)
                log('operator_confirmed_start_ticks', actual)
                if hover_restart:
                    log(f'{hover_square}_hover_start', actual)
                if recenter_e4 or checked_transfer:
                    log('e4_passive_start', actual)
                if act_return:
                    log('act_return_origin', actual)
            if planned_motion:
                from manipulation.controller.d4_hover import plan
                observations = json.loads((output/'registration.json').read_text())['observations']
                hover_plan = plan(ik, initial, observations, limits, raise_only=raise_only, validation=validation)
                (output/'hover-plan.json').write_text(json.dumps(hover_plan, indent=2))
                finish_setup_monitor()
            if setup_worker is None:
                guards.seed_and_verify(arm, initial, JOINTS, log)
            deadline = time.monotonic()

            def cycle(holding=False):
                nonlocal deadline
                time.sleep(max(0, deadline - time.monotonic()))
                begun = time.monotonic()
                if begun - deadline > .2:
                    raise RuntimeError('Feedback schedule deadline exceeded')
                deadline = begun + PERIOD
                video.check()
                key = arm.operator.event(0)
                if key in ('stop', 'input-closed'):
                    raise RuntimeError('Stopped from the operator terminal')
                controller.pulse()
                controller.tick()
                if staged and holding and arm.operator.manual_carry:
                    return key
                return key if holding and key in ('next', 'already_flat') else None

            def move(joint, ticks):
                target = arm.normalized_positions({joint: ticks})[joint]
                if staged and controller.raw(dict(controller.goal, **{joint: target}))[joint] != ticks:
                    # The pinned adapter truncates fractional ticks during writes.
                    scale = (100 / (bus.calibration[joint].range_max-bus.calibration[joint].range_min)
                             if joint == 'gripper' else 360/4095)
                    target += .25*scale
                    if controller.raw(dict(controller.goal, **{joint: target}))[joint] != ticks:
                        raise RuntimeError(f'Cannot encode {joint} target {ticks}')
                tap_to(controller, joint, target, cycle)
                if (center_f4 or center_e4 or level_e4) and joint == 'shoulder_pan':
                    cycle()
                    actual = bus.sync_read('Present_Position', normalize=False, num_retry=0)
                    goal = bus.read('Goal_Position', joint, normalize=False, num_retry=0)
                    log('correction_readback', dict(goal_ticks=goal, measured_ticks=actual[joint]))
                    if goal != ticks:
                        raise RuntimeError(f'Pan goal read back as {goal}, expected {ticks}')
                log('placement_target', dict(joint=joint, target_ticks=ticks,
                                             measured=controller.measured[joint]))

            def settle_pose(target, actual):
                from manipulation.controller.d4_hover import corrected_tick
                written = controller.raw(controller.goal)
                errors = {j: target[j]-actual[j] for j in target}
                requested = dict(written)
                for j,error in errors.items():
                    if abs(error)>1:
                        requested[j] = corrected_tick(target[j], actual[j], written[j])
                goal = controller.apply_raw_arm_goal(requested, written)
                if goal is not None:
                    log('command', dict(command=goal, stage='encoder_correction',
                                        planned=target, measured=actual))
                return max(map(abs, errors.values()))

            def measured_move(joint, target):
                cycle()
                actual = feedback_sample[1]
                if joint == 'gripper':
                    # Opening takes up backlash; close/contact uses close_until_repeat.
                    move(joint,target)
                    cycle()
                    until=time.monotonic()+3
                    best=float('inf')
                    while abs(controller.gripper_ticks-target)>1:
                        error=abs(controller.gripper_ticks-target)
                        if error<best:
                            best=error
                            until=time.monotonic()+3
                        if time.monotonic()>until:
                            raise RuntimeError(f'Jaw opening stalled at {controller.gripper_ticks}, target {target}')
                        from manipulation.controller.d4_hover import corrected_tick
                        written=controller.raw(controller.goal)[joint]
                        candidate=corrected_tick(target,controller.gripper_ticks,written)
                        if candidate!=written:
                            move(joint,candidate)
                        cycle()
                    return
                desired={j:v for j,v in actual.items() if j!='gripper'}
                desired[joint]=target
                best=float('inf')
                until=time.monotonic()+3
                while True:
                    error=settle_pose(desired,feedback_sample[1])
                    if error<=1:break
                    if error<best:
                        best=error
                        until=time.monotonic()+3
                    if time.monotonic()>until:
                        raise RuntimeError(f'Encoder move stalled: planned {desired}, measured {feedback_sample[1]}')
                    cycle()

            def registered_move(joint, nominal_ticks):
                square = hover_square if hover_restart else destination
                move(joint, nominal_ticks + offsets[square].get(joint, 0))

            def confirm(stage, prompt, maintain=None):
                centered = stage == f'{destination}_centered'
                if centered:
                    target = hover_target(destination, recenter_e4) + offsets[destination]['shoulder_pan']
                    prompt = f'Pan target {target}, measured {controller.pan_ticks}. ' + prompt
                arm.operator.terminal.discard_pending()
                print(prompt, flush=True)
                log('awaiting_operator', stage)
                hold_pose = ({j:v for j,v in feedback_sample[1].items() if j!='gripper'}
                             if transfer and feedback_sample else None)
                hold_until = time.monotonic() + 180
                while time.monotonic() < hold_until:
                    choice = cycle(holding=True)
                    if maintain is not None:
                        maintain()
                    if hold_pose and settle_pose(hold_pose, feedback_sample[1])>1:
                        continue
                    if choice == 'next' or (choice == 'already_flat' and centered and 'F if already flat' in prompt):
                        if centered and abs(controller.pan_ticks - target) > HOVER_INSPECTION_TICKS:
                            raise RuntimeError(f'{destination} pan drifted during inspection: {controller.pan_ticks} measured ticks')
                        if choice == 'already_flat':
                            log('lower_skipped_already_supported', destination)
                        log('operator_confirmed', stage)
                        return choice
                raise RuntimeError(f'Operator hold expired at {stage}')

            if planned_motion:
                from manipulation.controller.d4_hover import run_hover
                return run_hover(hover_plan, controller, ik, cycle, confirm, log,
                                 lambda: measured_ticks, validation=validation, raise_only=raise_only)
            if open_f4_only:
                jaw = 'gripper'
                start = controller.raw(controller.goal)[jaw]
                opened = PLACEMENT['f4'][5]
                if start < opened:
                    move(jaw, opened)
                cycle()
                log('f4_open_only_result', dict(start_ticks=start, goal_ticks=max(start, opened),
                                                measured_ticks=controller.gripper_ticks))
                confirm('f4_release_observed', 'Check the fingers released the knight and it stayed flat on f4. '
                        'Enter to confirm and finish. S otherwise.')
                return
            if hover_restart:
                if level_e4:
                    level_return_hover(controller, confirm, cycle, move, log)
                    return
                if place_only:
                    place_from_hover('f4', registered_move, confirm)
                else:
                    target = (hover_target('e4', True) if center_e4 else 2200) + offsets[hover_square]['shoulder_pan']
                    correct_hover(hover_square, target, registered_move, confirm,
                                  lambda: pan_by_feedback(controller, move, cycle, log, target))
                confirm(f'{hover_square}_release_observed', f'Fingers opened. Check the knight stayed flat on {hover_square}. Enter to finish.')
                return

            if stages is not None or empty_carry is not None:
                if transfer:
                    from concurrent.futures import ThreadPoolExecutor
                    from manipulation.controller.d4_hover import plan, TRACKED, feedback_goal, carry_height_goal, suppress_closing_corrections
                    observations = json.loads((output/'registration.json').read_text())['observations']
                    def carry(src, dst, verdict):
                        uncertain = verdict['decision'] == 'uncertain'
                        if uncertain:
                            print('Wrist checker could not verify pickup:', verdict.get('reason'), flush=True)
                        if empty_carry is not None:
                            confirm('empty_clearance', 'Empty jaws over e4 and path to f4 clear? Enter to carry. S stops.')
                        else:
                            confirm('operator_verified_pickup_and_clearance' if uncertain else 'carry_clear',
                                f'Enter only if you see the knight held clear and the 3 mm rise and path to {dst} are free. S stops.')

                        cycle()
                        with ThreadPoolExecutor(max_workers=1) as pool:
                            task = pool.submit(plan, ik, dict(controller.measured), observations, limits, transfer=(src,dst))
                            while not task.done():
                                cycle()
                            path = task.result()
                        (output/f'{src}-{dst}-plan.json').write_text(json.dumps(path,indent=2))
                        tip = np.r_[np.array(path['point_gripper_link_mm']) / 1000, 1.]
                        for phase, commands in path['phases'].items():
                            if phase == 'lower_to_hover':
                                confirm('carry_high_hover', f'Inspect the knight over {dst}. Enter to lower 3 mm to the placement hover.')
                            previous_ticks = None
                            for i, cmd in enumerate(commands):
                                target = controller.raw(cmd)
                                correcting_height = False
                                planned_xyz = (ik.pose(cmd) @ tip)[:3]
                                best = float('inf')
                                until = time.monotonic()+3
                                while True:
                                    cycle()
                                    actual = feedback_sample[1]
                                    prior, previous_ticks = previous_ticks, actual
                                    written = controller.raw(controller.goal)
                                    error_xyz = planned_xyz - (ik.pose(controller.measured) @ tip)[:3]
                                    distance = float(np.linalg.norm(error_xyz))
                                    endpoint = i == len(commands)-1
                                    joint_error = max(abs(target[j]-actual[j]) for j in TRACKED)
                                    # Intermediate samples guide a continuous path; the final
                                    # pose still has to settle within one measured tick.
                                    tick_band = 1 if endpoint else 2
                                    if joint_error <= tick_band and distance <= .001 and abs(error_xyz[2]) <= .0005:
                                        if endpoint: log('carry_phase_reached',dict(phase=phase,measured=actual,error_mm=(1000*error_xyz).tolist()))
                                        break
                                    lifting = phase == 'carry' and bool(error_xyz[2] > .0005)
                                    if lifting != correcting_height:
                                        best = float('inf')
                                        correcting_height = lifting
                                        log('carry_height_correction',dict(active=lifting, waypoint=i+1,
                                            error_z_mm=float(error_xyz[2]*1000), measured_ticks=actual))
                                    progress_error = error_xyz[2] if lifting else distance
                                    if progress_error < best - .00005:
                                        best = progress_error
                                        until = time.monotonic()+3
                                    if lifting:
                                        next_goal = carry_height_goal(ik, controller.measured, tip, actual, written)
                                    else:
                                        next_goal = feedback_goal(target, actual, written)
                                    if empty_carry is not None:
                                        skipped = []
                                        if empty_carry == 'on' and phase == 'carry' and not lifting and prior:
                                            skipped = suppress_closing_corrections(target, prior, actual, written, next_goal)
                                        log('empty_carry_sample', dict(phase=phase, waypoint=i, planned=target,
                                            measured=actual, requested=next_goal, skipped=skipped, height_error_mm=1000*error_xyz[2]))
                                    goal = controller.apply_raw_arm_goal(next_goal, written)
                                    if goal is not None:
                                        log('command', dict(command=goal, stage='carry'))
                                    if time.monotonic()>until: raise RuntimeError(f'{phase} waypoint {i+1}: measured tip error {1000*error_xyz} mm, target {target}, actual {actual}')
                        if empty_carry is not None:
                            confirm('empty_carry_finished', 'Inspect the empty hover over f4. Support arm for recovery. Enter to finish.')
                            return
                        if record_handoff:
                            log('planner_handoff_ready', dict(square=dst))
                            return
                        confirm('placement_hover', f'Check knight is centered over {dst}. Enter for ACT placement.')
                    if empty_carry is not None:
                        carry(*transfer, dict(decision='empty_test'))
                        return
                    def manual_place():
                        done = threading.Event()
                        worker = threading.Thread(target=monitor_setup, args=(done,))
                        worker.start()
                        try:
                            outcome = panel(controller, low_hover=True, finish_on_landing=True)
                        finally:
                            done.set()
                            worker.join()
                        check_setup()
                        if outcome not in ('upright_on_f4', 'tipped_or_off_f4'):
                            raise RuntimeError('Manual placement ended without a landing observation')
                    legs = [tuple(transfer)] if record_handoff else (tuple(transfer), tuple(reversed(transfer)))
                    for src,dst in legs:
                        log('transfer_leg',dict(source=src,destination=dst))
                        stages.execute(controller,cycle,measured_move,lambda:feedback_sample,lambda:shoulder_registers,
                                       hardware['calibration'],origin,log,source=src,destination=dst,carry=carry,lift_write=move,
                                       manual_place=manual_place if record_handoff else None,
                                       inspect_open=lambda:confirm('release_height',f'ACT requests open. Enter if release height over {dst} is acceptable.'))
                        if record_handoff:
                            return
                        confirm('landing',f'Confirm upright and centered on {dst}, pads clear and aligned. Enter to continue.')
                    return
                stages.execute(controller, cycle, move, lambda: feedback_sample, lambda: shoulder_registers,
                               hardware['calibration'], origin, log)
                return

            def wrist_observation():
                # Discard any exposure already in flight and use a new feedback pair.
                start = time.monotonic()
                while time.monotonic() - start < 3:
                    cycle()
                    if feedback_sample is None:
                        continue
                    when, ticks, pair = feedback_sample
                    sample = pair[1]
                    if sample is not None and start + .3 <= origin + sample[1] <= when and when - origin - sample[1] <= .15:
                        return sample, dict(ticks)
                raise RuntimeError('No settled wrist frame paired with encoder feedback')

            for leg_index, leg_source in enumerate((source, destination) if round_trip else (source,)):
                source = leg_source
                destination = 'e4' if recenter_e4 or source == 'f4' else 'f4'
                log('leg_start', dict(source=source, destination=destination))
                if leg_index or start_mode != 'already_gripped':
                    # Start from the demonstrated close goal, then probe beyond it.
                    cycle()
                    if pickup_e4 or checked_transfer or (round_trip and source == 'e4'):
                        before = controller.gripper_ticks
                        open_target = PLACEMENT['e4'][5]
                        if not act_return or before < open_target:
                            move('gripper', open_target)
                        while controller.last_feedback < controller.last_send + .3:
                            cycle()
                        opened = controller.gripper_ticks
                        log('open_result', dict(start_ticks=before, target_ticks=open_target,
                                                end_ticks=opened, opened_ticks=opened - before))
                        print(f'Gripper open: {before} to {opened} measured ticks.', flush=True)
                    if act_e4:
                        actor.query('grasp', video.cameras, cycle, lambda: feedback_sample,
                                    hardware['calibration'], origin, log)
                    start_ticks = controller.gripper_ticks
                    log('close_start', dict(measured_ticks=start_ticks))
                    if not act_e4:
                        taught_close = arm.normalized_positions({'gripper': CLOSED})['gripper']
                        tap_to(controller, 'gripper', min(controller.goal['gripper'], taught_close), cycle)
                    # ACT can start from an operator-aligned pose. Compare measured
                    # travel from the first close tap, including early contact.
                    def check_hold():
                        return actor.query('close_check', video.cameras, cycle, lambda: feedback_sample,
                                           hardware['calibration'], origin, log)
                    requested = close_until_repeat(controller, cycle, log, start_ticks,
                                                   check_hold if act_e4 else None,
                                                   close_step=(lambda: actor.close_step) if act_e4 else None)
                if checked_transfer:
                    before, before_ticks = wrist_observation()
                joint = 'shoulder_lift'
                def normalized(ticks):
                    return arm.normalized_positions({joint: ticks})[joint]
                lift_start = controller.goal[joint]
                stroke = (RELEASE[joint] - PLACEMENT[source][0] if source == 'f4'
                          else PLACEMENT[source][4] - PLACEMENT[source][0])
                measured = normalized(confirmed_pose_ticks(bus)[joint])
                target = measured - stroke * 360 / 4095
                if act_e4:
                    measured = normalized(shoulder_registers[0])
                    end = measured - (10 if act_return else stroke) * 360 / 4095
                    log('act_relative_lift', dict(start_ticks=shoulder_registers[0],
                                                  requested_delta_deg=requested - measured))
                    target = max(end, requested)
                    if min(lift_start, controller.measured[joint]) - target < .05:
                        raise RuntimeError('ACT did not request an upward shoulder tap')
                    log('act_lift_target', dict(requested_deg=requested, applied_deg=target,
                                                taught_limit_deg=end))
                    start = shoulder_registers[0]
                    tick_deg = 360 / 4095
                    measured = normalized(start)
                    target_ticks = start - round((measured - target) / tick_deg)
                    limit_ticks = start - round((measured - end) / tick_deg)
                    if act_return:
                        from manipulation.controller.d4_hover import corrected_tick
                        best_error = None
                        progress_time = time.monotonic()

                        def correct_shoulder():
                            nonlocal best_error, progress_time
                            measured_tick, written = shoulder_registers
                            error = abs(target_ticks - measured_tick)
                            if measured_tick < start - 14:
                                raise RuntimeError(f'Shoulder passed measured lift limit: {measured_tick}')
                            if not error or best_error is None or error < best_error:
                                best_error = error or None
                                progress_time = time.monotonic()
                            elif time.monotonic() - progress_time >= 3:
                                raise RuntimeError(f'Shoulder stalled: planned {target_ticks}, written {written}, measured {measured_tick}')
                            candidate = corrected_tick(target_ticks, measured_tick, written)
                            if candidate != written and start - 18 <= candidate <= start:
                                latched = controller.raw(controller.goal)
                                goal = controller.apply_raw_arm_goal(latched | {joint: candidate}, latched)
                                if goal is not None:
                                    log('command', dict(command=goal, phase='act_shoulder_correction'))
                            log('act_encoder_feedback', dict(planned_ticks=target_ticks, measured_ticks=measured_tick,
                                                             readback_goal_ticks=written, written_ticks=controller.raw(controller.goal)[joint]))
                            return error

                        while True:
                            cycle()
                            if correct_shoulder() == 0:
                                break
                        print(f'Shoulder encoder {start} to {shoulder_registers[0]} ticks. Holding {target_ticks}.', flush=True)
                    else:
                        lift_by_feedback(move, cycle, lambda: shoulder_registers, target_ticks, limit_ticks, log)
                elif checked_transfer:
                    # Trial 2 cleared with 8 ticks. Trial 5 traveled 14 ticks from
                    # this posture. Use measured displacement, including after close.
                    start = before_ticks[joint]
                    lift_by_feedback(move, cycle, lambda: shoulder_registers,
                                     start - 8, start - 14, log)
                else:
                    tap_to(controller, joint, min(lift_start, target), cycle)
                log('phase_finished', dict(joint=joint, goal=controller.goal[joint],
                                           measured=controller.measured[joint]))
                if checked_transfer:
                    after, after_ticks = wrist_observation()
                    result = check_knight(before[2], after[2]) if after_ticks[joint] < before_ticks[joint] else {
                        'decision': 'uncertain', 'reason': 'no measured upward shoulder travel'}
                    log('wrist_pickup_check', dict(before_frame=before[:2], after_frame=after[:2],
                                                  before_ticks=before_ticks, after_ticks=after_ticks, **result))
                    print(f'Wrist pickup check: {result["decision"]}. Inspect the actual knight; S if it is not clear.', flush=True)
                if pickup_e4:
                    confirm('e4_clear', 'Check the knight is clear of e4. Enter to record clearance and '
                            'finish in supervised recovery. S stops without confirming clearance.',
                            maintain=correct_shoulder if act_return else None)
                    return
                if level_from_board:
                    level_return_hover(controller, confirm, cycle, move, log)
                    return
                carry_and_place(registered_move, confirm, source,
                                lambda ticks: pan_by_feedback(controller, move, cycle, log,
                                    ticks + offsets[destination]['shoulder_pan'], HOVER_INSPECTION_TICKS),
                                recenter_e4=recenter_e4,
                                elbow_target=2480 if checked_transfer or offsets[source]['elbow_flex'] or offsets[destination]['elbow_flex'] else None)
                next_action = 'begin the return pickup' if round_trip and leg_index == 0 else 'finish'
                confirm(f'{destination}_release_observed',
                        f'Fingers opened. Check the knight stayed flat on {destination}. Enter to {next_action}.')
        except BaseException as exc:
            reason = repr(exc)
            log('stopped', reason)
            raise
        finally:
            if setup_worker is not None:
                setup_done.set()
                setup_worker.join()
            try:
                if arm.enabled:
                    arm.operator.recovering = True
                    arm.recover(reason)
            finally:
                if arm.bus.is_connected and not arm.enabled:
                    arm.close()
                video.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--record-planner-f4-placement', action='store_true', help='ACT pickup on e4, planned carry to f4, then manual release demonstration with the jogger')
    mode.add_argument('--empty-carry', choices=('off','on'), help='Supervised empty e4 to f4 planner test, correction suppression off or on')
    mode.add_argument('--act-transfer', nargs=2, choices=('e4','f4'), metavar=('FROM','TO'), help='Supervised ACT round trip with planned carry between adjacent squares')
    mode.add_argument('--act-manual-carry-f4', action='store_true', help='ACT pickup on e4, keyboard carry, ACT set-down on f4')
    mode.add_argument('--raise-only', action='store_true', help='Test a 3 mm vertical rise from current encoders and hold')
    mode.add_argument('--validate-tip', type=int, choices=(1, 2, 3, 4, 5), help='Supervised fitted fixed-fingertip validation hover')
    mode.add_argument('--hover-d4', action='store_true', help='Raise from the current pose, then hover over registered d4 for inspection')
    mode.add_argument('--open-f4-only', action='store_true',
                      help='Hold the measured arm pose and open only the jaw for a knight already supported on f4')
    mode.add_argument('--checked-e4-f4', action='store_true',
                      help='One-way taught e4 to f4 transfer with a live wrist verdict before clearance confirmation')
    mode.add_argument('--center-f4', action='store_true', help='Resume from the recorded off-center f4 hover')
    mode.add_argument('--place-f4', action='store_true', help='Lower from the centered f4 hover and confirm before opening')
    mode.add_argument('--round-trip', nargs='?', const='f4', choices=tuple(PLACEMENT),
                      help='Record fixed and wrist views while visiting the other square and returning (default start f4)')
    mode.add_argument('--act-pickup-e4-return', action='store_true',
                      help='Use the registered e4 return pose and a measured-relative ACT lift')
    mode.add_argument('--act-pickup-e4', action='store_true',
                      help='Use ACT for the grasp request and post-close shoulder lift, then pause')
    mode.add_argument('--pickup-e4', action='store_true', help='Record both views, open on e4, close, lift and hold for inspection')
    mode.add_argument('--recenter-e4', action='store_true', help='Lift, center and release the knight on e4')
    mode.add_argument('--center-e4', action='store_true', help='Resume from the recorded e4 hover for a pan-only correction before placement')
    mode.add_argument('--level-e4', action='store_true', help='Inspect a -0.5 degree wrist tap at the recorded e4 return hover before optional pan')
    mode.add_argument('--level-e4-from-board', action='store_true', help='Grip and lift from e4 before the supervised wrist trial')
    mode.add_argument('--source', choices=tuple(PLACEMENT), default='f4')
    args = parser.parse_args()
    if args.act_transfer and len(set(args.act_transfer)) != 2:
        parser.error('Choose two different squares')
    run(args.output, args.round_trip or args.source, args.center_f4, args.place_f4,
        args.round_trip is not None, args.recenter_e4, args.center_e4, args.level_e4, args.level_e4_from_board, args.pickup_e4, args.act_pickup_e4, args.act_pickup_e4_return, args.checked_e4_f4, args.open_f4_only, args.hover_d4, args.raise_only, args.act_manual_carry_f4, args.validate_tip,args.act_transfer,args.empty_carry,args.record_planner_f4_placement)
