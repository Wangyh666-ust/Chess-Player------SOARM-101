"""Execute one preflight-checked empty-board survey in the operator's local terminal."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np

from manipulation.controller import placement_guards as guards
from robot_calibration.collection.collect_robot_calibration import LeRobotArm, require_unowned_port
from manipulation.controller.powered_placement import StereoRecorder
from robot_calibration.collection.start_registration import capture_registration, displacement, median_fit
from robot_calibration.collection.stop_recovery import StepKeys
from manipulation.controller.supervised_transfer import encode_raw, run
from manipulation.controller.visual_controller import JogController, WristIK, confirmed_pose_ticks
from robot_calibration.records import JOINTS, read_json, sha256, write_json


def registration_matches(screened, live):
    for square in ('a1', 'a8', 'h1', 'h8'):
        shift, yaw = displacement(screened, live, square)
        if np.linalg.norm(shift) > .001 or abs(yaw) > np.deg2rad(.4):
            return False
    return True


def recertify(output, routes, snapshot, observations, poll):
    passive = output / 'live-preflight'
    passive.mkdir()
    write_json(passive / 'passive-snapshot.json', snapshot)
    write_json(passive / 'registration.json', dict(observations=observations))
    result = passive / 'plan.json'
    executable = os.environ.get('CHESS_SIM_PYTHON', '.venv-control/bin/python')
    env = os.environ.copy()
    paths = ('.', os.environ.get('CALIBRATION_PYTHON_LIB', str(Path(sys.prefix) / f'lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages')),
             env.get('PYTHONPATH', ''))
    env['PYTHONPATH'] = os.pathsep.join(path for path in paths if path)
    with (passive / 'planner.log').open('x') as log:
        child = subprocess.Popen([executable, '-m', 'robot_calibration.analysis.empty_board_sweep',
                                  '--capture', str(passive), '--routes', str(routes), '--output', str(result)],
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            deadline = time.monotonic() + 90
            while child.poll() is None:
                poll()
                if time.monotonic() > deadline:
                    raise RuntimeError('Live sweep certification timed out')
                time.sleep(.1)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
    if child.returncode:
        detail = (passive / 'planner.log').read_text().strip().splitlines()
        raise RuntimeError('Live sweep certification failed' + (f' ({detail[-1]})' if detail else ''))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ('plan', 'session', 'output'):
        parser.add_argument('--' + path, type=Path, required=True)
    parser.add_argument('--routes', type=Path, help='Recheck surveyed targets from live registration before energizing')
    parser.add_argument('--stop-after-b8', action='store_true', help='Run only the checked a8 to b8 prefix')
    for name in ('reviewed-sha256', 'port', 'robot-id', 'fixed-camera', 'wrist-camera'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    if not sys.stdin.isatty() or sha256(args.plan) != args.reviewed_sha256:
        parser.error('Use a local operator terminal and the reviewed plan checksum')
    plan = read_json(args.plan)
    session = read_json(args.session)
    ends = [visit['index'] for visit in plan['visits']]
    squares = {visit['square'] for visit in plan['visits']}
    if (len(ends) != 64 or ends != sorted(set(ends)) or ends[0] < 0
            or squares != {file + rank for file in 'abcdefgh' for rank in '12345678'}
            or ends[-1] != len(plan['goals']) - 1 or not plan['clearance']['clear']
            or any(raw['gripper'] != plan['start']['gripper'] for raw in plan['goals'])):
        parser.error('The sweep requires a clear, stationary-gripper route through all 64 visits')
    require_unowned_port(args.port)
    args.output.mkdir(parents=True, exist_ok=False)
    arm = LeRobotArm(args.port, args.robot_id)
    cameras = None
    reason = 'Empty-board sweep aborted'
    origin = time.monotonic()
    last_feedback = None
    active_square = None
    stop_reason = None

    def stop_signal(*_):
        raise KeyboardInterrupt('Sweep interrupted')

    signal.signal(signal.SIGTERM, stop_signal)
    with (args.output / 'samples.jsonl').open('x', buffering=1) as trace:
        def emit(event, **data):
            nonlocal last_feedback, active_square, stop_reason
            now = time.monotonic()
            if event == 'feedback':
                last_feedback = data['registers']['Present_Position']
            if event == 'empty_sweep_leg_started':
                active_square = data['square']
                print(f"Checking {active_square} at {data['height_mm']} mm", flush=True)
            if event in ('automatic_check_failed', 'automatic_stopped', 'automatic_fault'):
                stop_reason = f'{active_square or data["phase"]}: {data["reason"]}'
            if event == 'empty_sweep_clearance_exit':
                for box, joints in data['violations'].items():
                    for joint, (actual, lo, hi) in joints.items():
                        print(f'{active_square} waypoint {data["waypoint_index"]}, box {box}: '
                              f'{joint} measured {actual}, allowed {lo}–{hi} ticks.', flush=True)
            arrival = event in ('empty_sweep_arrival', 'empty_sweep_arrival_miss', 'empty_sweep_b8_settled')
            if cameras is not None and (arrival or event in ('feedback',
                                                  'empty_sweep_elbow_held_entry', 'empty_sweep_tracking_stop',
                                                  'empty_sweep_elbow_wait', 'empty_sweep_elbow_wait_complete',
                                                  'empty_sweep_shoulder_tap', 'empty_sweep_shoulder_tap_restored',
                                                  'empty_sweep_shoulder_tap_blocked', 'empty_sweep_coarse_order',
                                                  'empty_sweep_clearance_exit',
                                                  'automatic_check_failed')):
                pair = {view: cam.latest_sample for view, cam in cameras.cameras.items()}
                if arrival and any(f is None or now - origin - f[1] > .3 for f in pair.values()):
                    return False
                data['frames'] = {view: f[0] for view, f in pair.items() if f is not None}
            if event == 'empty_sweep_arrival_miss':
                print(f"Missed {data['square']} arrival tolerance. Continuing inside checked clearance.", flush=True)
            data.setdefault('square', active_square)
            trace.write(json.dumps(dict(event=event, time_monotonic=now, **data), allow_nan=False) + '\n')
            return True

        try:
            hardware = arm.connect()
            if hardware != session['hardware'] or hardware != plan['hardware']:
                raise ValueError('The arm calibration, gains or passive torque state changed')
            arm.prepare_recovery(Path(session['recovery']), plan['limits'], args.output)
            arm.operator = StepKeys(arm.operator)
            print('Empty-board sweep. Press S to stop. Follow the power-off prompt at the end.', flush=True)
            cameras = StereoRecorder(args.fixed_camera, args.wrist_camera, side_name='wrist',
                                     side_resolution=(1280, 720))
            origin = time.monotonic()
            emit('empty_sweep_setup', plan_sha256=args.reviewed_sha256, camera_origin_monotonic=origin)
            cameras.start(args.output, origin)

            def check_registration():
                if arm.operator.event(0) in ('stop', 'input-closed'):
                    raise InterruptedError('Stopped before energizing')
                cameras.check()

            capture_registration(cameras.cameras['fixed'], [], args.output, check_session=check_registration)
            observations = read_json(args.output / 'registration.json')['observations']
            screened, live = median_fit(plan['registration']), median_fit(observations)
            check_registration()
            actual = confirmed_pose_ticks(arm.bus)
            if not registration_matches(screened, live) or actual != plan['start']:
                if args.routes is None:
                    raise ValueError('Board registration or starting encoders changed after the route check')
                print('Rechecking the sweep from the live registration with torque off.', flush=True)
                snapshot = dict(final_raw=actual, hardware=hardware, limits=plan['limits'], profile=plan['profile'])
                checked = recertify(args.output, args.routes, snapshot, observations, check_registration)
                plan = read_json(checked)
                verification = args.output / 'registration-verification'
                verification.mkdir()
                capture_registration(cameras.cameras['fixed'], [], verification, check_session=check_registration)
                observations = read_json(verification / 'registration.json')['observations']
                if not registration_matches(live, median_fit(observations)):
                    raise ValueError('Board registration changed during live certification')
                emit('empty_sweep_recertified', plan_sha256=sha256(checked))
                actual = confirmed_pose_ticks(arm.bus)
            check_registration()
            emit('empty_sweep_passive', raw=actual)
            if actual != plan['start']:
                raise ValueError('Starting encoders changed after the route check')
            if args.stop_after_b8:
                visits = plan['visits'][:2]
                if [visit['square'] for visit in visits] != ['a8', 'b8']:
                    raise ValueError('The short check requires a8 followed by b8')
                end = visits[-1]['index'] + 1
                plan = plan | dict(visits=visits, goals=plan['goals'][:end],
                                   approach_tracking_ticks=plan['approach_tracking_ticks'][:end])
            initial = encode_raw(arm, actual, plan['limits'])
            guards.seed_and_verify(arm, initial, JOINTS, lambda event, values: emit(event, values=values))
            controller = JogController(arm, plan['limits'], WristIK(plan['profile']), emit,
                                       elbow_tracking_ticks=None, shoulder_lift_tracking_ticks=None)
            controller.goal = initial
            code = run(controller, cameras, args.output, {}, observations, hardware, plan['profile'],
                       lambda: last_feedback, empty_sweep=plan, coarse_joint_order=True,
                       settle_at_b8=args.stop_after_b8)
            completed = 'a8 to b8 check completed' if args.stop_after_b8 else 'Empty-board sweep completed'
            reason = completed if code == 0 else stop_reason or 'Empty-board sweep stopped'
            emit('empty_sweep_result', code=code, reason=reason)
            return code
        except (OSError, RuntimeError, ValueError, KeyboardInterrupt) as exc:
            reason = str(exc) or repr(exc)
            emit('empty_sweep_fault', reason=reason)
            print(f'Sweep stopped. {reason}', flush=True)
            return 4
        finally:
            try:
                if arm.enabled:
                    arm.operator.recovering = True
                    arm.recover(reason)
            finally:
                if arm.bus.is_connected and not arm.enabled:
                    arm.close()
                if cameras is not None:
                    emit('camera_recording_finished', recordings=cameras.close())


if __name__ == '__main__':
    raise SystemExit(main())
