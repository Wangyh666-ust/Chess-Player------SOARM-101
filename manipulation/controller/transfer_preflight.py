"""Capture live registration and a stationary encoder snapshot without motor writes."""
import argparse
from pathlib import Path
import time

from robot_calibration.collection.collect_robot_calibration import (
    LeRobotArm, check_positions, read_limits, require_unowned_port,
)
from manipulation.controller.powered_placement import StereoRecorder
from manipulation.piece_profiles import ROUND_TRIP_PIECES
from robot_calibration.collection.start_registration import capture_registration
from manipulation.controller.visual_controller import confirmed_pose_ticks, load_transfer_trial, transfer_setup
from robot_calibration.records import read_json, write_json


def capture(args, *, check_stop=None, square=None):
    registration_options = {'square': square} if square else {}
    trial = None if square else load_transfer_trial(args.sheet, args.trial)
    session = read_json(args.session)
    limits = read_limits(Path(session['limits']))
    require_unowned_port(args.port)
    args.output.mkdir(parents=True)
    arm = LeRobotArm(args.port, args.robot_id)
    try:
        hardware = arm.connect()
        if hardware != session['hardware']:
            raise RuntimeError('Live hardware differs from the reviewed passive snapshot')
        initial = confirmed_pose_ticks(arm.bus)
        check_positions(arm.normalized_positions(initial), limits)
        video = StereoRecorder(args.fixed_camera, args.wrist_camera, side_name='wrist',
                               side_resolution=(1280, 720))
        try:
            def check_session():
                if check_stop is not None:
                    check_stop()
                video.check()

            wait_for_camera = square is not None or check_stop is not None or trial['piece'] in ROUND_TRIP_PIECES
            if wait_for_camera:
                for name, camera in video.cameras.items():
                    camera.on_connection = lambda event, frame, view=name: print(f'{view} {event} at frame {frame}', flush=True)
                registration_options.update(square=square or trial['source'], wait_for_markers=True)
            video.start(args.output, time.monotonic(), **({'poll': check_session} if wait_for_camera else {}))
            capture_registration(video.cameras['fixed'], [], args.output, **registration_options,
                                 check_session=check_session if check_stop is not None else video.check)
            final = confirmed_pose_ticks(arm.bus)
            check_positions(arm.normalized_positions(final), limits)
            if any(abs(final[j] - initial[j]) > 2 for j in initial):
                raise RuntimeError('The arm moved during the passive registration capture')
            hardware_after = arm.bus.sync_read('Torque_Enable', normalize=False, num_retry=0)
            if hardware_after != hardware['registers']['Torque_Enable']:
                raise RuntimeError('Torque state changed during the passive capture')
        finally:
            video.close()
        write_json(args.output / 'passive-snapshot.json', dict(
            trial=trial, hardware=hardware, profile=read_json(Path(session['profile'])),
            limits=limits, start_raw=initial, final_raw=final, motion_ready=False))
    finally:
        if arm.bus.is_connected:
            arm.close()
    if trial is not None:
        print(transfer_setup(trial))
    print(f'Passive capture saved in {args.output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('sheet', 'session', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    for name in ('port', 'robot-id', 'fixed-camera', 'wrist-camera'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--trial', type=int, default=1)
    args = parser.parse_args()
    try:
        capture(args)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(2, f'Passive preflight blocked: {exc}\n')


if __name__ == '__main__':
    main()
