"""One supervised physical transfer, or its device-free startup screen.

Run from the repository root with .venv-robot-calibration/bin/python -m
manipulation.controller.pick_and_place --help. Square names and piece
symbols follow python-chess. Orientation is measured in board coordinates.
The rank-8-facing white knight uses ACT. Other piece types use the supervised
round-trip profiles and a fresh registered preflight during execution. An
experimental bench session can enable supervised per-piece jaw policies.
"""
import argparse
import csv
import math
import os
import re
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

from manipulation.piece_profiles import ROUND_TRIP_PIECES, round_trip_profile

SESSION = Path('runs/robot-calibration/manual-jog-20261122-093731/session-calibrated.json')
CAMERAS = Path('/dev/v4l/by-id')
BENCH = dict(
    port='/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B7B014135-if00',
    robot_id='yhwang_follower_arm',
    fixed_camera=CAMERAS / 'usb-CN02KX4NLG0004ABK00_USB_Camera_CN02KX4NLG0004ABK00-video-index0',
    wrist_camera=CAMERAS / 'usb-HD_Camera_Manufacturer_USB_2.0_Camera-video-index0',
    angetube_camera=CAMERAS / 'usb-Angetube_Live_Camera_Angetube_Live_Camera_20211101015-video-index0',
)
KINDS = dict(p='pawn', n='knight', b='bishop', r='rook', q='queen', k='king')


class PreflightRejected(ValueError):
    """The registered scene or grasp rules ruled out this particular move."""


def move_trial(source, destination, position, yaw_deg, offset_mm, *, replay=False):
    """Choose the physical profile from the source piece in both replay and execution.

    The replay keyword remains accepted for existing callers.
    """
    if (any(not re.fullmatch('[a-h][1-8]', s) for s in (*position, source, destination))
            or any(symbol.lower() not in KINDS for symbol in position.values())
            or source not in position or destination in position):
        raise ValueError('Supply the occupied squares before pickup and an empty destination')
    symbol = position[source]
    kind = KINDS[symbol.lower()]
    recorded_piece = kind in ROUND_TRIP_PIECES
    if not math.isfinite(yaw_deg):
        raise ValueError('Source yaw must be finite')
    if not recorded_piece and (symbol != 'N' or yaw_deg % 360 != 90):
        raise ValueError('The available ACT contact profile is for the white knight facing rank 8')
    dx, dy = offset_mm
    if not all(math.isfinite(v) for v in (dx, dy)):
        raise ValueError('Source offsets must be finite board X/Y distances in millimetres')
    return dict(order=1, role='reference', game_total=1, notation=source + destination,
                **({'profiled_square_transfer': True} if recorded_piece else {}),
                square_transfer=not recorded_piece, source=source, destination=destination,
                piece=kind, color='white' if symbol.isupper() else 'black', yaw_deg=yaw_deg % 360, offset_mm=[dx, dy],
                neighbors=[[s, KINDS[p.lower()]] for s, p in sorted(position.items()) if s != source])


def screen_move(trial, pose, registration, hardware, profile, limits, output, poll):
    """Run the nominal transfer and observation screens on a live or archived passive snapshot."""
    import numpy as np
    from robot_calibration.collection.start_registration import level_pose, median_fit
    from robot_calibration.records import JOINTS
    if pose['torque'] != dict.fromkeys(JOINTS, 0):
        raise ValueError('The transfer screen needs six torque-off readings')
    board_from_base = np.linalg.inv(level_pose(median_fit(registration)['q']))
    # Board Y starts at the playing edge of rank 1 and increases toward rank 8.
    print(f'Rank-1 playing edge from arm base origin along board +Y: '
          f'{-1000 * board_from_base[1, 3]:.1f} mm', flush=True)
    screen_from_encoders(trial, pose['final'], registration, hardware, profile, limits, output, poll)


def screen_from_encoders(trial, start, registration, hardware, profile, limits, output, poll):
    import numpy as np
    from manipulation.calibration import arm_ticks_to_degrees
    from manipulation.controller.supervised_transfer import D4_GRASP_ACCEPT_M, KNIGHT_PICKUP, PHASES, SQUARE_PHASES, grasp_pose_error, plan_phase
    from manipulation.controller.visual_controller import WristIK

    trial.pop('screened_carry_height_mm', None)
    knight = trial['piece'] == 'knight'
    context = dict(trial=trial.copy(), registration=registration, calibration=hardware['calibration'],
                   profile=profile, limits=limits, aligned_d4_pickup=knight, d4_from_above=knight)
    if knight:
        fk = SimpleNamespace(ik=WristIK(profile), arm=SimpleNamespace(
            normalized_positions=lambda raw: arm_ticks_to_degrees(hardware['calibration'], raw)))
    if trial.get('profiled_square_transfer'):
        from .visual_controller import run_clearance_check
        from robot_calibration.records import write_json
        directory = output / 'profile-check'
        directory.mkdir()
        write_json(directory / 'registration.json', dict(observations=registration))
        write_json(directory / 'game-start.json', dict(trial=trial, hardware=hardware, profile=profile,
                                                       limits=limits, final_raw=start))
        report = run_clearance_check(['--game-start', str(directory)], directory, trial['order'], poll,
                                     **({'pickup_only': True} if trial.get('bench_pickup_only') else {}))
        if report.get('screened_carry_height_mm') is not None:
            context['trial']['screened_carry_height_mm'] = report['screened_carry_height_mm']
    for phase, _ in (SQUARE_PHASES if trial.get('square_transfer') or trial.get('profiled_square_transfer') else PHASES):
        if phase == 'test-lift':
            # Nominal measured loaded width for the screen. Live execution
            # constructs its attachment from the actual clamp feedback.
            loaded = (KNIGHT_PICKUP['r36_loaded_replay_ticks'] if knight
                      else round_trip_profile(trial['piece'])['pickup']['loaded_encoder_ticks'])
            start = start | {'gripper': loaded}
            context['clamped_at'] = start
        if phase == 'open':
            context['before_open'] = start
        request = context | dict(phase=phase, start=start, preflight=True)
        if trial.get('profiled_square_transfer') and phase in ('clamp', 'test-lift', 'carry', 'lower', 'open', 'withdraw', 'observe-start', 'observe-end'):
            request['held'] = start
        result = plan_phase(request, output / phase, poll)
        if phase == 'approach' and 'jaw_setup' in result:
            sized = result['jaw_setup']['goals'][-1]
            result = plan_phase(request | dict(start=sized), output / 'approach-sized', poll)
        start = result['goals'][-1]
        if phase == 'descend' and knight:
            spec = result['descent_range']
            local, targets = np.asarray(spec['local_points']), np.asarray(spec['base_targets'])
            if grasp_pose_error(fk, start, local, targets) > D4_GRASP_ACCEPT_M:
                start = next((q for q in result['goals']
                              if grasp_pose_error(fk, q, local, targets) <= D4_GRASP_ACCEPT_M), None)
                if start is None:
                    if trial.get('record_block_pose'):
                        from robot_calibration.records import write_json
                        error, index = min((grasp_pose_error(fk, q, local, targets), i)
                                           for i, q in enumerate(result['goals']))
                        write_json(output / phase / 'grasp-miss.json', dict(
                            closest_goal_index=index, modeled_ticks=result['goals'][index],
                            error_mm=1000 * error, tolerance_mm=1000 * D4_GRASP_ACCEPT_M))
                    raise PreflightRejected('The screened descent misses the demonstrated grasp range')
        if phase == 'test-lift' and trial.get('bench_pickup_only'):
            break
        if phase in ('observe-start', 'observe-end') and result['goals'] == [result['start']]:
            print(f'{phase} screened at the registered observation pose (no tap)', flush=True)
        else:
            print(f'{phase} screened from current plan ({len(result["goals"])} taps)', flush=True)
    if 'screened_carry_height_mm' in context['trial']:
        trial['screened_carry_height_mm'] = context['trial']['screened_carry_height_mm']


def pick_and_place(source, destination, *, position, yaw_deg, output, replay_from=None,
                   offset_mm=(0., 0.), session=SESSION, **bench):
    """Run one move and return the controller exit code. replay_from opens no devices.

    position maps occupied algebraic squares to FEN symbols before the move.
    A chess.Board caller can use {chess.square_name(s): p.symbol() for s, p in
    board.piece_map().items()}. The caller retains ownership of its board.
    bench may override the R36 port, robot_id and three camera device names.
    """
    # The chess engine and the bench controller have separate environments.
    # Inherit the local terminal so the operator can stop motion or take over.
    command = [os.getenv('CALIBRATION_PYTHON', '.venv-robot-calibration/bin/python'),
               '-m', 'manipulation.controller.pick_and_place', source, destination,
               '--occupants', *(f'{s}={p}' for s, p in position.items()), '--yaw-deg', str(yaw_deg),
               '--offset-mm', *map(str, offset_mm), '--output', str(output), '--session', str(session)]
    command.extend(['--execute'] if replay_from is None else ['--replay-from', str(replay_from)])
    for key, value in bench.items():
        command.extend(('--' + key.replace('_', '-'), str(value)))
    return subprocess.run(command).returncode


def run_move(source, destination, *, position, yaw_deg, output, replay_from, offset_mm, session, game=None, **bench):
    trial = move_trial(source, destination, position, yaw_deg, offset_mm, replay=replay_from is not None)
    return run_trial(trial, output=output, replay_from=replay_from, session=session, game=game, **bench)


def run_trial(trial, *, output, replay_from, session, game=None, withdrawal_restart=None, bench_knight_act=True, **bench):
    """Run a prepared square-transfer trial through the ordinary startup and recovery."""
    from robot_calibration.records import read_json
    from robot_calibration.collection.collect_robot_calibration import read_limits
    from manipulation.controller import visual_controller

    if trial['piece'] in ROUND_TRIP_PIECES:
        trial = trial | {'profiled_square_transfer': True}
    output = Path(output)
    if replay_from is not None:
        capture = Path(replay_from)
        reviewed = read_json(Path(session))
        if trial.get('bench_pickup_only') and (reviewed.get('supervised_piece_act') is not True
                                              or trial['piece'] not in ROUND_TRIP_PIECES or game is not None):
            raise ValueError('Pickup-only requires a supervised single-piece bench trial')
        choose_alternative = getattr(game, 'screen_before_pickup', False) is True

        def replay(candidate):
            directory = game.turn_dir() if choose_alternative else output
            directory.mkdir(parents=True, exist_ok=False)
            if reviewed.get('supervised_piece_act') is True:
                from .piece_act import load_policies
                from robot_calibration.records import write_json
                policies = load_policies(reviewed, read_json(Path(reviewed['profile'])), [candidate['piece']])
                if policies:
                    kind = candidate['piece']
                    write_json(directory/'contact-policies.json', dict(piece=kind, **policies[kind].identity()))
            screen_move(candidate, read_json(capture / 'pose.json'),
                        read_json(capture / 'registration.json')['observations'], reviewed['hardware'],
                        read_json(Path(reviewed['profile'])), read_limits(Path(reviewed['limits'])),
                        directory, lambda: time.sleep(.02))
        if choose_alternative:
            game.screen_candidates(trial, replay, lambda: time.sleep(.02))
        else:
            replay(trial)
        return 0
    args = ['--backend', 'lerobot', '--console-transfer', '--automatic-transfer', str(output / 'preflight'),
            '--session', str(session), '--output', str(output)]
    for key, value in bench.items():
        args.extend(('--' + key.replace('_', '-'), str(value)))
    return visual_controller.main(args, square_trial=trial, game=game,
                                  **({'bench_knight_act': True} if bench_knight_act else {}),
                                  **({'withdrawal_restart': withdrawal_restart} if withdrawal_restart else {}))


def write_transfer_sheet(sheet, trial):
    row = {key: trial[key] for key in ('order', 'role', 'piece', 'color', 'source', 'destination', 'notation',
                                       'game_total', 'yaw_deg')}
    row.update(layout='combined' if trial['neighbors'] else 'clear',
               source_offset_x_mm=trial['offset_mm'][0], source_offset_y_mm=trial['offset_mm'][1],
               neighbors=' '.join(f'{square} {kind}' for square, kind in trial['neighbors']))
    with sheet.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, row.keys())
        writer.writeheader()
        writer.writerow(row)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source')
    parser.add_argument('destination')
    parser.add_argument('--occupants', required=True, nargs='+', metavar='SQUARE=SYMBOL',
                        help='Entire physical board before pickup, e.g. d4=N a1=K')
    parser.add_argument('--yaw-deg', type=float, required=True, help='Observed source yaw, +90 faces rank 8')
    parser.add_argument('--offset-mm', type=float, nargs=2, default=(0., 0.), metavar=('X', 'Y'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--session', type=Path, default=SESSION)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--replay-from', type=Path, help='Screen using archived pose.json and registration.json')
    mode.add_argument('--execute', action='store_true', help='Start the supervised bench controller')
    for key in BENCH:
        parser.add_argument('--' + key.replace('_', '-'), default=BENCH[key])
    args = vars(parser.parse_args(argv))
    args.pop('execute')
    try:
        entries = args.pop('occupants')
        position = dict(entry.split('=') for entry in entries)
        if len(entries) != len(position):
            raise ValueError('Duplicate occupied square')
        return run_move(position=position, **args)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(2, f'{exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
