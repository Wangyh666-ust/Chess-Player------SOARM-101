"""Session 2 measurements in board axes. This module has no device entry point."""
from pathlib import Path
import math
import subprocess
import time

import chess
import numpy as np

from gameplay import chess_game as game
from manipulation.controller import pick_and_place as transfer
from robot_calibration.collection.collect_robot_calibration import read_limits
from robot_calibration.collection.start_registration import BENCH_CELL_PITCH_M, level_pose, median_fit
from robot_calibration.records import JOINTS, read_json, sha256, write_json

ARCHIVE = Path('runs/manipulation')
STAGED = ARCHIVE / 'g1-staged-opening-01'
R36 = Path('runs/robot-calibration/square-transfer-archive-check-01/R36/capture')
LINE = ('g1f3', 'e7e5', 'f3d4')


def version(output):
    files = [Path('gameplay/chess_game.py'), Path('manipulation/board_clearance.py'),
             *(Path('manipulation/controller') / (name + '.py') for name in
               ('pick_and_place', 'supervised_transfer', 'supervised_transfer_plan', 'visual_controller', 'transfer_preflight')),
             *Path(__file__).parent.glob('*.py')]
    write_json(output / 'version.json', dict(head=subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], text=True).strip(), sha256={str(f): sha256(f) for f in files}))


def position_before(move, *, after_reply=False):
    board = chess.Board()
    if move == 'f3d4' or after_reply:
        for ply in LINE[:2]:
            board.push_uci(ply)
    if move not in ('g1f3', 'f3d4', 'b1c3') or chess.Move.from_uci(move) not in board.legal_moves:
        raise ValueError(f'Unsupported Session 2 position for {move}')
    return board


def read_survey(path):
    survey = read_json(path)
    if not survey.get('evidence') or not isinstance(survey['evidence'], list):
        raise ValueError('List the local setup images and measurement records in evidence')
    for item in survey['evidence']:
        if not (path.parent / item).is_file():
            raise ValueError(f'Missing survey evidence relative to {path}: {item}')
    survey['evidence'] = [str((path.parent / item).resolve()) for item in survey['evidence']]
    if type(survey.get('ruler_edge_mm')) not in (int, float) or not math.isfinite(survey['ruler_edge_mm']):
        raise ValueError('Record the independently measured rank-1 playing-edge distance')
    return survey


def surveyed_trial(board, survey, *, archive=False):
    move = survey['move']
    src, dst = move[:2], move[2:]
    if chess.Move.from_uci(move) not in board.legal_moves:
        raise ValueError(f'{move} is illegal on the observed board')
    occupancy = {chess.square_name(s): p.symbol() for s, p in board.piece_map().items()}
    poses = survey['poses_mm_deg']
    required = {src, 'f1', 'h1'} if src in ('g1', 'f3') else {src, 'a1', 'c1', 'b2'}
    if not archive:
        if survey.get('remaining_poses_verified') is not True:
            raise ValueError('Check the rest of the occupied board against the modeled poses')
        if 'e5' in occupancy:
            required.update(('e5', 'f3', 'f1', 'h1'))
    if not required <= poses.keys() or poses.keys() - occupancy.keys():
        raise ValueError(f'Survey occupied squares including {sorted(required)}')
    for square, pose in poses.items():
        if (len(pose) != 3 or any(type(v) not in (float, int) or not math.isfinite(v) for v in pose)
                or any(abs(v) >= 500 * pitch for v, pitch in zip(pose[:2], BENCH_CELL_PITCH_M))):
            raise ValueError(f'Expected within-square X/Y mm and measured yaw in degrees on {square}')
    trial = transfer.move_trial(src, dst, occupancy, poses[src][2], poses[src][:2])
    trial['record_block_pose'] = True
    trial['neighbor_poses_mm_deg'] = {sq: p for sq, p in poses.items() if sq != src}
    posture = survey['posture']
    if posture == 'normal':
        if survey.get('jaw') is not None:
            raise ValueError('The normal controller uses its own calibrated jaw window')
    else:
        if move != 'g1f3' or posture not in ('raised', 'refined'):
            raise ValueError('The candidate pickup posture applies only to g1f3')
        jaw = survey['jaw']
        low, high = jaw['ticks']
        gaps = jaw['gaps_mm']
        if (jaw['depth_mm'] != 5 or type(low) is not int or type(high) is not int
                or low > high or (not archive and low == high) or len(gaps) != 2
                or any(type(g) not in (float, int) or not math.isfinite(g) or g <= 0 for g in gaps)
                or gaps[0] > gaps[1]):
            raise ValueError('Use two ordered measured jaw endpoints at 5 mm pad depth; single ticks are archive-only')
        if not archive:
            target, uncertainty = jaw['target_mm'], jaw['uncertainty_mm']
            if (target not in (14.1, 17.95) or type(uncertainty) not in (int, float)
                    or not math.isfinite(uncertainty) or uncertainty <= 0
                    or any(abs(g - target) > uncertainty for g in gaps)):
                raise ValueError('Select a measured jaw interval consistent with the comparison width at both endpoints')
        # Only geometric IK search parameters cross this boundary. The original
        # taught grasp range remains the acceptance test in the phase planner.
        name = f'{posture}-jaw2160-bishop5-rook4-left1.json'
        candidate = read_json(STAGED / name)['candidate']
        trial['pickup_geometry'] = dict(opening_window_ticks=[low, high], tip_offset_mm=candidate['offset_mm'],
                                        pitch_deg=candidate['pitch_deg'], roll_deg=candidate['roll_deg'],
                                        entry_height_mm=candidate['height_mm'])
    return trial


def edge_mm(registration):
    return float(-1000 * np.linalg.inv(level_pose(median_fit(registration)['q']))[1, 3])


def phase_evidence(folder):
    # The controller creates each phase directory immediately before that call,
    # including the resized approach. The phase start is distinct from a failed
    # interior sample. The full request and plan retain every quantized goal.
    requests = sorted(folder.glob('*/request.json'), key=lambda p: p.stat().st_mtime_ns)
    phases = {}
    for path in requests:
        request = read_json(path)
        phase = dict(phase=request['phase'], start=request['start'], request=str(path))
        plan = path.with_name('plan.json')
        if plan.exists() and plan.stat().st_size:
            try:
                data = read_json(plan)
            except ValueError:
                phase['incomplete_plan'] = str(plan)
            else:
                phase.update(taps=len(data['goals']), end=data['goals'][-1], plan=str(plan))
        miss = path.with_name('grasp-miss.json')
        if miss.exists():
            phase['closest_grasp'] = read_json(miss)
        phases[path.parent.name] = phase
    return phases


def screen(folder, board, survey, pose, registration, *, provenance, session=transfer.SESSION,
           hold=False, archive=False):
    folder.mkdir(parents=True, exist_ok=False)
    report = dict(move=survey['move'], fen=board.fen(), survey=survey, encoder_source=provenance,
                  input_ticks=pose['final'], rank1_edge_mm=edge_mm(registration),
                  registration_frames=[s.get('frame') for s in registration], nominal=True)
    write_json(folder / 'registration.json', {'observations': registration})
    write_json(folder / 'pose.json', pose)
    try:
        if set(pose['final']) != set(JOINTS) or any(type(v) is not int for v in pose['final'].values()):
            raise ValueError('Six complete measured encoder readings are required')
        trial = surveyed_trial(board, survey, archive=archive)
        report['trial'] = trial
        reviewed = read_json(session)
        args = (registration, reviewed['hardware'], read_json(Path(reviewed['profile'])),
                read_limits(Path(reviewed['limits'])), folder, lambda: time.sleep(.02))
        if hold:
            transfer.screen_from_encoders(trial, pose['final'], *args)
        else:
            transfer.screen_move(trial, pose, *args)
        report['status'] = 'screened through withdrawal'
    except (ValueError, RuntimeError) as exc:
        report.update(status='stopped', reason=str(exc))
    phases = report['phases'] = phase_evidence(folder)
    if phases and 'reason' in report:
        report['first_rejected_phase'] = list(phases.values())[-1]['phase']
    write_json(folder / 'result.json', report)
    print(f"{folder.name}: {report['status']} at {report['rank1_edge_mm']:.1f} mm"
          + (f" — {report['reason']}" if 'reason' in report else ''), flush=True)
    return report
