"""Replay both board locators and fixed-camera registration on archived bench frames."""
import argparse
import json
from pathlib import Path
import sys

import chess
import cv2
import numpy as np
from scipy.spatial import ConvexHull

from final_demo.evidence import Camera
from final_demo.queen_sacrifice import PGN, positions, read_line
from robot_calibration.camera_geometry import camera_parameters, project
from robot_calibration.collection.start_registration import Registration, displacement, median_fit
from robot_calibration.kinematics import board_landmark

VISION = Path(__file__).resolve().parents[1] / 'recognition/vision_eval'
sys.path.insert(0, str(VISION))
from aruco_live_service_v10 import GridLocator


def cover_markers(frame, detector, hidden):
    masked = frame.copy()
    corners, ids, _ = detector.detectMarkers(frame)
    for polygon, marker in zip(corners, [] if ids is None else ids.ravel()):
        if marker in hidden:
            cv2.fillConvexPoly(masked, np.int32(np.rint(polygon[0])), (128, 128, 128))
    return masked


def pieces_in_image(board, observation, vertices, reg, frame):
    masked = frame.copy()
    pose = observation['board']
    camera = np.array(pose['rvec_rad'] + pose['translation_m'])
    lens = camera_parameters(reg.lens, frame.shape[1::-1])
    for square, piece in board.piece_map().items():
        center = board_landmark(chess.square_name(square), reg.pitch_m, 0)[:3]
        xyz = vertices[piece.piece_type] + center
        polygon = cv2.convexHull(np.float32(project(xyz, camera, *lens)))
        cv2.fillConvexPoly(masked, np.int32(np.rint(polygon)), (128, 128, 128))
    return masked


def opening_overlay(path, frame, board, sample, vertices, reg):
    """Put the proposed piece silhouettes next to the identical archived exposure."""
    modeled = pieces_in_image(board, sample, vertices, reg, frame)
    raw_corners, ids, _ = reg.detector.detectMarkers(frame)
    panels = []
    for image, title in ((frame, 'Recorded board'), (modeled, 'Proposed opening | modeled silhouettes')):
        _, detected, _ = reg.detector.detectMarkers(image)
        visible = set(detected.ravel()) if detected is not None else set()
        panel = image.copy()
        for polygon, marker in zip(raw_corners, ids.ravel()):
            pts = np.int32(np.rint(polygon[0]))
            color = (90, 235, 135) if marker in visible else (80, 120, 255)
            cv2.polylines(panel, [pts], True, color, 3)
            label = '5 / d1' if marker == 5 else str(marker)
            origin = tuple(pts.min(axis=0) - [0, 5])
            cv2.putText(panel, label, origin, cv2.FONT_HERSHEY_SIMPLEX, .9, (20, 20, 20), 5, cv2.LINE_AA)
            cv2.putText(panel, label, origin, cv2.FONT_HERSHEY_SIMPLEX, .9, color, 2, cv2.LINE_AA)
        # Crop to board and both base markers using the measured pixels.
        xy = np.concatenate(raw_corners).reshape(-1, 2)
        lo = np.maximum(0, xy.min(0).astype(int) - 65)
        hi = np.minimum(image.shape[1::-1], xy.max(0).astype(int) + 60)
        crop = panel[lo[1]:hi[1], lo[0]:hi[0]]
        crop = cv2.resize(crop, (660, round(crop.shape[0]*660/crop.shape[1])), interpolation=cv2.INTER_AREA)
        panel = cv2.copyMakeBorder(crop, 52, 0, 0, 0, cv2.BORDER_CONSTANT, value=(31, 32, 29))
        cv2.putText(panel, title, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, .78, (245, 245, 240), 2, cv2.LINE_AA)
        panels.append(panel)
    if not cv2.imwrite(str(path), np.hstack(panels)):
        raise OSError(f'Could not write {path}')


def compact_grid(locator, frame):
    grid = locator.detect(frame)
    return {k: grid[k] for k in ('valid', 'reason', 'marker_ids', 'reprojection_rms_px') if k in grid}


def stable_archive_window(camera, start, reg, surveyed):
    """First 14 consecutive decodable, registered frames stable across the board."""
    samples = []
    first_t = camera.frames[start]['read_end_s']
    for idx in range(start, max(camera.frames) + 1):
        t = camera.frames[idx]['read_end_s']
        if t - first_t > 12:
            break
        rgb = camera.image(idx, 1920, 1080)
        if rgb is None:
            samples.clear()
            continue
        try:
            fit = reg.measure(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            displacement(surveyed, fit, 'd4')
        except ValueError:
            samples.clear()
            continue
        samples.append(dict(fit, frame=idx, frame_time_s=t))
        samples = samples[-14:]
        if len(samples) == 14:
            left, right = median_fit(samples[:7]), median_fit(samples[7:])
            try:
                changes = [displacement(left, right, square) for square in ('a1','a8','h1','h8')]
            except ValueError:
                continue
            if all(np.linalg.norm(shift) <= .001 and abs(yaw) <= np.deg2rad(.4) for shift, yaw in changes):
                return samples
    raise ValueError('No stable 14-frame baseline in the 12-second archived window')


def audit(owner, observations, line, overlay=None, stable_window=False, game_yaw=False):
    cv2.setNumThreads(1)
    reg = Registration()
    surveyed = reg.reference('e4_return')
    loc1, loc2 = [GridLocator(None, c) for c in json.loads((VISION / 'camera_mapping.example.json').read_text())['cameras']]
    target = json.loads(Path('robot_calibration/configs/board_target.json').read_text())
    cell = {m['id']: chess.parse_square(m['cell']) for m in target['markers']}
    states = [('archive', None), *positions(line)]
    pickup_squares = sorted({chess.square_name(n.move.from_square) for n in line.mainline() if n.parent.board().turn})
    vertices = {}
    for kind in set(p.piece_type for _, board in states if board for p in board.piece_map().values()):
        path = Path('runs/manipulation/blender-collision-thin-wrap') / (chess.piece_name(kind) + '.npz')
        with np.load(path) as asset:
            xyz = np.float64(asset['v']).copy()
        xyz[:, 2] -= xyz[:, 2].min()
        if not game_yaw or kind == chess.KNIGHT:
            xyz[:, :2] = xyz[:, [1, 0]] * [-1, 1]
        vertices[kind] = xyz[ConvexHull(xyz).vertices]
    cams = {name: Camera(owner / name, 0) for name in ('fixed', 'wrist')}
    samples = json.loads(observations.read_text())['observations']
    if len(samples) != 14 or len({s['frame'] for s in samples}) != 14:
        raise ValueError('Need 14 distinct archived registration frames')
    if stable_window:
        samples = stable_archive_window(cams['fixed'], samples[0]['frame'], reg, surveyed)
    rows = []
    shifts = {}
    hidden_by_piece = {}
    try:
        for sample in samples:
            idx, t = sample['frame'], sample['frame_time_s']
            if abs(cams['fixed'].frames[idx]['read_end_s'] - t) > 1e-6:
                raise ValueError('Fixed camera frame timestamp disagrees with the registration')
            w = cams['wrist'].before(t)
            if not w or t - w['read_end_s'] > .35:
                raise ValueError('No paired wrist frame within the voting skew limit')
            fixed = cams['fixed'].image(idx, 1920, 1080)
            wrist = cams['wrist'].image(w['frame'], 1280, 720)
            if fixed is None or wrist is None:
                raise ValueError(f'Undecodable camera pair at fixed frame {idx}')
            fixed, wrist = [cv2.cvtColor(im, cv2.COLOR_RGB2BGR) for im in (fixed, wrist)]
            if idx == samples[0]['frame']:
                opening = line.board()
                if overlay is not None:
                    opening_overlay(overlay, fixed, opening, sample, vertices, reg)
                _, original, _ = reg.detector.detectMarkers(fixed)
                for sq, piece in opening.piece_map().items():
                    one = chess.Board.empty()
                    one.set_piece_at(sq, piece)
                    model = pieces_in_image(one, sample, vertices, reg, fixed)
                    _, ids, _ = reg.detector.detectMarkers(model)
                    remaining = set(ids.ravel()) if ids is not None else set()
                    hidden_by_piece[chess.square_name(sq)] = sorted(map(int, set(original.ravel()) - remaining))
            for name, board in states:
                hidden = [i for i, sq in cell.items() if board and board.piece_at(sq)]
                f = fixed if board is None else pieces_in_image(board, sample, vertices, reg, fixed)
                c1 = wrist if board is None else cover_markers(wrist, reg.detector, hidden)
                c2 = cv2.rotate(cv2.resize(f, (1280, 720), interpolation=cv2.INTER_AREA), cv2.ROTATE_90_COUNTERCLOCKWISE)
                row = dict(stage=name, fixed=idx, wrist=w['frame'], skew_ms=round(1000*(t-w['read_end_s']), 1),
                           occupied_marker_ids=hidden, wrist_grid=compact_grid(loc1, c1), fixed_grid=compact_grid(loc2, c2))
                try:
                    fit = reg.measure(f)
                    displacement(surveyed, fit, 'd4')
                    row['arm_ids'] = fit['ids']
                    shifts.setdefault(name, []).append(fit)
                except ValueError as exc:
                    row['arm_failure'] = str(exc)
                rows.append(row)
    finally:
        for cam in cams.values():
            cam.close()
    stages = {}
    for name, board in states:
        group = [r for r in rows if r['stage'] == name]
        fits = shifts.get(name, [])
        stats = dict(occupied_ids=group[0]['occupied_marker_ids'], registration_frames=len(fits))
        if len(fits) == 14:
            for square in pickup_squares:
                shift, yaw = displacement(median_fit(fits[:7]), median_fit(fits[7:]), square)
                stats.setdefault('stable_at', {})[square] = bool(np.linalg.norm(shift) <= .001 and abs(yaw) <= np.deg2rad(.4))
        for key in ('wrist_grid','fixed_grid'):
            grids = [r[key] for r in group]
            stats[key] = dict(valid=sum(g['valid'] for g in grids),
                              marker_counts=sorted({len(g['marker_ids']) for g in grids}))
        stages[name] = stats
    return dict(owner=str(owner), registration=str(observations), frames=len(samples), window_source=('re-estimated from consecutive archived exposures' if stable_window else 'archived registration samples'), first_frame_lost_ids_by_piece=hidden_by_piece, stages=stages, rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('owner', type=Path, help='Turn directory containing fixed/ and wrist/ recordings')
    parser.add_argument('registration', type=Path, help='Registration with frame IDs from those recordings')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pgn', type=Path, default=PGN)
    parser.add_argument('--stable-window', action='store_true', help='Use the first stable 14 consecutive fixed exposures starting at the archived registration')
    parser.add_argument('--game-yaw', action='store_true', help='Model knights at +90 degrees and other centered pieces at zero degrees')
    parser.add_argument('--overlay', type=Path, help='Save the first matched fixed frame and the modeled opening side by side')
    args = parser.parse_args()
    result = audit(args.owner, args.registration, read_line(args.pgn), args.overlay, args.stable_window, args.game_yaw)
    result['piece_yaw_deg'] = {'knights': 90, 'other_pieces': 0 if args.game_yaw else 90}
    with args.output.open('x') as out:
        json.dump(result, out, indent=2)
        out.write('\n')
    print(json.dumps(result['stages'], indent=2))
