"""Screen a staged PGN offline, chaining modeled encoder endpoints across White moves."""
import argparse
import json
from pathlib import Path
import time

import chess

from final_demo.queen_sacrifice import read_line
from manipulation.controller.pick_and_place import SESSION, move_trial, screen_from_encoders
from robot_calibration.collection.collect_robot_calibration import read_limits
from robot_calibration.records import JOINTS, read_json


def screen(line, capture, output, session_path):
    pose = read_json(capture / 'pose.json')
    if pose['torque'] != dict.fromkeys(JOINTS, 0):
        raise ValueError('The starting archive must have six torque-off readings')
    session = read_json(session_path)
    profile = read_json(Path(session['profile']))
    registration = read_json(capture / 'registration.json')['observations']
    limits = read_limits(Path(session['limits']))
    board = line.board()
    encoders = pose['final']
    output.mkdir(parents=True, exist_ok=False)
    report = []
    for move in line.mainline_moves():
        if board.turn == chess.WHITE:
            if move.promotion or board.is_en_passant(move) or board.is_castling(move):
                raise ValueError(f'{move} requires more than the modeled square transfer')
            position = {chess.square_name(s): p.symbol() for s, p in board.piece_map().items()
                        if s != move.to_square}
            source, destination = chess.square_name(move.from_square), chess.square_name(move.to_square)
            yaw = 90 if position[source] == 'N' else 0
            trial = move_trial(source, destination, position, yaw, (0, 0))
            directory = output / move.uci()
            directory.mkdir()
            row = dict(move=move.uci(), start_fen=board.fen(), position=position,
                       yaw_deg=yaw, start=encoders, passed=False)
            try:
                screen_from_encoders(trial, encoders, registration, session['hardware'],
                                     profile, limits, directory, lambda: time.sleep(.02))
                encoders = read_json(directory / 'observe-end' / 'plan.json')['goals'][-1]
                row.update(end=encoders, passed=True)
            except (ValueError, RuntimeError) as error:
                row['reason'] = str(error)
            report.append(row)
            (output / 'screens.json').write_text(json.dumps(report, indent=2) + '\n')
            if not row['passed']:
                print(f"{move} blocked: {row['reason']}", flush=True)
                return 1
        board.push(move)
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pgn', type=Path)
    parser.add_argument('preflight', type=Path, help='Archived pose.json and registration.json directory')
    parser.add_argument('output', type=Path, help='New directory for plans and results')
    parser.add_argument('--session', type=Path, default=SESSION)
    args = parser.parse_args()
    raise SystemExit(screen(read_line(args.pgn), args.preflight, args.output, args.session))
