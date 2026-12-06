"""Device-free inputs for the same Session 1 game and board checks."""
import runpy
import subprocess
import sys
import threading
import time
from pathlib import Path

import chess
from manipulation.controller import pick_and_place as transfer
from robot_calibration.records import read_json

ARCHIVE = Path('runs/manipulation/whole-game-replay-04')
CAL = Path('runs/robot-calibration')


def observer(part):
    # Reuse the archived camera cadence and production five-window vote collector.
    windows = runpy.run_path(str(ARCHIVE / 'replay.py'))['Windows']()
    if part == 'reference':
        start = chess.Board.empty()
        start.set_piece_at(chess.D4, chess.Piece.from_symbol('N'))
        end = start.copy()
        end.push(chess.Move.from_uci('d4b5'))
        boards = [start, start, end]
    else:
        fixture = read_json(ARCHIVE / 'capture-line-a4/result.json')
        board = chess.Board(fixture['fen'])
        boards = [board.copy()]
        for index, move in enumerate(fixture['confirmed_moves']):
            cleared = board.copy()
            cleared.remove_piece_at(chess.parse_square(fixture['captures'][index]))
            boards.extend([cleared, cleared])  # removal, then pre-dispatch check
            board.push_uci(move)
            boards.append(board.copy())
            if index < len(fixture['black_moves']):
                board.push_uci(fixture['black_moves'][index])
                boards.append(board.copy())
    sequence = iter(boards)

    def observe(cancel=None):
        board = next(sequence, None)
        if board is None:
            raise ValueError('Offline board sequence exhausted')
        return windows.observe(board)

    return observe


def screen(session, trial, position, reference):
    if reference:
        transfer.run_move('d4', 'b5', position=position, yaw_deg=90, offset_mm=(0, 0),
                          output=session.turn_dir(), replay_from=CAL / 'd4-b5-passive-r55',
                          session=transfer.SESSION)
        with (session.output / 'r37-withdrawal.log').open('x') as log:
            subprocess.run([sys.executable, '-m', 'manipulation.controller.tests.replay_upward_withdrawal',
                            str(CAL / 'b5-placement-powered-r37')],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        session.verify_before_start(lambda: None)
        session.following(threading.Event())
        return

    groups = read_json(ARCHIVE / 'camera-trace.json')['groups']
    start = groups[0][0]['ticks']
    reviewed = read_json(transfer.SESSION)
    from robot_calibration.collection.collect_robot_calibration import read_limits
    for group in groups:
        directory = session.turn_dir()
        directory.mkdir()
        registration = [row for row in group if 'q' in row][:14]
        transfer.screen_from_encoders(trial, start, registration, reviewed['hardware'],
                                      read_json(Path(reviewed['profile'])), read_limits(Path(reviewed['limits'])),
                                      directory, lambda: time.sleep(.02))
        session.verify_before_start(lambda: None)
        start = read_json(directory / 'observe-end/plan.json')['goals'][-1]
        trial = session.following(threading.Event())
        if trial is None:
            return
    raise ValueError('Offline registration sequence exhausted')
