"""Rehearse the chosen PGN through the game runner or screen its independent transfers."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import threading
from time import monotonic

import chess
import chess.pgn

from gameplay.chess_game import Game, live_observer
from manipulation.controller.pick_and_place import BENCH, SESSION, move_trial, run_trial, write_transfer_sheet

PGN = Path(__file__).with_name('mixed-piece-options.pgn')


class DemoGame(Game):
    def choose(self, cancel=None):
        selected = super().choose(cancel)
        if selected is None:
            return None
        trial, position = selected
        # These PGN setups were screened with centered pieces facing rank 8.
        return move_trial(trial['source'], trial['destination'], position, 90, (0, 0)), position


def read_line(path):
    with path.open() as stream:
        game = chess.pgn.read_game(stream)
    if game is None or game.errors or not game.board().is_valid():
        raise ValueError(f'Invalid first game in {path}')
    return game


def positions(game):
    """Physical checkpoints, including the operator removing each White capture."""
    board = game.board()
    yield 'opening', board.copy()
    for move in game.mainline_moves():
        if board.turn and board.is_capture(move):
            cleared = board.copy()
            cleared.remove_piece_at(move.to_square)
            yield f'clear {chess.square_name(move.to_square)} for {move}', cleared
        board.push(move)
        yield f'after {move}', board.copy()


def snapshot(board):
    labels = dict.fromkeys(chess.SQUARE_NAMES, 'empty')
    for square, piece in board.piece_map().items():
        labels[chess.square_name(square)] = ('w' if piece.color else 'b') + piece.symbol().upper()
    return {'local': labels}


def select_turn(line, turn):
    board = line.board()
    for move in line.mainline_moves():
        if board.turn == chess.WHITE:
            turn -= 1
            if turn == 0:
                single = chess.pgn.Game()
                single.headers['Event'] = line.headers['Event']
                single.setup(board)
                single.add_main_variation(move)
                return single
        board.push(move)
    raise ValueError('White turn is outside the PGN')


def check_setup(line, turn, url, output):
    """Check all square labels and the real 14-frame arm registration with cameras only."""
    from manipulation.controller.pickup_trial import VideoRecorder
    from robot_calibration.collection.start_registration import capture_registration
    single = select_turn(line, turn)
    board = single.board()
    move = next(iter(single.mainline_moves()))
    board.remove_piece_at(move.to_square)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(move=move.uci(), mismatches=None, registration=False)
    try:
        vote = live_observer(url)()
        (output / 'vote.json').write_text(json.dumps(vote, indent=2) + '\n')
        report['mismatches'] = {s: [label, vote['local'].get(s)]
                                for s, label in snapshot(board)['local'].items() if vote['local'].get(s) != label}
    except (RuntimeError, ValueError, OSError) as exc:
        report['vote_error'] = str(exc)
    fixed = output / 'fixed'
    fixed.mkdir()
    video = VideoRecorder(url.rstrip('/') + '/arm-frame/1.jpg', 15, (1920, 1080))
    try:
        video.start(fixed, monotonic())
        capture_registration(video, [], output, square=chess.square_name(move.from_square))
        report['registration'] = True
    except (RuntimeError, ValueError, OSError) as exc:
        report['registration_error'] = str(exc)
    finally:
        try:
            video.close()
        except RuntimeError as exc:
            report.update(registration=False, registration_error=str(exc))
    print(json.dumps(report, indent=2))
    (output / 'setup.json').write_text(json.dumps(report, indent=2) + '\n')
    return int(report['mismatches'] != {} or not report['registration'])


def supervised_turn(trial, turn, total, directory, url):
    """Use the existing operator-confirmed generic transfer path, one fresh preflight per turn."""
    sheet = directory.with_suffix('.csv')
    write_transfer_sheet(sheet, trial | dict(order=turn, game_total=total))
    command = [sys.executable, '-m', 'manipulation.controller.visual_controller', '--backend', 'lerobot',
               '--console-transfer', '--record-transfer-trial', str(sheet), str(turn),
               '--capture-automatic-preflight', '--automatic-transfer', str(directory / 'preflight'),
               '--session', str(SESSION), '--output', str(directory)]
    bench = BENCH | dict(wrist_camera=url.rstrip('/')+'/arm-frame/0.jpg',
                         fixed_camera=url.rstrip('/')+'/arm-frame/1.jpg')
    for key, value in bench.items():
        command.extend(('--' + key.replace('_', '-'), str(value)))
    return subprocess.run(command).returncode


def run_line(line, output, *, capture=None, vision_url=None, supervise=False, only_turn=None):
    if (capture is None) == (vision_url is None):
        raise ValueError('Select an archived preflight or a vision service')
    moves = list(line.mainline_moves())
    if supervise and not vision_url:
        raise ValueError('Supervised transfers need real vision')
    if not moves or line.board().turn != chess.WHITE or len(moves) % 2 == 0:
        raise ValueError('The rehearsal line must begin and end with White')
    total = (len(moves) + 1) // 2
    if only_turn is not None:
        line = select_turn(line, only_turn)
        moves = list(line.mainline_moves())
    boards = iter(positions(line))
    def observe(cancel=None):
        return snapshot(next(boards)[1])

    def choose(board, candidates):
        ply = len(board.move_stack)
        if board.move_stack != moves[:ply]:
            raise ValueError('Observed Black reply differs from the selected PGN')
        if (ply >= len(moves) or moves[ply] not in candidates
                or board.piece_type_at(moves[ply].from_square) not in (chess.BISHOP, chess.QUEEN, chess.ROOK)):
            raise ValueError('The PGN requires an unsupported White transfer')
        return moves[ply]

    if capture is not None:
        for name in ('pose.json', 'registration.json'):
            if not (capture / name).is_file():
                raise ValueError(f'Missing archived preflight file {capture / name}')
    output.mkdir(parents=True, exist_ok=False)
    if vision_url:
        camera_vote = live_observer(vision_url)
        def observe(cancel=None):
            vote = camera_vote(cancel)
            with (output / 'votes.jsonl').open('a') as stream:
                print(json.dumps(dict(received_monotonic=monotonic(), vote=vote)), file=stream)
            return vote
    game = DemoGame(observe, choose, output)
    evidence = 'PGN-derived boards, independent archived-pose screens'
    if vision_url:
        evidence = 'live board votes, supervised transfer' if supervise else 'live board votes, operator moves pieces'
    log = dict(evidence=evidence, pgn=line.headers.get('Event'), capture=str(capture) if capture else None,
               opening=line.board().fen(), transfers=[])
    def save():
        (output / 'line.json').write_text(json.dumps(log, indent=2) + '\n')
    save()
    selected = game.first(line.board().fen())
    trial = selected[0] if selected else None
    if trial:
        game.record_choice(trial)
    while trial:
        turn = only_turn or game.turn_count
        directory = output / f"turn-{turn:03d}-{trial['notation']}"
        row = dict(move=trial['notation'], piece=trial['piece'], yaw_deg=trial['yaw_deg'],
                   offset_mm=trial['offset_mm'], pre_move_fen=game.board.fen(),
                   occupants={chess.square_name(s): p.symbol() for s, p in game.pickup_pieces.items()})
        log['transfers'].append(row)
        if capture is not None:
            try:
                run_trial(trial, output=directory, replay_from=capture, session=SESSION)
                row['screen'] = 'pass'
            except (ValueError, RuntimeError) as exc:
                row.update(screen='blocked', reason=str(exc))
                print(f"{row['move']} blocked: {exc}", flush=True)
        elif supervise:
            game.wait_for_pieces(game.pickup_pieces, 'Restore the expected pickup position.')
            save()
            row['controller_exit'] = supervised_turn(trial, turn, total, directory, vision_url)
            save()
            if row['controller_exit'] or (directory / 'completed-by-jogger').exists():
                print('Stopped at the supervised handoff. Inspect the turn recording.', flush=True)
                return row['controller_exit'] or 1
        else:
            print(f"Board rehearsal: move the white {trial['piece']} from {trial['source']} to {trial['destination']}.", flush=True)
        save()
        if only_turn is not None:
            landed = game.board.copy()
            landed.push(game.pending)
            game.wait_for_pieces(landed.piece_map(), 'Waiting for the completed White transfer.')
            game.board = landed
            with (output / 'moves.jsonl').open('a') as log_file:
                print(json.dumps(dict(event='observed', move=game.pending.uci(), fen=landed.fen())), file=log_file)
            break
        trial = game.following(threading.Event())
    if game.board.move_stack != moves:
        raise ValueError('Observed game ended outside the selected line')
    log.update(final_fen=game.board.fen(), checkmate=game.board.is_checkmate())
    save()
    return int(any(row.get('screen') == 'blocked' for row in log['transfers']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--replay-from', type=Path, help='Archived torque-off preflight, all four screens, no devices')
    mode.add_argument('--observe-line', metavar='VISION_URL', help='Read real votes for a hand-played rehearsal, no arm commands')
    mode.add_argument('--check-setup', metavar='VISION_URL', help='Camera-only pickup check. Clear the captured piece first on turns 2 and 4')
    mode.add_argument('--supervise-line', metavar='VISION_URL', help='Local operator only. Fresh board votes, passive screens and supervised controller for each White move')
    parser.add_argument('--turn', type=int, help='Run just this White turn, from its pre-move PGN position')
    parser.add_argument('--pgn', type=Path, default=PGN, help='Use the first game in this file')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        line = read_line(args.pgn)
        if args.check_setup:
            return check_setup(line, args.turn if args.turn is not None else 1, args.check_setup, args.output)
        return run_line(line, args.output, capture=args.replay_from, vision_url=args.observe_line or args.supervise_line,
                        supervise=bool(args.supervise_line), only_turn=args.turn)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(2, f'{exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
