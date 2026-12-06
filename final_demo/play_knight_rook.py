"""Play the compact queen-sacrifice line using the supervised bench game controller."""
import argparse
from importlib import import_module
from pathlib import Path
import sys
import tempfile

import chess

from final_demo.queen_sacrifice import read_line
from gameplay.chess_game import StockfishGame, live_observer
from manipulation.controller.pick_and_place import BENCH, SESSION, run_trial


ROOT = Path(__file__).resolve().parent
LINE = ROOT / 'knight-rook-compact.pgn'


def board_checks(line):
    board = line.board()
    yield 'opening', 'Verify the compact starting position.', board.piece_map()
    for move in line.mainline_moves():
        source, dest = map(chess.square_name, (move.from_square, move.to_square))
        if board.turn == chess.BLACK:
            san = board.san(move)
            board.push(move)
            yield 'black-reply', f'Play Black’s {san} ({source} to {dest}).', board.piece_map()
            continue
        pickup = board.piece_map()
        if board.is_capture(move):
            captured = pickup.pop(move.to_square)
            yield 'capture-removal', f'Remove the black {chess.piece_name(captured.piece_type)} from {dest}.', pickup
        yield 'before-motion', f'Confirm the screened pickup position for {source} to {dest}.', pickup
        board.push(move)
        yield 'after-withdrawal', f'Confirm the white piece is upright on {dest} after withdrawal.', board.piece_map()


# Use the bench's operator Enter/stop handling while the controller polls the arm.
OperatorDemo = import_module('bench_sessions.01_reference_and_demo.run').OperatorDemo


class OperatorScriptedGame(OperatorDemo, StockfishGame):
    def __init__(self, engine, output, line):
        super().__init__(engine, output)
        self.board_checks = board_checks(line)


def play(vision_url, output, *, skip_board_recognition=False):
    line = read_line(LINE)
    moves = list(line.mainline_moves())

    def scripted_move(board, candidates):
        ply = len(board.move_stack)
        if board.move_stack != moves[:ply] or ply >= len(moves):
            raise ValueError(f'Observed game differs from the selected PGN: {board.fen()}')
        if moves[ply] not in candidates:
            raise ValueError(f'The scripted transfer {moves[ply]} is unavailable. Stopping the demo.')
        return moves[ply]

    print(f'Recordings: {output}', flush=True)
    print(f'Staged line: {line.board().variation_san(moves)}', flush=True)
    url = vision_url.rstrip('/')
    if skip_board_recognition:
        print('Verify the displayed pieces by eye at every board prompt.', flush=True)
        game = OperatorScriptedGame(scripted_move, output, line)
    else:
        game = StockfishGame(live_observer(url), scripted_move, output)
    trial, _ = game.first(line.board().fen())
    game.record_choice(trial)
    code = run_trial(trial, session=SESSION, output=game.turn_dir(), replay_from=None,
                     game=game, bench_knight_act=True,
                     **(BENCH | dict(wrist_camera=url + '/arm-frame/0.jpg',
                                     fixed_camera=url + '/arm-frame/1.jpg')))
    if code:
        return code
    if game.board.move_stack != moves or not game.board.is_checkmate():
        raise ValueError('The session ended before the scripted checkmate was confirmed.')
    print('Checkmate confirmed.', flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true', required=True,
                        help='Start the supervised physical test from the local bench terminal')
    parser.add_argument('--vision-url', default='http://127.0.0.1:8765')
    parser.add_argument('--skip-board-recognition', action='store_true',
                        help='Confirm piece positions by eye. Live camera registration and transfer checks still run.')
    args = parser.parse_args()
    if not sys.stdin.isatty():
        parser.error('Use the local bench terminal for the readiness and recovery prompts.')
    runs = ROOT / 'runs'
    runs.mkdir(exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix='knight-rook-bench-', dir=runs))
    try:
        return play(args.vision_url, output, skip_board_recognition=args.skip_board_recognition)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f'{exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
