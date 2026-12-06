"""Run one Session 1 setup from the repository root."""
import argparse
import json
from pathlib import Path
import sys
import subprocess
import tempfile
from threading import Event
import time

import chess
from gameplay import chess_game as game
from manipulation.controller import pick_and_place as transfer
from manipulation.controller.supervised_transfer import JOGGER_HANDOFF
from robot_calibration.records import read_json, write_json

CAL = Path('runs/robot-calibration')
FEN = '1q5k/8/2N5/8/K2r4/8/8/8 w - - 0 1'
LINE = ['c6d4', 'b8b5', 'd4b5']
KNIGHT = chess.Piece.from_symbol('N')


class Reference(game.Game):
    """Use the same before-start check and withdrawal hold for a lone knight."""

    def first(self, fen=None, *, released=False, operator_confirmed_start=False):
        square = chess.B5 if released else chess.D4
        self.pickup_pieces = {square: KNIGHT}
        self.operator_confirmed_start = operator_confirmed_start
        if operator_confirmed_start:
            write_json(self.output / 'operator-start.json',
                       dict(source='local_operator', pieces={'d4': 'N'}, yaw_deg=90))
            print('Starting board confirmed by the operator. Keep the board still through preflight.', flush=True)
        else:
            self.wait_for_pieces(self.pickup_pieces, f'Waiting for the lone white knight on {chess.square_name(square)}.')
        self.pending = chess.Move.from_uci('d4b5')
        self.turn_count = 1
        self.settled = False
        position = {'d4': 'N'}
        return transfer.move_trial('d4', 'b5', position, 90, (0, 0)), position

    def verify_before_start(self, poll):
        if self.operator_confirmed_start:
            poll()
        else:
            super().verify_before_start(poll)

    def following(self, cancel):
        self.wait_for_pieces({chess.B5: KNIGHT}, 'Waiting for the lone white knight on b5 after withdrawal.', cancel)
        self.settled = True


def demo_board_checks():
    board = chess.Board(FEN)
    yield 'opening', 'Confirm all five starting pieces.', board.piece_map()
    for white, black in ((LINE[0], LINE[1]), (LINE[2], None)):
        move = chess.Move.from_uci(white)
        destination = chess.square_name(move.to_square)
        pickup = board.piece_map()
        captured = pickup.pop(move.to_square)
        removal = f'Confirm only the black {chess.piece_name(captured.piece_type)} was removed from {destination}.'
        yield 'capture-removal', removal, pickup
        yield 'before-motion', 'Confirm this board is still in place after route screening.', pickup
        board.push(move)
        yield 'after-withdrawal', f'Confirm the knight stayed upright on {destination} after withdrawal.', board.piece_map()
        if black is not None:
            board.push_uci(black)
            yield 'black-reply', 'Move the black queen from b8 to b5, then confirm the board.', board.piece_map()


class OperatorDemo(game.Game):
    """Run the staged line with explicit local observations at each checkpoint."""

    def __init__(self, engine, output):
        super().__init__(None, engine, output)
        self.board_checks = demo_board_checks()
        self.confirmation = None

    def observed_pieces(self, cancel=None):
        check = next(self.board_checks, None)
        if check is None:
            raise ValueError('The demo requested an unexpected board confirmation')
        stage, instructions, pieces = check
        position = {chess.square_name(square): piece.symbol() for square, piece in sorted(pieces.items())}
        squares = ' '.join(f'{piece}@{square}' for square, piece in position.items())
        prompt = f'{instructions} Expected board: {squares}. Clear your hands, then press Enter to confirm.'
        if cancel is None:
            try:
                reply = input(f'{prompt} Type S and Enter to stop.\n')
            except (EOFError, KeyboardInterrupt) as exc:
                raise InterruptedError('Operator ended the demo during board confirmation') from exc
            if reply:
                raise InterruptedError('Operator ended the demo during board confirmation')
        else:
            confirmed = Event()
            print(f'{prompt} S stops.', flush=True)
            self.confirmation = confirmed
            try:
                while not cancel.is_set() and not confirmed.wait(.1):
                    pass
                if cancel.is_set():
                    raise InterruptedError('Demo stopped during board confirmation')
            finally:
                self.confirmation = None
        with (self.output / 'operator-boards.jsonl').open('a') as log:
            print(json.dumps(dict(monotonic=time.monotonic(), source='local_operator',
                                  stage=stage, pieces=position)), file=log)
        return pieces

    def while_holding(self, work, poll):
        def poll_confirmation():
            pending = self.confirmation
            if pending is None:
                return poll()
            actual, event = poll(prompt=True)
            if event == 'next' and pending is self.confirmation:
                pending.set()
            return actual, event

        return super().while_holding(work, poll_confirmation)


def withdrawal_restart(directory, trial):
    request = read_json(directory / 'withdraw/request.json')
    if request['phase'] != 'withdraw' or request['trial'] != trial:
        raise ValueError('The recording must be the same lone-knight d4 to b5 transfer')
    with (directory / 'samples.jsonl').open() as stream:
        if not any(row.get('phase') == 'open' and row.get('event') == 'automatic_phase_complete'
                   for row in map(json.loads, stream)):
            raise ValueError('Missing recorded release completion')
    return dict(clamped_at=request['clamped_at'], before_open=request['before_open'],
                clamp_registration=request.get('clamp_registration', request['registration']),
                release_registration=request['registration'], calibration=request['calibration'],
                opening_window=read_json(directory / 'open/plan.json')['opening_window'])


def staged_engine(board, candidates):
    history = [move.uci() for move in board.move_stack]
    if history not in ([], LINE[:2]):
        raise ValueError(f'Staged line diverged before White selection: {history}')
    knights = [move for move in candidates if board.piece_type_at(move.from_square) == chess.KNIGHT]
    move = game.stockfish_move(str(game.BUNDLED_ENGINE.resolve()), board, knights)
    if move is None or move.uci() != LINE[len(history)]:
        raise ValueError(f'Stockfish chose {move}; expected {LINE[len(history)]}')
    return move


def run(args, output):
    reference = args.part == 'reference'
    if getattr(args, 'operator_confirmed_demo', False):
        session = OperatorDemo(staged_engine, output)
    else:
        if args.replay:
            from . import replay
            observe = replay.observer(args.part)
        else:
            observe = game.live_observer(args.vision_url)

        def recorded_vote(cancel=None):
            vote = observe(cancel)
            with (output / 'votes.jsonl').open('a') as log:
                print(json.dumps(dict(monotonic=time.monotonic(), local=vote['local'],
                                      windows=vote['windows'])), file=log)
            return vote

        session = (Reference if reference else game.Game)(recorded_vote, staged_engine, output)
    resume = getattr(args, 'withdraw_from', None)
    if reference:
        trial, position = session.first(released=bool(resume),
                                        operator_confirmed_start=getattr(args, 'operator_confirmed_start', False))
    else:
        trial, position = session.first(FEN)
    restart = withdrawal_restart(resume, trial) if resume else None
    if not reference:
        session.record_choice(trial)
    if args.replay:
        replay.screen(session, trial, position, reference)
    else:
        url = args.vision_url.rstrip('/')
        cameras = transfer.BENCH | dict(wrist_camera=url + '/arm-frame/0.jpg',
                                        fixed_camera=url + '/arm-frame/1.jpg')
        code = transfer.run_move(trial['source'], trial['destination'], position=position,
                                 yaw_deg=trial['yaw_deg'], offset_mm=trial['offset_mm'],
                                 session=transfer.SESSION, output=session.turn_dir(), replay_from=None,
                                 game=session, bench_knight_act=True, **(dict(withdrawal_restart=restart) if restart else {}), **cameras)
        if code:
            return code, 'jogger handoff' if code == JOGGER_HANDOFF else 'controller stopped'
    if reference:
        if not session.settled:
            raise ValueError('Missing settled-board confirmation')
        return 0, 'White knight alone on b5 after withdrawal'
    if ([move.uci() for move in session.board.move_stack] != LINE
            or not session.board.is_insufficient_material() or session.board.result() != '1/2-1/2'):
        raise ValueError(f'Staged draw unconfirmed: {session.board.fen()}')
    return 0, f'1/2-1/2 by insufficient material, {session.board.fen()}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('part', choices=('reference', 'demo'))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--replay', action='store_true', help='Use archived inputs and fixture votes, device-free')
    mode.add_argument('--execute', action='store_true', help='Local operator authorizes this powered setup')
    parser.add_argument('--vision-url', default='http://127.0.0.1:8765')
    parser.add_argument('--withdraw-from', type=Path, metavar='PRIOR_TURN',
                        help='Retry only withdrawal from a recorded physical release on b5')
    parser.add_argument('--operator-confirmed-start', action='store_true',
                        help='Attest that the only piece is a white knight centered on d4 facing rank 8')
    parser.add_argument('--operator-confirmed-demo', action='store_true',
                        help='Use local operator confirmations for every staged-demo board observation')
    args = parser.parse_args()
    if args.withdraw_from and (not args.execute or args.part != 'reference'):
        parser.error('--withdraw-from requires reference --execute')
    if args.operator_confirmed_start and (not args.execute or args.part != 'reference' or args.withdraw_from):
        parser.error('--operator-confirmed-start requires a full reference --execute')
    if args.operator_confirmed_demo and (not args.execute or args.part != 'demo'):
        parser.error('--operator-confirmed-demo requires demo --execute')
    if args.execute and not sys.stdin.isatty():
        parser.error('--execute requires the local operator terminal')
    mode_name = 'offline-replay' if args.replay else ('withdraw-bench' if args.withdraw_from else 'bench')
    output = Path(tempfile.mkdtemp(dir=CAL, prefix=f'session1-{args.part}-{mode_name}-'))
    print(f'Run directory: {output}', flush=True)
    try:
        code, detail = run(args, output)
    except (OSError, RuntimeError, ValueError, chess.engine.EngineError, subprocess.CalledProcessError) as exc:
        code, detail = 2, str(exc)
    result = dict(part=args.part, mode=mode_name, exit_code=code, detail=detail)
    if args.withdraw_from:
        result['withdraw_from'] = str(args.withdraw_from)
    write_json(output / 'result.json', result)
    print(f'{mode_name}: {detail}', flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
