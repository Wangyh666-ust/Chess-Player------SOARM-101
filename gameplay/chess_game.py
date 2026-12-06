"""Play White using the existing dual-camera vote, Stockfish and square-transfer controller."""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path
import shutil
import threading
import time

import chess
import chess.engine

from recognition.vision_eval.board_confirmation import live_capture_budget as vision
from manipulation.controller.pick_and_place import BENCH, SESSION, PreflightRejected, move_trial, run_trial

BUNDLED_ENGINE = Path('.local-blender/stockfish/stockfish-linux-x86-64-universal')


class UnresolvedSquare(ValueError):
    """The five-window vote has no settled label for a square."""


def piece_map(snapshot):
    labels = snapshot.get('local') if isinstance(snapshot, dict) else None
    if not isinstance(labels, dict) or labels.keys() != set(vision.SQUARES):
        raise ValueError('Recognition must return all 64 squares')
    pieces = {}
    for square, label in labels.items():
        if label == 'empty':
            continue
        if label == 'unsure':
            raise UnresolvedSquare(f'Unresolved recognition at {square}')
        if label not in vision.LABELS:
            raise ValueError(f'Unresolved recognition at {square}: {label}')
        pieces[chess.parse_square(square)] = chess.Piece.from_symbol(
            label[1] if label[0] == 'w' else label[1].lower())
    return pieces


def initial_board(pieces, fen):
    if fen:
        board = chess.Board(fen)
        if board.piece_map() != pieces:
            raise ValueError('The supplied game FEN and observed pieces disagree')
    else:
        board = chess.Board()
        if board.piece_map() != pieces:
            board = chess.Board.empty()
            board.set_piece_map(pieces)
    if not board.is_valid():
        raise ValueError(f'Recognition does not describe a legal starting position: {board.fen()}')
    return board


def legal_reply(board, pieces):
    matches = []
    for move in board.legal_moves:
        board.push(move)
        try:
            if board.piece_map() == pieces:
                matches.append(move)
        finally:
            board.pop()
    return matches[0] if len(matches) == 1 else None


async def engine_move(executable, board, candidates):
    # The same event loop owns the UCI pipes for their entire lifetime.
    transport, engine = await chess.engine.popen_uci(executable)
    try:
        result = await engine.play(board, chess.engine.Limit(depth=12, time=1), root_moves=candidates)
        return result.move
    finally:
        transport.close()
        await engine.returncode


def stockfish_move(executable, board, candidates):
    return asyncio.run(asyncio.wait_for(engine_move(executable, board, candidates), timeout=15))


class Game:
    screen_before_pickup = False

    def __init__(self, observe, engine, output):
        self.observe = observe
        self.engine = engine
        self.output = output
        self.board = None
        self.pending = None
        self.pickup_pieces = None
        self.turn_count = 0
        self.rejected = set()

    def observed_pieces(self, cancel=None):
        waiting = False
        while cancel is None or not cancel.is_set():
            try:
                vote = self.observe() if cancel is None else self.observe(cancel)
                return piece_map(vote)
            except (UnresolvedSquare, vision.IncompleteVote) as exc:
                if not waiting:
                    print(f'{exc}. Waiting for another board vote.', flush=True)
                    waiting = True
        raise InterruptedError('Game stopped during board observation')

    def choose(self, cancel=None):
        board = self.board
        if board.is_game_over():
            print(f'Game finished: {board.result()}', flush=True)
            return None
        if board.turn != chess.WHITE:
            raise ValueError('Waiting for a legal Black reply before choosing a White move')
        candidates = [m for m in board.legal_moves if not board.is_castling(m) and not m.promotion and m not in self.rejected]
        if not candidates:
            if self.rejected:
                raise ValueError('Every eligible move was rejected by preflight for this position')
            raise ValueError('White has no legal move supported by the selected transfer profiles')
        while True:
            if cancel is not None and cancel.is_set():
                raise InterruptedError('Game stopped while waiting for Stockfish')
            try:
                move = self.engine(board, candidates)
                break
            except TimeoutError:
                print('Waiting for Stockfish. Retrying the same position.', flush=True)
        if move not in candidates:
            raise ValueError('Stockfish returned no executable move')
        source, destination = chess.square_name(move.from_square), chess.square_name(move.to_square)
        verb = 'Screening' if self.screen_before_pickup else 'White plays'
        print(f'{verb} {board.san(move)} ({move.uci()})', flush=True)
        # Keep the legal board intact until the camera verifies the transfer.
        pieces = board.piece_map()
        capture_square = move.to_square - 8 if board.is_en_passant(move) else move.to_square
        pieces.pop(capture_square, None)
        position = {chess.square_name(s): p.symbol() for s, p in pieces.items()}
        yaw = 90 if position[source] == 'N' else 0
        trial = move_trial(source, destination, position, yaw, (0, 0))
        self.pickup_pieces = pieces
        self.pending = move
        if not self.rejected:
            self.turn_count += 1
        if not self.screen_before_pickup:
            self.confirm_capture(cancel)
        return trial, position

    def confirm_capture(self, cancel=None):
        removed = self.board.piece_map().keys() - self.pickup_pieces.keys()
        if removed:
            square, = removed
            name = chess.piece_name(self.board.piece_type_at(square))
            source = chess.square_name(self.pending.from_square)
            print(f'Remove the black {name} from {chess.square_name(square)} and clear your hand. '
                  f'Leave the white piece on {source}.', flush=True)
            self.wait_for_pieces(self.pickup_pieces, 'Waiting for the captured piece to be removed.', cancel)

    def first(self, fen):
        self.board = initial_board(self.observed_pieces(), fen)
        if self.board.turn == chess.BLACK and not self.board.is_game_over():
            self.wait_for_black()
        return self.choose()

    def wait_for_black(self, cancel=None):
        print('Waiting for Black to move.', flush=True)
        while True:
            observed = self.observed_pieces(cancel)
            if observed == self.board.piece_map():
                continue
            reply = legal_reply(self.board, observed)
            if reply is None:
                # A player can still be holding a piece during a voting window.
                # Keep the arm in its withdrawal hold until a complete legal reply appears.
                print('Waiting for the board to show a completed legal Black move.', flush=True)
                continue
            print(f'Black played {self.board.san(reply)}', flush=True)
            self.board.push(reply)
            return

    def turn_dir(self):
        return self.output / f'turn-{self.turn_count:03d}-{self.pending.uci()}'

    def record_choice(self, trial):
        with (self.output / 'moves.jsonl').open('a') as log:
            print(json.dumps(dict(event='selected', fen=self.board.fen(), move=self.pending.uci(), trial=trial)), file=log)

    def verify_before_start(self, poll):
        self.while_holding(lambda cancel: self.wait_for_pieces(
            self.pickup_pieces, 'Restore the screened board before the arm moves.', cancel), poll)

    def wait_for_pieces(self, expected, message, cancel=None):
        warned = False
        while True:
            observed = self.observed_pieces(cancel)
            if cancel is not None and cancel.is_set():
                raise InterruptedError('Game stopped during board observation')
            if observed == expected:
                return
            if not warned:
                print(message, flush=True)
                warned = True

    @staticmethod
    def while_holding(work, poll):
        # The worker may query HTTP/Stockfish or read camera frames. Only poll owns the arm.
        cancel = threading.Event()
        pool = ThreadPoolExecutor(max_workers=1)
        result = pool.submit(work, cancel)
        try:
            while not result.done():
                poll()
            return result.result()
        finally:
            cancel.set()
            pool.shutdown(wait=False, cancel_futures=True)

    def following(self, cancel):
        # Commit only after seeing the expected board. A fast Black reply can be
        # recognized in the same snapshot. A mismatch never repeats the arm command.
        expected = self.board.copy()
        expected.push(self.pending)
        warned = False
        while True:
            observed = self.observed_pieces(cancel)
            if cancel.is_set():
                raise InterruptedError('Game stopped during board observation')
            if observed == expected.piece_map():
                break
            reply = legal_reply(expected, observed) if not expected.is_game_over() else None
            if reply is not None:
                print(f'Black played {expected.san(reply)}', flush=True)
                expected.push(reply)
                break
            if not warned:
                print(f'Waiting for the board to confirm {self.pending.uci()}. Check where the piece landed.', flush=True)
                warned = True
        self.board = expected
        with (self.output / 'moves.jsonl').open('a') as log:
            print(json.dumps(dict(event='observed', move=self.pending.uci(), fen=self.board.fen())), file=log)
        if self.board.turn == chess.BLACK and not self.board.is_game_over():
            self.wait_for_black(cancel)
        selected = self.choose(cancel)
        if selected is None or cancel.is_set():
            return None
        trial, _ = selected
        self.record_choice(trial)
        return trial


class StockfishGame(Game):
    screen_before_pickup = True

    def screen_candidates(self, trial, screen, poll):
        """Try another legal root only on a move-specific, pre-motion rejection."""
        while True:
            try:
                result = screen(trial)
            except PreflightRejected as exc:
                self.rejected.add(self.pending)
                with (self.output / 'moves.jsonl').open('a') as log:
                    print(json.dumps(dict(event='preflight_rejected', fen=self.board.fen(),
                                          move=self.pending.uci(), reason=str(exc))), file=log)
                print(f'{self.pending.uci()} blocked before pickup: {exc}. Trying another move.', flush=True)
                trial, _ = self.while_holding(self.choose, poll)
                self.record_choice(trial)
                continue
            self.rejected.clear()
            print(f'White plays {self.board.san(self.pending)} ({self.pending.uci()})', flush=True)
            if self.board.is_capture(self.pending):
                self.while_holding(self.confirm_capture, poll)
            return trial, result


def live_observer(url):
    def observe(cancel=None):
        def sleep(seconds):
            if cancel is None:
                time.sleep(seconds)
            elif cancel.wait(seconds):
                raise InterruptedError('Board observation cancelled')
        return vision.collect(url, None, window_count=vision.SNAPSHOT_WINDOWS, use_qwen=False, sleep=sleep)
    return observe


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vision-url', default='http://127.0.0.1:8765')
    parser.add_argument('--fen', help='Full FEN for resuming a game; its pieces must match vision')
    parser.add_argument('--stockfish', default=shutil.which('stockfish') or str(BUNDLED_ENGINE.resolve()))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--snapshot', type=Path, help='Recognition result, or ordered results before and after capture removal, for replay')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--replay-from', type=Path, help='Screen one engine move from an archived arm pose')
    mode.add_argument('--execute', action='store_true', help='Start from the local terminal with the arm supported, path clear, power switch accessible and white knights centered facing rank 8')
    args = parser.parse_args(argv)
    try:
        if args.snapshot and (args.execute or args.fen and chess.Board(args.fen).turn == chess.BLACK):
            parser.error('A saved snapshot is for a single White-to-move replay')
        observe = live_observer(args.vision_url)
        if args.snapshot:
            saved = json.loads(args.snapshot.read_text())
            snapshots = iter(saved if isinstance(saved, list) else [saved])
            def observe(cancel=None):
                try:
                    return next(snapshots)
                except StopIteration:
                    raise ValueError('Replay needs another observed board to confirm capture removal') from None
        engine = partial(stockfish_move, args.stockfish)
        game = StockfishGame(observe, engine, args.output)
        selected = game.first(args.fen)
        if selected is None:
            return 0
        trial, _ = selected
        args.output.mkdir(parents=True, exist_ok=False)
        game.record_choice(trial)
        url = args.vision_url.rstrip('/')
        return run_trial(trial, session=SESSION, output=game.turn_dir(), replay_from=args.replay_from,
                         game=game, bench_knight_act=True,
                         **(BENCH | dict(wrist_camera=url+'/arm-frame/0.jpg', fixed_camera=url+'/arm-frame/1.jpg')))
    except (OSError, ValueError, RuntimeError, chess.engine.EngineError) as exc:
        parser.exit(2, f'{exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
