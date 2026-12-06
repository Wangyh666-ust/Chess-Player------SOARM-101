"""Freeze legal single-transfer cases and game-level splits before planning.

Reuse the materialized expert's grasp templates. Generated positions come from
capture-biased legal random games, not a claim about human-game frequencies.
No physics, acceptance filtering or test-game execution happens here.
"""

import argparse
import copy
import random
from pathlib import Path

import chess

from robot_calibration.records import read_json, sha256, write_json

TEMPLATES_REL = Path('calibration/manipulation_20261109_v1/staged_continuous_3x10_20261110_v1/config')
DEFAULT_SQUARES = [f'{file}{rank}' for file in 'defg' for rank in '2345']


def select_position(seed, kind, squares, max_pieces=12):
    """Find one quiet legal transfer in a sparse independently generated game."""
    rng = random.Random(seed)
    squares = {chess.parse_square(square) for square in squares}

    if kind not in chess.PIECE_NAMES or not squares or not 4 <= max_pieces <= 32:
        raise ValueError('Provide a chess piece, nonempty square set and 4..32 pieces')

    for game in range(500):
        board = chess.Board()
        history = []

        for _ in range(500):
            if board.is_game_over():
                break

            legal = sorted(board.legal_moves, key=lambda move: move.uci())
            candidates = [move for move in legal
                          if move.from_square in squares and move.to_square in squares
                          and chess.piece_name(board.piece_type_at(move.from_square)) == kind
                          and not board.is_capture(move) and not board.is_castling(move)
                          and move.promotion is None
                          and chess.square_distance(move.from_square, move.to_square) <= 2]

            if 4 <= len(board.piece_map()) <= max_pieces and candidates:
                return board, rng.choice(candidates), dict(seed=seed, game_index=game, moves=history)

            captures = [move for move in legal if board.is_capture(move)]
            move = rng.choice(captures if captures and rng.random() < .65 else legal)
            board.push(move)
            history.append(move.uci())

    raise RuntimeError(f'No eligible position found for seed {seed}, piece {kind}')


def make_session(template, step_template, board, move, history):
    """Keep measured geometry and grasp catalogs; replace the legal board/task."""
    session = copy.deepcopy(template)
    group = f'legal_game_{history["seed"]}_{history["game_index"]}'
    pieces, keys, counts = [], {}, {}

    for square, piece in sorted(board.piece_map().items()):
        prefix = ('w' if piece.color else 'b') + piece.symbol().upper()
        counts[prefix] = counts.get(prefix, 0) + 1
        key = prefix if counts[prefix] == 1 else prefix + str(counts[prefix])
        keys[square] = key
        pieces.append(dict(key=key, type=chess.piece_name(piece.piece_type),
                           color=piece.color, square=chess.square_name(square)))

    step = copy.deepcopy(step_template)
    step.update(id=move.uci(), key=keys[move.from_square],
                source=chess.square_name(move.from_square), dest=chess.square_name(move.to_square))
    session.update(id=group, pieces=pieces, steps=[step], expected_steps=1)
    session['chess_generation'] = dict(**history, fen=board.fen(), selected_move=move.uci(),
                                      method='capture_biased_legal_random_game')
    validate_session(session)
    return session


def validate_session(session):
    """Replay the complete legal history and verify the exact piece map/task."""
    generation = session['chess_generation']
    board = chess.Board()

    for uci in generation['moves']:
        board.push_uci(uci)

    move = chess.Move.from_uci(generation['selected_move'])
    if board.fen() != generation['fen'] or not board.is_valid() or move not in board.legal_moves:
        raise ValueError('Recorded history, FEN and legal move disagree')

    if board.is_capture(move) or board.is_castling(move) or move.promotion:
        raise ValueError('Only quiet single-piece transfers are supported')

    actual = {p['square']: (p['type'], p['color']) for p in session['pieces']}
    expected = {chess.square_name(s): (chess.piece_name(p.piece_type), p.color)
                for s, p in board.piece_map().items()}
    step = session['steps'][0]
    target = next(p for p in session['pieces'] if p['key'] == step['key'])

    if (actual != expected or len(actual) != len(session['pieces'])
            or len({p['key'] for p in session['pieces']}) != len(session['pieces'])
            or len(session['steps']) != 1 or target['square'] != step['source']
            or target['type'] != step['type']
            or step['source'] + step['dest'] != move.uci()):
        raise ValueError('Simulator pieces/task differ from the legal position')


def prepare(workspace, template_path, output, counts, kinds, seed, squares, max_pieces=12,
            grasp_sessions=()):
    """Save immutable cases, split assignments, seeds and input hashes."""
    workspace, template_path, output = map(lambda p: Path(p).resolve(), (workspace, template_path, output))
    template = read_json(template_path)
    templates, dependencies = {}, [template_path, Path(template['base_query']), workspace / 'materialization.json']

    for path in sorted((workspace / TEMPLATES_REL).glob('random*.json')):
        dependencies.append(path)
        for step in read_json(path)['steps']:
            templates.setdefault(step['type'], step)

    # A new, separately reviewed grasp template need not modify the frozen runtime.
    for path in map(lambda p: Path(p).resolve(), grasp_sessions):
        dependencies.append(path)
        for step in read_json(path)['steps']:
            for key in ('catalog', 'ik_seed', 'reference'):
                value = Path(step[key])
                step[key] = str(value if value.is_absolute() else (path.parent / value).resolve())
            step['catalog_candidates'] = [str(Path(value) if Path(value).is_absolute()
                                               else (path.parent / value).resolve())
                                          for value in step.get('catalog_candidates', [step['catalog']])]
            templates[step['type']] = step

    if not kinds or any(kind not in templates for kind in kinds):
        raise ValueError(f'No expert template for requested piece. Available: {sorted(templates)}')

    for kind in kinds:
        step = templates[kind]
        dependencies.extend(Path(step[key]) for key in ('catalog', 'ik_seed', 'reference'))
        dependencies.extend(map(Path, step.get('catalog_candidates', [])))
    input_hashes = {str(path): sha256(path) for path in dependencies}

    if (set(counts) != {'train', 'validation', 'test'}
            or any(type(n) is not int or n < 0 for n in counts.values()) or not sum(counts.values())):
        raise ValueError('Provide nonnegative train/validation/test counts, with at least one case')

    output.mkdir(parents=True, exist_ok=False)
    (output / 'sessions').mkdir()
    records, seen = [], set()

    for split, count in counts.items():
        for index in range(count):
            kind = kinds[index % len(kinds)]
            board, move, history = select_position(seed + len(records), kind, squares, max_pieces)
            if board.board_fen() in seen:
                raise ValueError('Duplicate position; choose a different seed before collection')
            seen.add(board.board_fen())

            session = make_session(template, templates[kind], board, move, history)
            path = output / 'sessions' / f'{session["id"]}.json'
            write_json(path, session)
            records.append(dict(id=session['id'], split=split, piece=kind, move=move.uci(),
                                pieces=len(session['pieces']), fen=board.fen(),
                                session=str(path), session_sha256=sha256(path)))

    manifest = dict(schema_version=1, workspace=str(workspace), cases=records,
                    source_sha256=sha256(Path(__file__)),
                    inputs_sha256=input_hashes,
                    scope='Single quiet transfers; game-level splits frozen before planning. No captures, castling or promotions.')
    write_json(output / 'cases.json', manifest)
    return manifest


def main():
    """Generate a new plan without running the simulator or touching hardware."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--template', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=83001)
    parser.add_argument('--train', type=int, default=12)
    parser.add_argument('--validation', type=int, default=4)
    parser.add_argument('--test', type=int, default=4)
    parser.add_argument('--pieces', nargs='+', default=['queen', 'rook', 'bishop', 'knight', 'king'])
    parser.add_argument('--squares', nargs='+', default=DEFAULT_SQUARES)
    parser.add_argument('--max-pieces', type=int, default=12)
    parser.add_argument('--grasp-session', type=Path, action='append', default=[],
                        help='Additional session supplying explicit grasp catalogs/IK seeds by piece type')
    args = parser.parse_args()
    manifest = prepare(args.workspace, args.template, args.output,
                       dict(train=args.train, validation=args.validation, test=args.test),
                       args.pieces, args.seed, args.squares, args.max_pieces, args.grasp_session)
    print(f'Prepared {len(manifest["cases"])} cases in {args.output}')


if __name__ == '__main__':
    main()
