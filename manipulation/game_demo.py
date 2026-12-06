"""Prepare the supervised demo from one legal, continuous chess position."""
import argparse
import csv
from pathlib import Path

import chess


START_FEN = '7k/8/6p1/8/3N4/8/8/K7 w - - 0 1'
MOVES = ('Nb5', 'g5', 'Nd6', 'g4')


def demo_moves(knight_yaw=0):
    board = chess.Board(START_FEN)
    if not board.is_valid():
        raise ValueError('Invalid demo starting position')
    for order, san in enumerate(MOVES, start=1):
        move = board.parse_san(san)
        if board.is_capture(move) or board.is_castling(move) or move.promotion:
            raise ValueError(f'{san} needs more than one piece transfer')
        piece = board.piece_at(move.from_square)
        neighbors = ' '.join(f'{chess.square_name(square)} {chess.piece_name(other.piece_type)}'
                             for square, other in sorted(board.piece_map().items()) if square != move.from_square)
        yield dict(order=order, role='reference', piece=chess.piece_name(piece.piece_type),
                   color=chess.COLOR_NAMES[piece.color], source=chess.square_name(move.from_square),
                   destination=chess.square_name(move.to_square), layout='combined', neighbors=neighbors,
                   source_offset_x_mm=0, source_offset_y_mm=0,
                   yaw_deg=knight_yaw if piece.piece_type == chess.KNIGHT else 0,
                   notation=f'{board.fullmove_number}{"." if board.turn else "..."}{board.san(move)}',
                   fen_before=board.fen(), game_total=len(MOVES))
        board.push(move)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sheet', type=Path)
    parser.add_argument('--compact-start', action='store_true', help='Use the rank-8 knight setup for the compact demo')
    args = parser.parse_args()
    moves = list(demo_moves(knight_yaw=90 if args.compact_start else 0))
    if args.sheet:
        with args.sheet.open('x', newline='') as target:
            writer = csv.DictWriter(target, fieldnames=list(moves[0]))
            writer.writeheader()
            writer.writerows(moves)
    print('Set up this endgame once, with rank 8 at the top. Uppercase is White.')
    for rank, row in zip(range(8, 0, -1), str(chess.Board(START_FEN)).splitlines(), strict=True):
        print(f'{rank} {row}')
    print('  a b c d e f g h')
    if args.compact_start:
        print('Centre the pieces. Set the white knight facing toward rank 8, straight along the d-file.')
        print('Leave the empty arm supported in its current compact pose for the first preflight.')
    else:
        print('Centre the pieces. Set the white knight facing toward the h-file.')
        print('For the first preflight, use the supported empty-arm start about 94 mm above c4.')
    print('Moves in order')
    for move in moves:
        print(f"{move['notation']}  {move['color']} {move['piece']}, {move['source']} → {move['destination']}")


if __name__ == '__main__':
    main()
