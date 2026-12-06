"""Physical transfer references in registered board millimetres and raw jaw ticks."""
from functools import lru_cache
from pathlib import Path

from robot_calibration.records import read_json

CONFIGS = Path(__file__).resolve().parent / 'configs'
ROUND_TRIP_PIECES = ('pawn', 'rook', 'bishop', 'queen', 'king')


@lru_cache(maxsize=None)
def round_trip_profile(piece):
    if piece not in ROUND_TRIP_PIECES:
        raise ValueError(f'No manual round-trip profile for {piece!r}')
    return read_json(CONFIGS / f'{piece}_pick_place.json')
