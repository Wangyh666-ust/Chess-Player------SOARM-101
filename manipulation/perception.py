"""Read-only bridge from the existing board-confirmation service to ACT.

Consume its confirmed.json/API object, including explicit empty/unsure labels.
Do not infer emptiness from absent detector boxes or use a cached board merely
because its filename says latest. This module never connects to the arm.
"""

import numpy as np

from manipulation.observations import robot_from_board, square_index, task_context

# Model order: pawn, knight, bishop, rook, queen, king. Detector IDs differ.
LABEL_CODES = {colour + piece: index + 1 + 6 * side
               for side, colour in enumerate(('w', 'b'))
               for index, piece in enumerate(('P', 'N', 'B', 'R', 'Q', 'K'))}
LABEL_CODES['empty'] = 0


def board_from_confirmation(confirmation, expected_id):
    """Require one explicitly selected, completely resolved recognition result.

    server_budget.py may call a board confirmed while retaining unresolved
    cells. Reject those and every unsure/missing label. A matching ID establishes
    identity only: the executor must separately establish that the board has not
    moved/changed since capture. confirmed_at is a review time, not image time.
    """
    if (not isinstance(expected_id, str) or not expected_id
            or confirmation.get('id') != expected_id):
        raise ValueError('Select the expected recognition confirmation ID explicitly')
    if confirmation.get('unresolved'):
        raise ValueError('Recognition confirmation still has unresolved squares')

    cells = confirmation['board']
    squares = {f'{file}{rank}' for file in 'abcdefgh' for rank in '12345678'}
    if not isinstance(cells, dict) or set(cells) != squares:
        raise ValueError('Need exactly 64 explicitly labelled squares')
    board = [0] * 64
    for square, label in cells.items():
        if label not in LABEL_CODES:
            raise ValueError(f'Unresolved or unsupported recognition label at {square}: {label}')
        board[square_index(square)] = LABEL_CODES[label]
    return board


def observation_from_confirmation(confirmation, expected_id, model_joint_state,
                                  camera_from_robot, camera_from_board_a1, cell_size_m,
                                  source, destination, seam_width_m=None):
    """Freeze task context using resolved recognition and calibrated transforms.

    Joint values must ALREADY be six model radians in episodes.JOINTS order.
    Board origin: a1's playing-surface centre, x toward h1, y toward a8. Convert
    an ArUco board-centre pose before calling. These assumptions are not checked
    by accepting a finite transform. Keep context fixed during movement; update
    joints and separately timestamped wrist feedback. Unknown yaw stays masked.
    """
    state = np.asarray(model_joint_state, dtype=float)
    if state.shape != (6,) or not np.isfinite(state).all():
        raise ValueError('Expected six finite calibrated model-radian joints')

    board = board_from_confirmation(confirmation, expected_id)
    transform = robot_from_board(camera_from_robot, camera_from_board_a1)
    context = task_context(board, transform, cell_size_m, source, destination,
                           seam_width_m=seam_width_m)
    return dict(state=state.tolist(), goal_known=True,
                goal=[square_index(source), square_index(destination)], task_context=context)
