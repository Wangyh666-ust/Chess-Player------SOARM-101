"""Plan the d4 descent with an observed board-frame correction to the jaws."""
import json
import sys

import numpy as np

from manipulation.controller.supervised_transfer_plan import plan_route, planner
from robot_calibration.collection.start_registration import level_pose, median_fit


def plan(request):
    trial = request['trial']
    if (request['phase'], trial['piece'], trial['source'], trial['destination']) != ('descend', 'knight', 'd4', 'b5'):
        raise ValueError('Camera alignment is local to the opening knight descent')
    shift = np.asarray(request['jaw_shift_mm'], dtype=float)
    if shift.shape != (2,) or not np.isfinite(shift).all() or np.linalg.norm(shift) > 3:
        raise ValueError('Jaw correction must be within 3 mm in the board plane')
    registered = request['registration']
    if len(registered) != 14:
        raise ValueError('A complete fresh registration is required')
    geo, _ = planner.calibration()
    if request['calibration'] != geo.cal or request['profile'] != geo.profile:
        raise ValueError('Current motor calibration does not match the planner')
    bench = dict(board_from_base=np.linalg.inv(level_pose(median_fit(registered)['q'])),
                 start_ticks=request['start'], limits=request['limits'], game_demo=True)
    variation = planner.TransferVariation(tuple(trial['offset_mm']), trial['yaw_deg'], trial['color'])
    model = planner.setup('knight', 0., 'd4', 'b5', archived_wrist=True, variation=variation, bench=bench)
    try:
        nominal_offset = model.grip_offset
        model.grip_offset = lambda q: nominal_offset(q) + shift / 1000
        return plan_route(model, trial, 'descend', request)
    finally:
        planner.pb.disconnect(model.world.client)


if __name__ == '__main__':
    try:
        print(json.dumps(plan(json.load(sys.stdin)), allow_nan=False))
    except (KeyError, OSError, RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2)
