"""Replay withdrawal with ideal feedback or the tracking offsets measured at release."""
import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from manipulation.controller import supervised_transfer as transfer
from manipulation.controller.supervised_transfer_plan import plan
from robot_calibration.records import JOINTS, read_json


def replay(request, *, retain_release_lag=False):
    route = plan(request)
    actual = request['start'].copy()
    held = request['held'].copy()
    offset = {j: actual[j] - held[j] if retain_release_lag else 0 for j in JOINTS}
    ctrl = SimpleNamespace(raw=dict, goal=held, elbow_tracking_ticks=8, shoulder_lift_tracking_ticks=8)
    writes = []
    corrections = 0

    def send(_, target, measured):
        if ctrl.goal == target:
            return
        assert ctrl.path_contains(measured, ctrl.goal, target)
        axis, = [j for j in JOINTS if target[j] != ctrl.goal[j]]
        assert axis in ('shoulder_lift', 'elbow_flex', 'wrist_flex')
        writes.append((axis, target[axis] - ctrl.goal[axis]))
        ctrl.goal = target.copy()
        actual.update({j: target[j] + offset[j] for j in JOINTS})

    def refine(poses):
        nonlocal corrections
        corrections += 1
        span = [{j: bound(p[j] for p in poses) for j in JOINTS} for bound in (min, max)]
        return plan(request | dict(phase='withdraw-clearance', start=poses[0], span=span))['region']

    with patch.object(transfer, 'send_raw', side_effect=send):
        endpoint, hold = transfer.transit_steps(ctrl, route, actual.copy(), lambda: (actual.copy(), None),
                                               refine_carry=refine)
    assert writes and endpoint == {j: ctrl.goal[j] + offset[j] for j in JOINTS}
    assert transfer.descent_box_covers(*hold[:2], endpoint, hold[2])
    for j in ('shoulder_pan', 'wrist_roll', 'gripper'):
        assert ctrl.goal[j] == held[j]
    assert not transfer.withdrawal_jog_corridor(route)(endpoint | {'shoulder_pan': endpoint['shoulder_pan'] + 300})
    print(f'{len(writes)} mock taps; first {writes[0]}; {corrections} local clearance checks; '
          f'endpoint {endpoint}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--retain-release-lag', action='store_true')
    args = parser.parse_args()
    replay(read_json(args.run / 'withdraw/request.json'), retain_release_lag=args.retain_release_lag)
