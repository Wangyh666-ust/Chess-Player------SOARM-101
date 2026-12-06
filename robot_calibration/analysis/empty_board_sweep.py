"""Plan a continuous, open-gripper bench survey using a verified passive capture."""
import argparse
import json
from pathlib import Path

import numpy as np

from manipulation import board_clearance as planner
from manipulation.controller.supervised_transfer_plan import (
    ARM_BOARD_MARGIN_MM, approach_tracking, quantized_route,
)
from robot_calibration.collection.start_registration import level_pose, median_fit
from robot_calibration.records import read_json, write_json


def plan(capture, routes):
    snapshot = read_json(capture / 'passive-snapshot.json')
    registration = read_json(capture / 'registration.json')['observations']
    calibration = snapshot['hardware']['calibration']
    geo, _ = planner.calibration()
    if len(registration) != 14 or (calibration, snapshot['profile']) != (geo.cal, geo.profile):
        raise ValueError('Passive registration and archived motor calibration must match')
    start = snapshot['final_raw']
    bench = dict(board_from_base=np.linalg.inv(level_pose(median_fit(registration)['q'])),
                 start_ticks=start, limits=snapshot['limits'], game_demo=True)
    model = planner.setup('knight', 0., 'd4', 'b5', archived_wrist=True, bench=bench)
    parked_piece = np.eye(4)
    parked_piece[:3, 3] = [2., 2., -2.]
    targets = {}
    for name in ('sweep', 'lower-entry', 'steep-entry', 'rank1-entry'):
        if not (routes / f'{name}.json').exists():
            continue
        for row in read_json(routes / f'{name}.json')['results']:
            if row['outcome'] == 'clear' and (row['height_mm'] == 92 or row.get('phase') == 'entry'):
                targets.setdefault(row['square'], (row['height_mm'], row['endpoint_ticks']))
    if set(targets) != set(planner.SQUARES):
        raise ValueError('A checked empty-board target is required for each square')

    try:
        route = planner.Route(model, model.goal)
        # Same elbow-held departure as the game demo. Wait until the arm is
        # at travel height before the survey starts changing the elbow goal.
        tip = model.point(route.q)
        travel_height = max(tip[2], planner.START[2])
        if tip[2] < travel_height:
            route.move('approach', np.r_[tip[:2], travel_height], fixed_elbow=True)
        crossing = planner.Route(model, route.q)
        try:
            crossing.move('approach', np.r_[planner.START[:2], travel_height], fixed_elbow=True)
        except planner.IKFailure:
            # A high resume pose may not reach the center with the elbow held.
            # Keep the completed lift and certify the direct entry in that case.
            center_entry = False
        else:
            center_entry = True
            route.edges.extend(crossing.edges)
            route.q = crossing.q
        entry = model.geo.ticks(route.q)
        visits = []
        for index, rank in enumerate('87654321'):
            for file in ('abcdefgh' if index % 2 == 0 else 'hgfedcba'):
                square = f'{file}{rank}'
                height, raw = targets[square]
                target = model.geo.command(raw | {'gripper': start['gripper']})
                model.pitch = target[1:4].sum()
                target = model.ik(target, planner.location(square, height / 1000))
                route.edges.append(('approach', route.q, target))
                route.q = target
                visits.append(dict(square=square, height_mm=height, ticks=model.geo.ticks(target)))
        checked, goals = quantized_route(model, route)
        entry_index = goals.index(entry) if entry != start else -1
        if any(goal['elbow_flex'] != start['elbow_flex'] for goal in goals[:entry_index + 1]):
            raise ValueError('The low departure would move the elbow')
        clearance = planner.check(model, checked, parked_piece, {}, stop_at_block=True)
        if not clearance['clear'] or clearance['minima']['arm_board']['gap_mm'] < ARM_BOARD_MARGIN_MM:
            raise ValueError(f'Sweep fails modeled clearance: {clearance}')
        bounds = approach_tracking(model, checked, goals, parked_piece, {})
        if any(bound == 0 for bound in bounds):
            raise ValueError('The planned sweep has a waypoint without certified tracking clearance')
    finally:
        planner.pb.disconnect(model.world.client)
    cursor = 0
    for visit in visits:
        cursor = goals.index(visit.pop('ticks'), cursor)
        visit['index'] = cursor
        cursor += 1
    if cursor != len(goals):
        raise ValueError('Every planned tap must be covered by the visits')
    return dict(start=start, goals=goals, approach_tracking_ticks=bounds, visits=visits,
                entry_index=entry_index, entry_height_mm=1000 * float(travel_height), center_entry=center_entry,
                clearance=clearance, hardware=snapshot['hardware'], limits=snapshot['limits'],
                profile=snapshot['profile'], registration=registration)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ('capture', 'routes', 'output'):
        parser.add_argument('--' + path, type=Path, required=True)
    args = parser.parse_args()
    result = plan(args.capture, args.routes)
    write_json(args.output, result)
    print(f"Checked {len(result['visits'])} square visits and {len(result['goals'])} taps", flush=True)


if __name__ == '__main__':
    main()
