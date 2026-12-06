"""Analyze the archived g4-g8 carry failure using the controller's offline model."""
import argparse
import inspect
import json
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from manipulation.controller import supervised_transfer as transfer
from manipulation.controller import supervised_transfer_plan as planner
from manipulation.controller.supervised_transfer import ARM_TAP_TICKS, descent_box_covers, tap_response_edge
from robot_calibration.records import ARM


def check_local_taps(request, original_plan):
    model = planner.setup_model(request)
    try:
        trial = request['trial']
        start, held = request['start'], request['held']
        resting = planner.planner.piece_pose(trial['source'], trial['yaw_deg'])
        resting[:2, 3] += np.asarray(trial['offset_mm']) / 1000
        neighbors = planner.spawn_trial_neighbors(model, trial)
        attachment = np.linalg.solve(model.geo.fk(model.geo.command(request['clamped_at'])), resting)
        positions = [original_plan['start'], *original_plan['goals']]
        nearby = [
            (index, anchor, row) for index, (anchor, row) in enumerate(
                zip(positions, original_plan['transit_clearance_rows'], strict=True))
            if planner.travel_radius_covers(anchor, row, start, held)
        ]
        goal_matches = [i for i, pose in enumerate(positions)
                        if all(pose[j] == held[j] for j in ARM)]
        taps = []
        for axis in ARM:
            for step in range(-ARM_TAP_TICKS, ARM_TAP_TICKS + 1):
                if not step:
                    continue
                target = held | {axis: held[axis] + step}
                poses = (start, held, target, tap_response_edge(start, axis, step))
                old_boxes = [i for i, a, r in nearby if descent_box_covers(a, r, *poses)]
                near_boxes = [i for i, a, r in nearby if planner.travel_radius_covers(a, r, *poses)]
                proof = planner.local_travel_region(
                    model, resting, neighbors, attachment, poses, subdivide=True, check_limits=True
                )
                if proof:
                    assert descent_box_covers(*proof, *poses)
                taps.append(dict(axis=axis, step=step, target=target, covered_by_original_plan=old_boxes,
                                 within_original_radius=near_boxes, local_proof=proof is not None))
        def point(raw):
            joints = model.geo.command(raw)
            rook = model.geo.fk(joints) @ attachment
            planner.planner.put_piece(model.world, rook)
            return dict(tool_mm=(1000 * model.point(joints)).tolist(),
                        modeled_rook_center_mm=(1000 * rook[:3, 3]).tolist(),
                        modeled_rook_board_gap_mm=1000 * planner.planner.gap(
                            model.world, model.world.piece, model.world.board),
                        calibrated_joint_limit_violation=planner.planner.bench_limit_violation(model, joints))

        return dict(start=point(start), held=point(held), original_endpoint=point(positions[-1]),
                    original_waypoints=len(positions)-1, matching_held_waypoints=goal_matches,
                    nearby_waypoints=[i for i, _, _ in nearby], taps=taps)
    finally:
        planner.planner.pb.disconnect(model.world.client)


def diagnostic_solver(request, original_plan, mode):
    """Isolate candidate failures in the historical route comparisons."""
    source = inspect.getsource(planner.plan_route)
    original = "    reason = failures[0] if failures else 'no candidate routes'"
    replacement = (
        "    if failures:\n"
        "        raise ValueError(json.dumps(failures))\n"
        + original
    )
    if source.count(original) != 1:
        raise ValueError('The planner failure report changed')
    if mode in ('local-hover', 'archived-hover'):
        start = source.index("        def direct_hover():", source.index("    elif phase == 'carry':"))
        end = source.index("    elif phase == 'lower':", start)
        endpoint = original_plan['goals'][-1]
        request['archived_hover'] = endpoint | {'gripper': request['start']['gripper']}
        if mode == 'local-hover':
            build = ("            target = planner.held_hover(model, q, attachment, destination, False)\n"
                     "            route.move('placement-hover', target)\n")
        else:
            build = ("            route.q = model.geo.command(request['archived_hover'])\n"
                     "            route.edges.append(('placement-hover', q, route.q))\n")
        source = source[:start] + (
            "        direct_hover, carry_resume = None, True  # Nominal waypoint certificates only.\n"
            "        def local_hover():\n"
            "            route = planner.Route(model, q)\n" + build +
            "            return route\n"
            "        candidates.append(local_hover)\n"
        ) + source[end:]
    namespace = vars(planner).copy()
    exec(compile(source.replace(original, replacement), '<offline diagnostic>', 'exec'), namespace)
    return namespace['plan_route']


def run_probe(request, original_plan, mode):
    request = request.copy()
    solve = planner.plan_route if mode == 'certified-hover' else diagnostic_solver(request, original_plan, mode)
    model = planner.setup_model(request)
    try:
        start = time.monotonic()
        try:
            result = solve(model, request['trial'], request['phase'], request)
        except ValueError as exc:
            try:
                failures = json.loads(str(exc))
            except json.JSONDecodeError:
                failures = [str(exc)]
            return dict(passed=False, seconds=time.monotonic()-start, failures=failures)
        return dict(passed=True, seconds=time.monotonic()-start, returned_waypoints=len(result['goals']),
                    first_goal=result['goals'][0], end=result['goals'][-1],
                    mins=result['clearance']['minima'], plan=result)
    finally:
        planner.planner.pb.disconnect(model.world.client)


def replay_carry_taps(plan):
    """Run the transit loop with modeled settling and its first-step certificate."""
    measured = plan['start'].copy()
    loaded_width = measured['gripper']
    owner = SimpleNamespace(raw=dict, goal=plan['travel_held_start'],
                            elbow_tracking_ticks=8, shoulder_lift_tracking_ticks=8,
                            emit=lambda *args, **kwargs: True)
    writes = []

    def send(ctrl, target, actual):
        if target == ctrl.goal:
            return
        assert target['gripper'] == ctrl.goal['gripper']
        assert ctrl.path_contains(actual, ctrl.goal, target)
        writes.append(target.copy())
        # Ideal settling of the arm axes. Preserve the observed loaded jaw
        # reading and the independently latched gripper goal.
        ctrl.goal = target.copy()
        measured.update(target | {'gripper': loaded_width})

    with patch.object(transfer, 'send_raw', send):
        try:
            end, hold = transfer.transit_steps(owner, plan, measured.copy(), lambda: (measured.copy(), None))
        except transfer.JogFallback as exc:
            return dict(passed=False, reason=str(exc), writes=len(writes), last_measured=measured)
    return dict(passed=end == plan['goals'][-1], writes=len(writes), first_command=writes[0],
                last_measured=end, last_held=hold[2])


def check_placement(request, carry):
    """Screen the remaining phases from the modeled hover."""
    request = request.copy()
    request.pop('try_carry_rise', None)
    measured = carry['end']
    held = measured | {'gripper': request['held']['gripper']}
    model = planner.setup_model(request)
    try:
        trial = request['trial']
        resting = planner.planner.piece_pose(trial['source'], trial['yaw_deg'])
        resting[:2, 3] += np.asarray(trial['offset_mm']) / 1000
        attachment = np.linalg.solve(model.geo.fk(model.geo.command(request['clamped_at'])), resting)
        hover = model.geo.fk(model.geo.command(measured)) @ attachment
        target = planner.planner.piece_pose(trial['destination'])
        error = 1000 * np.linalg.norm(hover[:2, 3] - target[:2, 3])
        report = [dict(phase='carry-hover', modeled_center_error_mm=error)]
    finally:
        planner.planner.pb.disconnect(model.world.client)
    for phase in ('lower', 'open', 'withdraw'):
        start = time.monotonic()
        try:
            result = planner.plan(request | dict(phase=phase, start=measured, held=held))
        except ValueError as exc:
            report.append(dict(phase=phase, passed=False, reason=str(exc)))
            break
        if phase == 'open':
            request['before_open'] = measured
        measured = result['goals'][-1]
        held = measured | {'gripper': held['gripper']} if phase == 'lower' else measured
        report.append(dict(phase=phase, passed=True, waypoints=len(result['goals']), end=measured,
                           minima=result['clearance']['minima'], seconds=time.monotonic() - start))
    return report


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('request', type=Path)
    args.add_argument('reference', type=Path, help='Original carry plan or a certified-hover probe result')
    args.add_argument('output', type=Path)
    args.add_argument('--mode', choices=('local-taps', 'explain', 'local-hover', 'archived-hover',
                                         'certified-hover', 'modeled-feedback', 'placement'),
                      default='local-taps')
    options = args.parse_args()
    request = json.loads(options.request.read_text())
    reference = json.loads(options.reference.read_text())
    if options.mode == 'local-taps':
        data = check_local_taps(request, reference)
    elif options.mode == 'modeled-feedback':
        plan = reference.get('plan', reference)
        if 'offline_first_tap' in plan:  # Older probes supplied a test-only certificate.
            plan = planner.plan(request)
        data = replay_carry_taps(plan)
    elif options.mode == 'placement':
        data = check_placement(request, reference)
    else:
        data = run_probe(request, reference, options.mode)
    with options.output.open('x') as out:
        json.dump(data, out, indent=2)
        out.write('\n')
