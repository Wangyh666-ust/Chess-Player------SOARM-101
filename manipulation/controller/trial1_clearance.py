"""Check supervised transfer feasibility with all board geometry enabled."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from manipulation import board_clearance as planner
from manipulation.full_transfer import LOST_DURING_CARRY
from manipulation.grasp_planning import joint_samples
from robot_calibration.collection.start_registration import level_pose, median_fit, transfer_start_message, transfer_start_setup
from manipulation.controller.visual_controller import load_transfer_trial
from robot_calibration.records import read_json


def closest(model, joints):
    world = model.world
    options = {'physicsClientId': world.client}
    for index, angle in zip(world.joints, joints, strict=True):
        planner.pb.resetJointState(world.robot, index, angle, **options)
    points = planner.pb.getClosestPoints(world.robot, world.board, planner.QUERY_RADIUS, **options)
    if not points:
        return None
    point = min(points, key=lambda row: row[8])
    link = next((name for name, index in world.links.items() if index == point[3]), 'base')
    return dict(link=link, signed_gap_mm=1000 * point[8], board_point_mm=[1000 * v for v in point[6]])


def archived_clearance(model, trace):
    minimum = {}
    first = None
    previous = None
    with trace.open() as stream:
        for row in map(json.loads, stream):
            current = np.asarray(row['joints'])
            samples = ((current,) if previous is None
                       else joint_samples(previous, current, planner.STEP_DEG)[1:])
            phase = row['phase']
            for sample in samples:
                hit = closest(model, sample)
                if hit is None:
                    continue
                hit.update(phase=phase, trace_time_s=row['t'])
                if hit['signed_gap_mm'] < minimum.get(phase, {}).get('signed_gap_mm', np.inf):
                    minimum[phase] = hit
                if first is None and hit['signed_gap_mm'] < 0:
                    first = hit
            previous = current
    return dict(first_overlap=first, minimum_by_phase=minimum)


def registered_trial(trial, directory, output):
    snapshot = read_json(directory / 'passive-snapshot.json')
    captured = snapshot['trial']
    captured['neighbors'] = [tuple(entry) for entry in captured['neighbors']]
    if captured != trial:
        raise ValueError('The passive snapshot belongs to a different trial setup')
    return screen_registered_setup(trial, directory, output, snapshot)


def screen_registered_setup(trial, directory, output, snapshot):
    """Run the supervised feasibility model from the supplied measured start."""
    geo, _ = planner.calibration()
    if snapshot['hardware']['calibration'] != geo.cal or snapshot['profile'] != geo.profile:
        raise ValueError('The live motor calibration and profile must match the model')
    registered = read_json(directory / 'registration.json')['observations']
    if len(registered) != 14:
        raise ValueError('The passive capture needs all 14 registration frames')
    start_setup = transfer_start_setup(trial, registered, snapshot['profile'], snapshot['hardware']['calibration'],
                                       snapshot['final_raw'], robot=geo.robot)
    scene = 'combined' if trial['neighbors'] else 'clear'
    board = np.linalg.inv(level_pose(median_fit(registered)['q']))
    bench = dict(board_from_base=board, start_ticks=snapshot['final_raw'], limits=snapshot['limits'],
                 game_demo='game_total' in trial, pickup_only=trial.get('bench_pickup_only', False))
    variation = planner.TransferVariation(tuple(trial['offset_mm']), trial['yaw_deg'], trial['color'])
    from manipulation.piece_profiles import round_trip_profile
    piece_profile = round_trip_profile(trial['piece']) if trial.get('profiled_square_transfer') else None
    job = (output, scene, trial['piece'], 0., scene == 'combined',
           trial['source'], trial['destination'], True, False)
    inputs = dict(variation=variation, bench=bench, neighbors=trial['neighbors'], piece_profile=piece_profile)
    attempts = [str(output / 'summary.json')]
    run = planner.run_simulation(job, **inputs)

    def latched_attempt(suffix, **options):
        folder = output.with_name(output.name + '-latched-lift' + suffix)
        attempts.append(str(folder / 'summary.json'))
        return planner.run_simulation((folder, *job[1:]), **inputs, latched_test_lift=True, **options)

    def carry_or_landing_failed(result):
        return result['outcome'] == 'failed' and (result.get('failure_phase'), result.get('reason')) in (
            ('carry', planner.CARRY_RETENTION_FAILURE), ('carry', LOST_DURING_CARRY), ('lift-clear', LOST_DURING_CARRY),
            ('settle', planner.LANDING_FAILURE),
            ('after-return-settle', planner.POST_WITHDRAWAL_LANDING_FAILURE))

    full_profile = piece_profile is not None and not bench['pickup_only']
    missed_rook_lift = (trial['piece'] == 'rook' and run.get('failure_phase') == 'lift'
                        and run.get('reason') == planner.RETAINED_LIFT_FAILURE)
    if (full_profile and run.get('latched_close_goal_ticks') is None and run['outcome'] == 'failed'
            and (missed_rook_lift or carry_or_landing_failed(run))):
        run = latched_attempt('')
    if not bench['pickup_only'] and run.get('latched_close_goal_ticks') is not None and carry_or_landing_failed(run):
        heights = planner.available_carry_heights(scene, trial['source'], trial['destination'])
        used = next(i for i, h in enumerate(heights) if h * 1000 == run['carry_height_mm'])
        for height in heights[used + 1:]:
            run = latched_attempt(f'-{height * 1000:g}mm', carry_height=height)
            blocked_delivery = run['outcome'] == 'blocked' and run.get('failure_phase') in (
                'lift', 'lift-clear', 'carry', 'placement-hover', 'placement-descent',
                'release', 'withdraw-separate', 'withdraw', 'return')
            if not carry_or_landing_failed(run) and not blocked_delivery:
                break
    planned_gaps = [plan['minima']['arm_board']['gap_mm'] for candidates in run['plans'].values()
                    for plan in candidates if plan['clear'] and 'arm_board' in plan['minima']]
    return dict(trial=trial['order'], scope='pickup_only' if bench['pickup_only'] else 'transfer', motion_ready=False,
                start_setup=start_setup, automatic_start_ready=start_setup['automatic_start_ready'],
                simulation_passed=run['outcome'] == 'passed', outcome=run['outcome'],
                failure_phase=run.get('failure_phase'), reason=run.get('reason'),
                minimum_planned_arm_board_gap_mm=min(planned_gaps, default=None),
                simulated_grip_retained=run['grip_retained'],
                simulated_landing_error_mm=run.get('landing_error_mm'),
                screened_carry_height_mm=run.get('carry_height_mm') if run['outcome'] == 'passed' else None,
                registration=str(directory / 'registration.json'), simulation=attempts[-1], simulation_attempts=attempts,
                hardware_blocker='Real motion requires a separate operator-approved session and phase checks')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sheet', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--trial', type=int, default=1)
    parser.add_argument('--live', type=Path, help='Replan from a passive bench capture in simulation')
    parser.add_argument('--game-start', type=Path, help='Screen a game turn using its registered encoder snapshot')
    args = parser.parse_args()
    if not args.game_start and not args.sheet:
        parser.error('A trial sheet or a registered game start is required')
    if args.live or args.game_start:
        try:
            output = args.output.parent / 'simulated-transfer'
            if args.game_start:
                snapshot = read_json(args.game_start / 'game-start.json')
                report = screen_registered_setup(snapshot['trial'], args.game_start, output, snapshot)
            else:
                trial = load_transfer_trial(args.sheet, args.trial)
                report = registered_trial(trial, args.live, output)
        except (OSError, KeyError, RuntimeError, ValueError) as exc:
            parser.exit(2, f'Feasibility check unavailable: {exc}\n')
        with args.output.open('x') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write('\n')
        print(transfer_start_message(report['start_setup']))
        if report['simulation_passed'] and report.get('scope') == 'pickup_only':
            print('Simulated pickup retained through the checked test lift.')
        elif report['simulation_passed']:
            print(f"Simulation passed from the measured start. Grip retained, landing error "
                  f"{report['simulated_landing_error_mm']:.2f} mm (limit 5 mm), minimum planned arm-to-board "
                  f"gap {report['minimum_planned_arm_board_gap_mm']:.2f} mm.")
        else:
            print(f"Simulation {report['outcome']} during {report['failure_phase']}. {report['reason']}")
        print(f"{report['hardware_blocker']}.")
        print(f"Report saved in {args.output}")
        return
    if args.trial != 1:
        parser.error('The archived trace audit is available for Trial 1')
    with args.sheet.open(newline='') as stream:
        cases = [r for r in csv.DictReader(stream) if r['order'] == '1']
    if (len(cases) != 1 or tuple(cases[0][k] for k in ('piece', 'color', 'source', 'destination', 'layout'))
            != ('pawn', 'white', 'c4', 'g4', 'clear')):
        parser.error('Expected the selected white pawn Trial 1 on c4→g4')
    saved = Path(cases[0]['confirmation'])
    trace = saved.with_name('trace.jsonl')
    model = planner.setup('pawn', 0., 'c4', 'g4', archived_wrist=True)
    try:
        summary = read_json(saved)
        np.testing.assert_array_equal(summary['board_from_base'], model.geo.board_from_base)
        np.testing.assert_allclose(summary['wrist_flex_limits_deg'], model.world.materials['wrist_flex_limits_deg'],
                                   rtol=0, atol=1e-8)
        report = dict(trial=1, motion_ready=False, source=str(saved),
                      archived=archived_clearance(model, trace))
    finally:
        planner.pb.disconnect(model.world.client)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    hit = min(report['archived']['minimum_by_phase'].values(), key=lambda row: row['signed_gap_mm'], default=None)
    if hit and hit['signed_gap_mm'] < 0:
        print(f"Archived Trial 1 blocked: {hit['link']} model gap {hit['signed_gap_mm']:.2f} mm in {hit['phase']}.")
    print(f'No motion authorized. Clearance report: {args.output}')


if __name__ == '__main__':
    main()
