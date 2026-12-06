"""Build stage outcome examples by branching exact, saved rank-4 rollouts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from manipulation.rank4_transfer import DT, Geometry, World, events, location, pb, read


def jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def lift_ready(sample):
    return (sample['board_gap_m'] > .00005 and sample['board_force_n'] <= .005
            and min(sample['tape_force_n']) > .01 and sample['tilt_deg'] < 14)


def branch(world, goal, target, square):
    """Probe an action, then restore state and the pending motor command."""
    client = {'physicsClientId': world.client}
    state = pb.saveState(**client)
    start_time = world.time
    final_window = []
    peak_strike = 0.
    try:
        world.command(target)
        count = round((.45 if square is None else 1.6) / DT)
        for i in range(count):
            world.step()
            if i % 4 == 0 or i + 1 == count:
                now = world.measure()
                peak_strike = max(peak_strike, now['arm_board_force_n'])
                if i >= count - round(.15 / DT):
                    final_window.append(now)
        final = final_window[-1]
        if square is None:
            valid = all(lift_ready(sample) for sample in final_window)
            error_mm = None
        else:
            error_mm = 1000 * np.linalg.norm(np.subtract(final['xyz'][:2], location(square)[:2]))
            valid = error_mm < 5 and all(
                sample['tilt_deg'] < 14 and sample['board_contacts'] and max(sample['jaw_force_n']) < .01
                and sample['linear_speed_m_s'] < .002 for sample in final_window)
        return dict(passes=bool(valid and peak_strike < .005), landing_error_mm=error_mm,
                    min_terminal_gap_mm=1000 * min(sample['board_gap_m'] for sample in final_window),
                    min_terminal_pad_force_n=min(min(sample['tape_force_n']) for sample in final_window),
                    terminal_tilt_deg=final['tilt_deg'], peak_arm_board_force_n=peak_strike)
    finally:
        pb.restoreState(state, **client)
        pb.removeState(state, **client)
        world.time = start_time
        world.command(goal)


def audit_run(run):
    args, report = read(run / 'args.json'), read(run / 'summary.json')
    if not args['deform_tape'] or not args['return_place']:
        raise ValueError(f'Expected a thin-wrap rollout with separate return placement ACT in {run}')
    trace = jsonl(run / 'trace.jsonl')
    snapshots = jsonl(run / 'render-states.jsonl')
    decisions = [row for row in jsonl(run / 'decisions.jsonl') if 'fixed_wrist_pair' in row]
    stages = {}
    initial = trace[0]['command']
    setup = report['registration']
    geo = Geometry(setup, events(setup))
    geo.board_from_base = np.asarray(snapshots[0]['board_from_base'])
    geo.base_from_board = np.linalg.inv(geo.board_from_base)
    world = World(geo, initial, location('e4') + np.r_[np.asarray(args['source_offset_mm']) / 1000, 0],
                  np.deg2rad(args['yaw_deg']), args['board_mu'], args['jaw_mu'], args['grip_force'],
                  mass_g=args['mass_g'], asset_dir=Path(args['collision_assets']),
                  collision_parts=args['collision_parts'], tape_urdf=Path(args['tape_urdf']),
                  tape_stiffness=args['tape_stiffness'], tape_damping=args['tape_damping'],
                  contact_knight_urdf=Path(args['contact_knight_urdf']))
    open_ticks = geo.ticks(initial)['gripper']
    goal = initial
    j = 0
    maximum_pose_error = 0.
    saved = []
    client = {'physicsClientId': world.client}
    try:
        for row in decisions:
            step = round(row['t'] / DT)
            while world.time < step:
                if j < len(trace) and round(trace[j]['t'] / DT) == world.time + 1:
                    goal = trace[j]['command']
                    world.command(goal)
                    j += 1
                world.step()
            image_id = row['fixed_wrist_pair']
            snapshot = snapshots[image_id]
            np.testing.assert_allclose(world.joints_now(), snapshot['joints'], atol=1e-7, rtol=0)
            pose_error = np.max(np.abs(world.piece_pose() - snapshot['board_from_piece']))
            if pose_error > 1e-6 or geo.ticks(world.joints_now()) != row['ticks']:
                raise ValueError(f'Replay diverged at {run.name} frame {image_id}: pose residual {pose_error:g}')
            maximum_pose_error = max(maximum_pose_error, float(pose_error))
            saved.append((row, snapshot, pb.saveState(**client), goal, world.measure()))
        # Evaluate branches after replay verification. Restoring a Bullet
        # snapshot can change the solver's contact warm start.
        for row, snapshot, state_id, goal, stats in saved:
            pb.restoreState(state_id, **client)
            world.time = round(row['t'] / DT)
            image_id = row['fixed_wrist_pair']
            ticks = row['ticks'].copy()
            square = None
            if row['phase'] == 'pickup_close':
                scope = 'grasp'
                ticks['shoulder_lift'] -= 11
                target = geo.command(ticks)
                target[5] = goal[5]
            else:
                square = row['leg'].split('-')[1]
                scope = f'place_{square}'
                ticks['gripper'] = open_ticks
                target = geo.command(ticks)
            result = branch(world, goal, target, square)
            prefix = Path(snapshot['prefix']).name
            stage_key = (scope, row['leg'])
            previous = stages.get(stage_key, prefix if square is None else
                                  Path(snapshots[image_id - 1]['prefix']).name)
            stages[stage_key] = prefix
            fixed = run / 'frames' / f'{prefix}-fixed-policy.png'
            wrist = run / 'frames' / f'{prefix}-wrist-policy.png'
            history = run / 'frames' / f'{previous}-wrist-policy.png'
            frames = ([fixed, wrist, history, wrist][:args['grasp_views']] if scope == 'grasp'
                      else [fixed, history, wrist] if square == 'f4' else [fixed, wrist])
            yield scope, dict(run=str(run), leg=row['leg'], frame=image_id, time_s=row['t'],
                              stage_group=report['registration'], split='development',
                              state=row['state'], images=[str(p) for p in frames],
                              probe_action_ticks=ticks, policy_intent=row['intent'],
                              initially_loaded=min(stats['tape_force_n']) > .01,
                              initial_gap_mm=stats['board_gap_m'] * 1000,
                              initial_tilt_deg=stats['tilt_deg'], outcome=result,
                              replay_max_pose_residual=maximum_pose_error)
    finally:
        pb.disconnect(world.client)


def pack_stage(directory, scope, records):
    images = []
    for record in records:
        views = []
        for path in record['images']:
            with Image.open(path) as image:
                views.append(np.asarray(image.convert('RGB')).transpose(2, 0, 1))
        images.append(views)
    x = np.asarray(images, dtype=np.uint8)
    y = np.asarray([r['outcome']['passes'] and (scope == 'grasp' or r['initially_loaded'])
                    for r in records], dtype=bool)
    directory.mkdir()
    archive = directory / 'data.npz'
    np.savez_compressed(archive, images=x, state=np.asarray([r['state'] for r in records], dtype=np.float32),
                        probe_pass=y)
    (directory / 'examples.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
    return dict(scope=scope, examples=len(records), passes=int(y.sum()), images_shape=list(x.shape),
                groups=sorted({r['stage_group'] for r in records}), split='development',
                target='outcome of one candidate action; no expert action sequence',
                data_sha256=hashlib.sha256(archive.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('runs', nargs='+', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    examples = {}
    for run in args.runs:
        count = 0
        for scope, row in audit_run(run):
            examples.setdefault(scope, []).append(row)
            count += 1
        print(f'{run.name}: {count} verified snapshots', flush=True)
    manifest = {scope: pack_stage(args.output / scope, scope, records)
                for scope, records in examples.items()}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
