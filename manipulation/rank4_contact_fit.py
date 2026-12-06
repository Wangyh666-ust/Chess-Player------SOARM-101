"""Fit a shared thin-wrap contact model against archived e4/f4 recordings."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from manipulation.calibration import arm_to_model
from manipulation.rank4_transfer import DT, MANUAL, REAL, Geometry, World, events, feedback_trace, location, pb, read


BATCH = 'e4-validation-frozen-20261123-r1'
ASSETS = Path('runs/manipulation/blender-collision-thin-wrap')
REFERENCE = Path('runs/manipulation/rank4-teacher-contact-nominal-shim')
# Interleaved episode holdouts, selected before simulating new candidates.
HOLDOUT = {'S2', 'S5', 'M2', 'M5', 'hover2'}


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def fixtures():
    manifest = read(REAL / BATCH / 'replay/episodes.json')
    decisions = read(REAL / BATCH / 'replay/rows.json')
    result = []
    for item in manifest:
        run = f"{BATCH}/{item['episode']}"
        rows = events(run)
        marks = {row['stage']: row['time_monotonic'] for row in rows if 'stage' in row}
        start = marks['e4_pickup_start']
        lift = next(row['command_time'] for row in decisions
                    if row['name'] == item['name'] and row['phase'] == 'first_lift')
        end = marks['e4_' + item['outcome']]
        result.append(dict(id=item['name'], run=run, kind='pickup', square='e4', start=start, end=end,
                           event=lift, expected=item['outcome'], ticks=item['pre']['gripper'],
                           xy_mm=[0, 0], z_mm=0, yaw_deg=90))
    for i, run in enumerate(MANUAL):
        rows = events(run)
        hover, landing = [row for row in rows if row['event'] == 'manual_f4_low_hover']
        start = hover['feedback_monotonic']
        opening = next(r['time_monotonic'] for r in rows
                       if r['event'] == 'command' and r['time_monotonic'] >= start)
        result.append(dict(id=f'hover{i+1}', run=run, kind='release', square='f4', start=start,
                           end=landing['feedback_monotonic'], event=opening, expected='upright',
                           ticks=hover['ticks']['gripper'], xy_mm=[-2, 0], z_mm=4, yaw_deg=[90, 270][i]))
    return result


def replay(item, params, output=None, *, diagnostics=None, tape_urdf=None,
           contact_knight_urdf=None):
    rows = events(item['run'])
    geo = Geometry(item['run'], rows)
    geo.jaw_fit[1] += params['jaw_bias_rad']
    geo.board_from_base[2, 3] += item.get('base_height_offset_mm', 1.5) / 1000
    start, end, event = (item[key] for key in ('start', 'end', 'event'))
    feedback = feedback_trace(rows)
    initial = next(q for t, q in reversed(feedback) if t <= start)
    q0 = geo.command(initial)
    # Replay outgoing motor targets. Replaying measured jaw positions as goals
    # would force the recorded stall into the model being fitted.
    commands = [(r['time_monotonic'], r['command']) for r in rows
                if r['event'] == 'command' and r['time_monotonic'] <= end]
    if item.get('initial_recorded_goal'):
        previous = next((row for row in reversed(commands) if row[0] < start), None)
    else:
        previous = None
    commands = ([previous] if previous is not None else []) + [row for row in commands if row[0] >= start]
    goals = [(t, np.r_[arm_to_model(geo.profile, c), np.polyval(geo.jaw_fit, c['gripper'])])
             for t, c in commands]
    xyz = location(item['square'], item['z_mm']/1000) + np.r_[np.asarray(item['xy_mm'])/1000, 0]
    w = World(geo, q0, xyz,
              np.deg2rad(item['yaw_deg']), .6, params['jaw_mu'], params['effort_nm'],
              mass_g=2, asset_dir=ASSETS, collision_parts=('board', 'piece'),
              tape_urdf=tape_urdf or REFERENCE/'legacy-taped.urdf', tape_stiffness=params['stiffness_n_m'],
              tape_damping=1., contact_knight_urdf=contact_knight_urdf or REFERENCE/'knight-contact.urdf')
    trace = []
    before = None
    j = 0
    target = q0
    initial_pad_gaps = None
    try:
        if 'roll_pitch_deg' in item:
            turn = (Rotation.from_euler('xy', item['roll_pitch_deg'], degrees=True)
                    * Rotation.from_euler('z', item['yaw_deg'], degrees=True))
            client = {'physicsClientId': w.client}
            pb.resetBasePositionAndOrientation(w.piece, xyz + turn.apply(w.com), turn.as_quat(), **client)
            initial_pad_gaps = [1000 * min((p[8] for p in pb.getClosestPoints(
                w.robot, w.piece, .03, linkIndexA=pad, **client)), default=.03)
                                for pad in w.tape_links]
        for i in range(round((end-start+.5)/DT)+1):
            now = start+i*DT
            if before is None and now >= event:
                before = geo.ticks(w.joints_now())['gripper']
            while j < len(goals) and goals[j][0] <= now:
                target = goals[j][1]
                w.command(target)
                j += 1
            w.step()
            if i % 12 == 0:
                sample = w.measure() | {'recorded_time': now}
                if diagnostics is not None:
                    diagnostics(w, sample, target, now - event)
                trace.append(sample)
    finally:
        pb.disconnect(w.client)
    out = dict(id=item['id'], expected=item['expected'], before_ticks=before,
               tick_error=before-item['ticks'], peak_board_strike_n=max(r['arm_board_force_n'] for r in trace))
    if item['kind']=='pickup':
        tail = [r for r in trace if end-.3 <= r['recorded_time'] <= end]
        clear = sum(r['board_gap_m'] > .00005 and r['board_force_n'] <= .005
                    and min(r['tape_force_n']) > .01 and r['tilt_deg'] < 14 for r in tail)
        out.update(predicted='clear' if clear >= 4 else 'empty', clear_samples=clear, final_window_samples=len(tail))
    else:
        support = next((r['recorded_time']-event for r in trace if r['board_force_n']>.005), None)
        before_open = [r for r in trace if event-.25 <= r['recorded_time'] < event]
        last = trace[-1]
        xy = float(1000*np.linalg.norm(np.subtract(last['xyz'][:2],location('f4')[:2])))
        upright = last['tilt_deg']<14 and last['board_contacts'] and max(last['tape_force_n'])<.01 and xy<5 and last['linear_speed_m_s']<.002
        out.update(predicted='upright' if upright else 'failed', support_relative_to_open_s=support,
                   correct_order=bool(support is not None and support>=-.05), landing_error_mm=xy,
                   final_tilt_deg=last['tilt_deg'],
                   pre_open_samples=len(before_open),
                   pre_open_bilateral_samples=sum(min(r['tape_force_n'])>.01 for r in before_open),
                   pre_open_min_gap_mm=min((1000*r['board_gap_m'] for r in before_open), default=None),
                   final_pad_normal_load_n=last['tape_force_n'])
        if initial_pad_gaps is not None:
            out['initial_signed_pad_gaps_mm'] = initial_pad_gaps
            unloaded = next((r['recorded_time']-event for r in trace
                             if r['recorded_time']>=event and max(r['tape_force_n'])<.01), None)
            out['pad_unload_relative_to_open_s'] = unloaded
    if output:
        output.write_text(''.join(json.dumps(r)+'\n' for r in trace))
    return out


def score(rows):
    """Order candidates by physical outcomes and timing, then pre-event encoder error."""
    return (sum(r['predicted']!=r['expected'] or not r.get('correct_order',True)
                or r['peak_board_strike_n']>.005 for r in rows),
            round(float(np.mean([abs(r['tick_error']) for r in rows])),4))


def fit_candidate(job):
    params, cases = job
    rows = [replay(case, params) for case in cases]
    return dict(parameters=params, score=score(rows), fit=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    args.output.mkdir(parents=True)
    cases=fixtures()
    write(args.output/'fixtures.json',cases)
    train=[item for item in cases if item['id'] not in HOLDOUT]
    test=[item for item in cases if item['id'] in HOLDOUT]
    baseline=dict(jaw_bias_rad=0.,jaw_mu=.6,effort_nm=.05,stiffness_n_m=1000.)
    grid=[baseline]+[dict(jaw_bias_rad=b,jaw_mu=f,effort_nm=e,stiffness_n_m=s)
                     for b,f,e,s in product((-.018,0.,.018),(.6,),(.025,.05),(500.,1000.))
                     if dict(jaw_bias_rad=b,jaw_mu=f,effort_nm=e,stiffness_n_m=s)!=baseline]
    with ProcessPoolExecutor(args.workers) as pool:
        results=list(pool.map(fit_candidate,[(p,train) for p in grid]))
    results.sort(key=lambda r:r['score'])
    write(args.output/'fit-grid.json',results)
    chosen=results[0]['parameters']
    write(args.output/'candidate.json',chosen)
    holdout=[]
    for kind,params in [('baseline',baseline),('fitted',chosen)]:
        val=[replay(c,params,args.output/f'{kind}-{c["id"]}.jsonl') for c in test]
        holdout.append(dict(model=kind,parameters=params,score=score(val),episodes=val))
    write(args.output/'holdout.json',holdout)


if __name__=='__main__':
    main()
