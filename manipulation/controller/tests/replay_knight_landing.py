"""Replay the two session-1 landings from archived ACT outputs and motor tracking errors."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from manipulation.calibration import arm_ticks_to_degrees
from manipulation.controller import supervised_transfer as ctl
from manipulation.controller.e4_act import HeightAwareRelease
from manipulation.controller.supervised_transfer_plan import plan
from manipulation.controller.visual_controller import WristIK
from robot_calibration.records import JOINTS, read_json


RUN = Path('runs/robot-calibration/session1-demo-bench-lf1spyv5')


def with_recorded_offset(goal, measured, recorded_goal):
    return {j: goal[j] + measured[j] - recorded_goal[j] for j in JOINTS}


def replay(turn, events, *, archived):
    request = read_json(turn / 'lower/request.json')
    fk = SimpleNamespace(ik=WristIK(request['profile']), arm=SimpleNamespace(
        normalized_positions=lambda raw: arm_ticks_to_degrees(request['calibration'], raw)))
    carry = read_json(turn / 'carry/plan.json') if archived else plan(read_json(turn / 'carry/request.json'))
    assert carry['clearance']['clear']
    handoff = next(e for e in events if e['event'] == 'automatic_placement_act_handoff')
    carry_done = next(e for e in events if e['event'] == 'automatic_phase_complete' and e['phase'] == 'carry')
    start = next(e for e in events if e['event'] == 'automatic_phase_ready' and e['phase'] == 'lower')
    released = next(e for e in events if e['event'] == 'automatic_release_confirmed')

    # Replay the last carry segment with its measured steady tracking offset.
    for waypoint in carry['goals'][carry['placement_approach_index']:]:
        held = waypoint | {'gripper': request['held']['gripper']}
        measured = with_recorded_offset(held, carry_done['raw'], request['held'])
        low, high, _, upright = ctl.placement_geometry(fk, measured, carry['placement_window'])
        if upright and ctl.B5_HOVER_GAP_M[0] <= low and high <= ctl.B5_HOVER_GAP_M[1]:
            break
    else:
        raise ValueError('Carry did not reach the hover band')
    measured = with_recorded_offset(held, request['start'], request['held'])
    if archived:
        assert measured == request['start'] and held == request['held']
    lower = read_json(turn / 'lower/plan.json') if archived else plan(request | dict(start=measured, held=held))
    assert lower['clearance']['clear']
    window = lower['placement_window']

    def feedback_at(timestamp):
        return next(e['registers'] for e in reversed(events)
                    if e['time_monotonic'] <= timestamp and e['event'] == 'feedback')

    def recheck():
        if archived:
            directory = next(path for path in turn.glob(f"{request['trial']['destination']}-correction-*")
                             if read_json(path / 'request.json')['start'] == measured
                             and read_json(path / 'request.json')['held'] == held)
            checked = read_json(directory / 'plan.json')
        else:
            checked = plan(request | dict(start=measured, held=held))
        assert checked['clearance']['clear']
        checked['placement_window'] = window
        return checked

    taps = [e for e in events if start['time_monotonic'] < e['time_monotonic'] < handoff['time_monotonic']
            and e['event'] == 'automatic_jog_tap']
    # Preserve the measured tracking error following each centering tap.
    # Beyond the archive's tap count, keep the last settled offset.
    timestamps = [tap['time_monotonic'] for tap in taps[1:]] + [handoff['time_monotonic']]
    sent = 0
    last_screen = None
    while not ctl.at_b5_hover(ctl.placement_geometry(fk, measured, window, hover=True),
                              ctl.knight_heading_deg(ctl.held_board_pose(fk, measured, window))):
        proposal = ctl.b5_tap(fk, request['profile'], lower, measured, held)
        if proposal is None:
            if last_screen == (measured, held):
                raise ValueError('No checked centering tap after replanning')
            last_screen = measured, held
            lower = recheck()
            continue
        if sent >= 96:
            raise ValueError('Offline centering replay did not converge')
        held = proposal[0]
        feedback = feedback_at(timestamps[min(sent, len(timestamps) - 1)])
        measured = with_recorded_offset(held, feedback['Present_Position'], feedback['Goal_Position'])
        sent += 1
    if archived:
        assert measured == handoff['raw']

    # Use the recorded image policy outputs. Recompute the height-aware intent,
    # tap selection and release checks at the counterfactual encoder readings.
    decisions = {e['observation_time']: e for e in events if e['event'] == 'act_decision' and e['stage'] == 'place'}
    heads = [e for e in events if e['event'] == 'b5_height_aware_decision']
    release_head = HeightAwareRelease(next(iter(decisions.values()))['model_sha256'])
    for head in (e for e in heads if e['phase'] == 'lower'):
        action = decisions[head['observation_time']]
        feedback = feedback_at(head['time_monotonic'])
        measured = with_recorded_offset(held, feedback['Present_Position'], feedback['Goal_Position'])
        observed = with_recorded_offset(held, head['raw'], feedback['Goal_Position'])
        upper = ctl.placement_geometry(fk, observed, window)[1]
        if release_head.score(1000 * upper, action['logits']) > 0:
            if ctl.release_height_ok(fk, measured, window):
                break
            continue
        action = action | {'intent': 'hold'}
        proposal = ctl.b5_tap(fk, request['profile'], lower, measured, held, action)
        if proposal is None:
            proposal = ctl.b5_tap(fk, request['profile'], lower, measured, held, action, settle_down=True)
        if proposal is not None:
            held = proposal[0]
        elif last_screen != (measured, held):
            last_screen = measured, held
            lower = recheck()
        elif not ctl.release_height_ok(fk, measured, window):
            raise ValueError('No checked lowering tap after replanning')
    else:
        raise ValueError('Recorded ACT observations exhausted before release')

    opening = read_json(turn / 'open/request.json')
    measured = with_recorded_offset(held, opening['start'], opening['held'])
    checked = plan(opening | dict(start=measured, held=held))
    window = checked['release_window']
    assert checked['clearance']['clear']
    assert ctl.opening_region(checked, measured, held) is not None
    head = next(e for e in heads if e['phase'] == 'open')
    observed = with_recorded_offset(held, head['raw'], opening['held'])
    upper = ctl.placement_geometry(fk, observed, window)[1]
    assert release_head.score(1000 * upper, decisions[head['observation_time']]['logits']) > 0
    previous = with_recorded_offset(held, released['previous'], opening['held'])
    confirmed = with_recorded_offset(held, released['raw'], opening['held'])
    assert ctl.stable_release_read(fk, previous, confirmed, window)
    if archived:
        assert confirmed == released['raw']
    return 1000 * (ctl.held_board_pose(fk, confirmed, window)[:2, 3] - window['xy'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('turn', choices=['turn-001-c6d4', 'turn-002-d4b5'])
    args = parser.parse_args()
    recordings = [json.loads(line) for line in (RUN / 'turn-001-c6d4/samples.jsonl').read_text().splitlines()]
    starts = [i for i, e in enumerate(recordings) if e['event'] == 'automatic_phase_ready' and e['phase'] == 'carry']
    index = int(args.turn[5:8]) - 1
    events = recordings[starts[index]:(starts + [len(recordings)])[index + 1]]
    old = replay(RUN / args.turn, events, archived=True)
    new = replay(RUN / args.turn, events, archived=False)
    improvement = np.abs(old) - np.abs(new)
    print(json.dumps(dict(turn=args.turn, old_file_rank_mm=old.tolist(), new_file_rank_mm=new.tolist(),
                          closer_mm=improvement.tolist()), indent=2))
    assert np.all(improvement > 0), 'Expected a closer landing in both file and rank'
