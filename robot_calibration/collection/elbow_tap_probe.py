"""Operator-gated, empty-arm elbow breakaway probe at a freshly screened pose."""
import math
import time

from robot_calibration.records import JOINTS
from manipulation.controller.visual_controller import PERIOD

ELBOW = 'elbow_flex'
# Measured lag at d4 to descent waypoint 57, then archived waypoints 58–62.
D4_TAPS = ((ELBOW, -3), (ELBOW, -3), (ELBOW, -3), (ELBOW, -1),
           ('shoulder_lift', 3), ('shoulder_lift', 3), ('wrist_flex', -3),
           ('shoulder_lift', 3), ('shoulder_lift', 3))


def descent_goals(start):
    goal = dict(start)
    for joint, change in D4_TAPS:
        goal = goal | {joint: goal[joint] + change}
        yield goal


def in_tracking_box(measured, center):
    return all(abs(measured[j] - center[j]) <= (3 if j == 'gripper' else 8) for j in JOINTS)



def checked_origin(report, *, descent=False):
    certificate = report['elbow_tap']
    origin = certificate['origin']
    if (set(origin) != set(JOINTS) or any(type(v) is not int for v in origin.values())
            or report['clearance']['clear'] is not True or report['clearance']['minima']['arm_board']['gap_mm'] < 1
            or certificate['eight_tick_boxes'] != 23 or certificate['minimum'] != origin[ELBOW]-11
            or certificate['maximum'] != origin[ELBOW]+11):
        raise ValueError('Missing or inconsistent elbow clearance certificate')
    if descent:
        segment = report['d4_descent']
        if (segment['goals'] != list(descent_goals(origin)) or segment['tracking_ticks'] != [8]*len(D4_TAPS)
                or segment['matched_stall_neighborhood'] is not True):
            raise ValueError('D4 path or tracking certificate mismatch')
    return origin


def in_sweep(pose, origin):
    return all(abs(pose[j] - origin[j]) <= (11 if j == ELBOW else 2) for j in JOINTS)


def permits_probe(previous, requested, measured, origin, limit):
    return (limit == 8 and all(in_sweep(pose, origin) for pose in (previous, requested, measured))
            and all(previous[j] == requested[j] for j in JOINTS if j != ELBOW)
            and 0 < previous[ELBOW] - requested[ELBOW] <= 3
            and 0 <= measured[ELBOW] - previous[ELBOW] <= limit
            and limit < measured[ELBOW] - requested[ELBOW] <= limit + 3)


def hover_steps(report, origin, *, pickup=False):
    if pickup:
        hover = report['pickup_approach']
        if (hover['origin'] != origin or (hover['kind'],hover['square'],hover['yaw_deg']) != ('knight','d4',90)
                or hover['centered'] is not True or hover['modeled_endpoint_mm'][2] < hover['entry_height_mm']
                or hover['entry_height_mm'] != 28 or hover['modeled_endpoint_mm'][2] >= hover['start_mm'][2]
                or sum((x-y)**2 for x,y in zip(hover['modeled_endpoint_mm'][:2],hover['preclose_target_mm'][:2],strict=True)) > .5**2):
            raise ValueError('Invalid open-jaw d4 knight approach')
    else:
        hover = report['ruler_hover']
        if (hover['target_mm'][2] != 60
                or sum((x-y)**2 for x,y in zip(hover['modeled_endpoint_mm'],hover['target_mm'],strict=True)) > .5**2):
            raise ValueError('Invalid d4 ruler hover target')
    goals = hover['goals']
    if (not 4 <= len(goals) <= (240 if pickup else 100) or hover['tracking_ticks'] != [8]*len(goals)
            or hover['clearance']['clear'] is not True or hover['clearance']['minima']['arm_board']['gap_mm'] < 1):
        raise ValueError('Invalid d4 approach route certificate')
    previous = origin
    steps = []
    for goal in goals:
        if set(goal) != set(origin) or any(type(v) is not int for v in goal.values()):
            raise ValueError('Malformed hover waypoint')
        changes = [(j,goal[j]-previous[j]) for j in origin if goal[j] != previous[j]]
        if len(changes)!=1:
            raise ValueError('Hover waypoint must move one joint')
        joint,delta = changes[0]
        if joint in ('gripper','wrist_roll') or abs(delta)>3 or (joint==ELBOW and len(steps)>=3):
            raise ValueError('Hover waypoint exceeds the screened test')
        steps.append((joint,delta))
        previous=goal
    if steps[:3] != [(ELBOW,-3)]*3:
        raise ValueError('Missing screened elbow entry')
    return steps


def entry_tracking_boxes(report):
    """Intersect each screened box with the live entry controller's tracking limits."""
    boxes = {}
    for goal, certificate in zip([report['origin'], *report['goals']], report['certified'], strict=True):
        if type(certificate) is int and certificate in (6, 8):
            limits = dict.fromkeys(JOINTS, certificate)
        elif (report.get('segment') in ('lower-two-mm','two-checkpoints','finish-checkpoint') and isinstance(certificate, dict)
              and set(certificate) == set(JOINTS)-{'gripper'}
              and all(type(v) is int and v in (3, 6, 8) for v in certificate.values())):
            limits = certificate
        else:
            raise ValueError('Missing d4 entry tracking box')
        boxes[tuple(goal[j] for j in JOINTS)] = {
            j: min(limits.get(j, 3), 6 if j in ('shoulder_lift', 'wrist_flex') else 3) for j in JOINTS}
    return boxes


def entry_steps(report):
    """Validate the short descent at the side-view-confirmed d4 knight pose."""
    origin, goals = report['origin'], report['goals']
    points = report['path_mm']
    if (set(origin) != set(JOINTS) or not all(type(v) is int for v in origin.values())
            or not 1 <= len(goals) <= (24 if report.get('segment') == 'two-checkpoints' else 16) or len(points) != 1 + len(goals)
            or len(report['certified']) != len(points)
            or report['nominal']['clear'] is not True
            or any(report['nominal']['minima'][name]['gap_mm'] < 1 for name in ('arm_board', 'arm_target'))):
        raise ValueError('Missing d4 entry clearance certificate')
    entry_tracking_boxes(report)
    if not all(len(xyz) == 3 and all(map(math.isfinite, xyz)) for xyz in points):
        raise ValueError('Invalid entry geometry')
    start_z, end_z = points[0][2], points[-1][2]
    two = report.get('segment') == 'two-checkpoints'
    finish = report.get('segment') == 'finish-checkpoint'
    lower = two or finish or report.get('segment') == 'lower-two-mm'
    if two:
        index = report['inspection_index']
        if type(index) is not int or not 1 <= index < len(goals):
            raise ValueError('Missing d4 inspection waypoint')
        middle_z = points[index][2]
        valid_height = (23.5 <= start_z <= 24.7 and 1.75 <= start_z-middle_z <= 2.25
                        and 1.75 <= middle_z-end_z <= 2.25 and 3.8 <= start_z-end_z <= 4.2)
        floor, ceiling = start_z-4.25, start_z+.25
        if report.get('resume_checkpoints') is True:
            valid_height = (22.25 <= start_z <= 23.1 and 21.75 <= middle_z <= 22.25
                            and start_z-middle_z >= .25 and 20.0 <= end_z <= 20.5)
            floor = 19.95
    elif finish:
        valid_height = (20.7 <= start_z <= 21.6 and 20.15 <= end_z <= 20.5 and .25 <= start_z-end_z <= 1.4)
        floor, ceiling = 20.0, start_z+.25
    elif lower:
        valid_height = (25.5 <= start_z <= 26.7 or 27.5 <= start_z <= 28.7) and 1.8 <= start_z-end_z <= 2.2
        floor, ceiling = start_z-2.25, start_z+.25
    else:
        valid_height = 30 <= start_z <= 31.2 and 28 <= end_z <= 28.3
        floor, ceiling = 27.9, start_z+.1
    if not valid_height or any(math.dist(p[:2], points[0][:2]) > .6 or not floor <= p[2] <= ceiling for p in points):
        raise ValueError('D4 entry route leaves the short vertical corridor')
    steps = []
    previous = origin
    for goal in goals:
        if set(goal) != set(origin) or not all(type(v) is int for v in goal.values()):
            raise ValueError('Malformed entry waypoint')
        changes = [(j, goal[j]-previous[j]) for j in JOINTS if goal[j] != previous[j]]
        if len(changes) != 1 or changes[0][0] not in ('shoulder_lift', 'wrist_flex') or abs(changes[0][1]) > 3:
            raise ValueError('Entry permits only small lift and wrist-flex taps')
        steps.extend(changes)
        previous = goal
    if lower:
        if [j for j,_ in steps] != ['wrist_flex','shoulder_lift']*(len(steps)//2):
            raise ValueError('Expected wrist compensation before each lift tap')
        if any(change >= 0 if joint == 'wrist_flex' else change <= 0 for joint,change in steps):
            raise ValueError('Unexpected direction for lower descent')
    return steps


def lateral_steps(report):
    import math
    origin = report['origin']
    joint = 'shoulder_pan'
    travel = report['pan_ticks']
    delta = report['delta_mm']
    if (set(origin)!=set(JOINTS) or any(type(v) is not int for v in origin.values())
            or type(travel) is not int or not 1<=abs(travel)<=16 or len(delta)!=3
            or not all(map(math.isfinite,delta)) or not 1<=math.hypot(*delta[:2])<=2.25
            or abs(delta[2])>.1 or report['wrist_tags']<2
            or report['clearance']['clear'] is not True or report['clearance']['minima']['arm_board']['gap_mm']<1):
        raise ValueError('Invalid d4 lateral correction certificate')
    widths = report['widths']
    if len(widths)!=abs(travel)+1 or not all(
            (type(b) is int and b in (6,8)) or (isinstance(b,dict) and set(b)==set(JOINTS)-{'gripper'}
            and all(type(v) is int and 3<=v<=8 for v in b.values())) for b in widths):
        raise ValueError('Lateral corridor lacks a three-tick clearance box')
    steps = []
    previous = origin
    for goal in report['goals']:
        change = goal[joint]-previous[joint]
        if (type(goal[joint]) is not int or goal != origin | {joint:goal[joint]}
                or not 1 <= change*(1 if travel>0 else -1) <= 3):
            raise ValueError('Lateral test permits only small pan taps')
        steps.append((joint,change))
        previous=goal
    if sum(amount for _,amount in steps)!=travel:
        raise ValueError('Lateral plan and clearance sweep disagree')
    return steps


def bounded_probe_steps(start, origin, steps, *, absolute):
    """Split a first-axis seed offset inside the checked edge; keep the exact absolute endpoint."""
    nominal, held = dict(origin), dict(start)
    for joint, delta in steps:
        next_nominal = nominal | {joint: nominal[joint]+delta}
        endpoint = next_nominal[joint] if absolute else held[joint]+delta
        while held[joint] != endpoint:
            amount = max(-3, min(3, endpoint-held[joint]))
            held = held | {joint: held[joint]+amount}
            yield joint, amount, held, nominal, next_nominal
        nominal = next_nominal


class PredictedEntryDrift(RuntimeError):
    """An unsent shoulder tap could leave the lateral corridor."""


def run_probe(controller, origin, *, descent=False, hover=None, pickup=False, lateral_height=None, pan_limit=3, entry_point=None, lower_two_mm=False, entry_report=None, offer_end_handoff=False):
    from manipulation.controller.supervised_transfer import send_raw

    keys = controller.arm.operator
    result = dict(outcome='stopped', writes=[], probe_sent=False)
    previous_poll = time.monotonic()
    centers = [origin]
    route_test = descent or hover is not None

    boxes = entry_tracking_boxes(entry_report) if entry_report is not None else None
    target_z = entry_point(entry_report['goals'][-1])[2] if lower_two_mm and entry_report is not None else None

    inspection_goal = None
    if entry_report is not None and entry_report.get('segment') == 'two-checkpoints':
        inspection_goal = entry_report['goals'][entry_report['inspection_index']-1]
    inspection_z = entry_point(inspection_goal)[2] if inspection_goal else None
    inspected_height = None
    finishing = bool(entry_report and entry_report.get('segment') == 'finish-checkpoint')
    resuming = bool(inspection_goal and entry_report.get('resume_checkpoints') is True)

    def inside(pose, center):
        if boxes is not None:
            limits = boxes[tuple(center[j] for j in JOINTS)]
            return all(abs(pose[j]-center[j]) <= limits[j] for j in JOINTS)
        if entry_point is not None:
            return all(abs(pose[j]-center[j]) <= (6 if j in ('shoulder_lift', 'wrist_flex') else 3) for j in JOINTS)
        if lateral_height is not None:
            return all(abs(pose[j]-center[j]) <= (pan_limit if j=='shoulder_pan' else 3) for j in JOINTS)
        return in_tracking_box(pose, center)

    initial_height = lateral_height(origin) if lateral_height is not None else None

    entry_start = entry_point(origin) if entry_point is not None else None

    powered_entry_start = None

    def check_entry_position(raw, *, predicted=False):
        if entry_point is None:
            return
        xyz = entry_point(raw)
        references = [entry_start] if powered_entry_start is None else [entry_start, powered_entry_start]
        depth_limit = 2.5 if lower_two_mm else 2.9
        if inspected_height is not None:
            depth_limit = 4.5
            if inspected_height - xyz[2] > 2.5:
                raise RuntimeError('Second descent would exceed its depth limit')
        if resuming or finishing:
            stage_z = target_z if finishing or inspected_height is not None else inspection_z
            if xyz[2] < stage_z-.5:
                raise RuntimeError('Resumed descent exceeds the current checkpoint floor')
        if any(math.dist(xyz[:2], ref[:2]) > 1.0 or not -.5 <= ref[2]-xyz[2] <= depth_limit
               for ref in references):
            if predicted and all(-.5 <= ref[2]-xyz[2] <= depth_limit for ref in references):
                raise PredictedEntryDrift('Predicted shoulder advance with current wrist would leave the d4 descent corridor')
            raise RuntimeError('Fingertip left the d4 entry descent corridor')

    def poll():
        nonlocal previous_poll
        time.sleep(max(0., previous_poll + PERIOD - time.monotonic()))
        event = keys.event(0)
        if event in ('stop', 'input-closed'):
            raise InterruptedError('Operator stopped the test')
        controller.feedback()
        now = time.monotonic()
        if now - previous_poll > .3:
            raise RuntimeError('Probe feedback deadline exceeded')
        previous_poll = now
        measured = dict(controller.raw_measured)
        if not (any(inside(measured, c) for c in centers) if route_test else in_sweep(measured, origin)):
            raise RuntimeError('Feedback left the screened pose interval')
        check_entry_position(measured)
        if lateral_height is not None and abs(lateral_height(measured)-initial_height)>1:
            raise RuntimeError('Fingertip height deviated by more than 1 mm during lateral test')
        return measured, event

    def pause_before_shoulder(measured, nominal, next_nominal, goal):
        # No command has been sent for the rejected tap. Hold the last checked
        # command. Feedback faults and actual motion outside the box still stop.
        held = dict(controller.raw(controller.goal))
        anchor = dict(measured)
        wrist = 'wrist_flex'
        drift = controller.arm.recovery.drift_ticks
        if not inside(held, nominal) or not inside(anchor, nominal):
            raise RuntimeError('No verified pose for the powered pause')
        prior_wrist = anchor[wrist]
        keys.terminal.discard_pending()
        keys.notify('Shoulder tap withheld. Holding here with power on. '
                    'Enter resumes when tracking clears. J takes manual control on this connection. '
                    'S stops. Choose within 60 seconds.')
        controller.emit('d4_tracking_paused', raw=anchor, held_goal=held, withheld=goal)
        deadline = time.monotonic()+60
        was_ready = False
        while time.monotonic() < deadline:
            measured, event = poll()
            if (controller.raw(controller.goal) != held or not inside(measured, nominal)
                    or any(abs(measured[j]-anchor[j]) > drift for j in JOINTS if j != wrist)
                    or abs(measured[wrist]-prior_wrist) > drift
                    or not min(anchor[wrist]-drift, held[wrist]) <= measured[wrist] <= max(anchor[wrist]+drift, held[wrist])):
                raise RuntimeError('Tracking pause lost its verified hold')
            prior_wrist = measured[wrist]
            if event == 'setup_jog' and controller.emit('d4_manual_takeover', raw=measured, held_goal=held):
                return measured, True
            try:
                check_entry_position(measured | {'shoulder_lift': goal['shoulder_lift']+2}, predicted=True)
                ready = inside(measured, next_nominal)
            except PredictedEntryDrift:
                ready = False
            if ready and not was_ready:
                keys.notify('Tracking clears the next screened tap. Enter to resume when clear.')
            if ready and event == 'next' and controller.emit('d4_tracking_resumed', raw=measured):
                return measured, False
            was_ready = ready
        raise RuntimeError('Powered tracking pause timed out')

    def observe_pickup(measured):
        keys.notify('Approach endpoint. Keep hands clear while both cameras record.')
        before_hold = dict(measured)
        deadline = time.monotonic() + 2
        stable_since = time.monotonic()
        while time.monotonic() < deadline:
            measured, _ = poll()
            if any(abs(measured[j]-before_hold[j])>controller.arm.recovery.drift_ticks for j in JOINTS):
                raise RuntimeError('Open-jaw endpoint drifted before the camera sample')
            if target_z is not None and abs(entry_point(measured)[2]-target_z) > .25:
                raise RuntimeError('Fingertip outside arrival band during camera hold')
            if time.monotonic()-stable_since >= .5 and controller.emit('pickup_approach_observed',raw=measured):
                result['observed_pose'] = measured.copy()
                if offer_end_handoff:
                    held = dict(controller.raw(controller.goal))
                    endpoint = measured.copy()
                    keys.terminal.discard_pending()
                    keys.notify('Descent complete. Holding with power on. J opens the guarded jogger here. '
                                'Enter finishes the session. S stops. Choose within 60 seconds.')
                    until = time.monotonic()+60
                    while time.monotonic() < until:
                        measured, event = poll()
                        if (controller.raw(controller.goal) != held or abs(entry_point(measured)[2]-target_z) > .25
                                or any(abs(measured[j]-endpoint[j]) > controller.arm.recovery.drift_ticks for j in JOINTS)):
                            raise RuntimeError('Final powered hold drifted')
                        if event == 'setup_jog' and controller.emit('d4_manual_takeover', raw=measured, held_goal=held):
                            result['outcome'] = 'manual_takeover'
                            return result
                        if event == 'next':
                            break
                    else:
                        raise RuntimeError('Final powered hold timed out')
                result['outcome'] = 'open_jaw_approach_recorded'
                return result
        raise RuntimeError('No fresh camera pair at the open-jaw endpoint')

    try:
        start = controller.raw(controller.goal)
        keys.terminal.discard_pending()
        description = 'the short d4 descent sequence' if descent else 'up to three small elbow taps'
        if hover is not None:
            description = 'the open-jaw d4 knight approach' if pickup else 'the empty-arm 60 mm d4 hover'
        if entry_point is not None:
            description = 'the next 2 mm open-jaw descent' if lower_two_mm else 'the short open-jaw descent to 28 mm'
        if lateral_height is not None:
            description = 'the sideways pan correction only'
        if finishing:
            description = 'the remaining open-jaw descent to the 20.3 mm checkpoint'
        if inspection_goal:
            description = 'the first 2 mm descent, followed by a powered inspection'
        keys.notify('Powered hold verified. Keep the catch support clear underneath. Once the empty arm carries '
                    f'its own weight and hands are clear, press Enter for {description}. S stops.')
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            measured, event = poll()
            if max(abs(measured[j]-start[j]) for j in JOINTS) > controller.arm.recovery.drift_ticks:
                raise RuntimeError('Starting hold drifted before confirmation')
            if event == 'next' and controller.emit('elbow_probe_confirmed', raw=measured):
                break
        else:
            raise RuntimeError('Bench confirmation timed out')

        initial = dict(measured)
        if lower_two_mm:
            powered_entry_start = entry_point(initial)
        steps = D4_TAPS if descent else ((ELBOW, -3),)*3
        if hover is not None:
            steps = hover
        sequence = bounded_probe_steps(start, origin, steps, absolute=hover is not None)
        for number, (joint, delta, goal, nominal, next_nominal) in enumerate(sequence, 1):
            if inspection_goal and inspected_height is None and result['writes']:
                height = entry_point(measured)[2]
                if abs(height-inspection_z) <= .25:
                    centers = [nominal]
                    before_hold = dict(measured)
                    held = controller.raw(controller.goal)
                    if not inside(measured, nominal) or not inside(held, nominal):
                        raise RuntimeError('Intermediate hold outside its tracking box')
                    deadline = time.monotonic()+60
                    stable_since = time.monotonic()
                    marked = False
                    while time.monotonic() < deadline:
                        measured, event = poll()
                        if (controller.raw(controller.goal) != held or abs(entry_point(measured)[2]-inspection_z) > .25
                                or any(abs(measured[j]-before_hold[j]) > controller.arm.recovery.drift_ticks for j in JOINTS)):
                            raise RuntimeError('Intermediate powered hold drifted')
                        if not marked and time.monotonic()-stable_since >= .5:
                            marked = controller.emit('d4_inspection_hold', raw=measured, held_goal=held)
                            if marked:
                                keys.terminal.discard_pending()
                                keys.notify('Inspect both pads with hands clear. If both clear the stationary knight, '
                                            'press Enter to continue in this powered session. S stops.')
                        elif marked and event == 'next':
                            inspected_height = entry_point(measured)[2]
                            controller.emit('d4_inspection_confirmed', raw=measured)
                            break
                        if not marked and time.monotonic()-stable_since >= 2:
                            raise RuntimeError('No fresh camera pair at intermediate inspection')
                    else:
                        raise RuntimeError('Intermediate inspection timed out')
                elif nominal == inspection_goal or height < inspection_z-.25:
                    raise RuntimeError('Intermediate inspection height missed')
            if (not inspection_goal or inspected_height is not None) and target_z is not None and result['writes'] and abs(entry_point(measured)[2]-target_z) <= .25:
                centers = [nominal]
                if not inside(measured, nominal):
                    raise RuntimeError('Arrival outside the last screened hold box')
                result.update(initial=initial, final=measured, final_goal=controller.raw(controller.goal),
                              measured_arrival=True)
                return observe_pickup(measured)
            if route_test:
                if not inside(measured, nominal) or not inside(goal, next_nominal):
                    raise RuntimeError('Next tap leaves the screened d4 interval')
                if entry_point is not None:
                    check_entry_position(goal)
                    if lower_two_mm and joint == 'shoulder_lift':
                        # Previous d4 trace reached two ticks beyond the lift goal
                        # while wrist compensation lagged. Test that pose before sending.
                        settle_deadline = time.monotonic()+.9
                        while True:
                            try:
                                check_entry_position(measured | {joint: goal[joint]+2}, predicted=True)
                                break
                            except PredictedEntryDrift:
                                if not (inspection_goal or finishing):
                                    raise
                                if (not (resuming or finishing) or time.monotonic() >= settle_deadline
                                        or measured['wrist_flex'] <= controller.raw(controller.goal)['wrist_flex']):
                                    measured, takeover = pause_before_shoulder(measured, nominal, next_nominal, goal)
                                    if takeover:
                                        result.update(outcome='manual_takeover', observed_pose=measured)
                                        return result
                                    break
                            # Keep the last command latched and all live guards active.
                            measured, _ = poll()
                            if not inside(measured, nominal):
                                raise RuntimeError('Wrist settle left the current tracking box')
                    if boxes is not None and not inside(measured, next_nominal):
                        raise RuntimeError('Next tap would exceed its waypoint tracking box')
                    if abs(measured[joint]-goal[joint]) > 6:
                        raise RuntimeError('Entry tap exceeds certified six-tick lead')
                if entry_point is None and lateral_height is None and joint != ELBOW and measured[ELBOW] >= initial[ELBOW]:
                    raise RuntimeError('No measured elbow progress before the next descent axis')
                centers = [nominal, next_nominal]
            elif not in_sweep(goal, origin):
                raise RuntimeError('Next tap lies outside the screened test')
            lead = (goal[joint] - measured[joint]) * (1 if delta > 0 else -1)
            extended = joint == ELBOW and lead > controller.elbow_tracking_ticks
            if extended and result['probe_sent']:
                raise RuntimeError('The segment would require a second extended elbow tap')
            before = measured[joint]
            send_raw(controller, goal, measured, probe_origin=origin if extended else None)
            sent = controller.last_send
            tap = dict(number=number, joint=joint, before=before, goal=goal[joint], lead=lead, samples=[])
            result['writes'].append(tap)
            result['probe_sent'] |= extended
            while True:
                measured, _ = poll()
                elapsed = time.monotonic() - sent
                pos = measured[joint]
                tap['samples'].append(dict(seconds=elapsed, position=pos))
                progress = (pos-before) * (1 if delta > 0 else -1)
                if progress < -controller.arm.recovery.drift_ticks:
                    raise RuntimeError(f'{joint} moved away from the commanded direction')
                if elapsed >= (.9 if extended else .3):
                    break
            nominal = next_nominal
            if extended:
                followed = progress >= 1 and abs(measured[joint]-goal[joint]) <= 8
                if not followed or not route_test:
                    result['outcome'] = 'followed' if followed else 'no_follow'
                    break
        else:
            if hover is not None:
                centers = [nominal]
                result.update(initial=initial, final=measured, final_goal=goal)
                if pickup:
                    if inspection_goal and inspected_height is None:
                        raise RuntimeError('Intermediate inspection was not confirmed')
                    return observe_pickup(measured)
                keys.terminal.discard_pending()
                keys.notify('RULER HOLD. Read the height of the fixed fingertip from the board surface now. '
                            'Keep the ruler and hands clear. Remember the reading and uncertainty, then press Enter. '
                            'S stops. The hold ends in 45 seconds.')
                before_hold = dict(measured)
                deadline = time.monotonic() + 45
                while time.monotonic() < deadline:
                    measured, event = poll()
                    if any(abs(measured[j]-before_hold[j])>controller.arm.recovery.drift_ticks for j in JOINTS):
                        raise RuntimeError('Ruler hold moved before the operator marked the reading')
                    if event=='next' and controller.emit('ruler_hover_marked',raw=measured):
                        result.update(outcome='ruler_hold_marked', ruler_pose=measured)
                        break
                else:
                    raise RuntimeError('Ruler hold timed out')
            elif descent:
                result.update(initial=initial, final=measured, final_goal=goal)
                result['outcome'] = ('segment_followed' if in_tracking_box(measured, nominal)
                                     and measured[ELBOW] < initial[ELBOW]
                                     and measured['shoulder_lift'] > initial['shoulder_lift']
                                     else 'segment_progress_incomplete')
            else:
                result['outcome'] = 'ordinary_taps_only'
    except (OSError, RuntimeError, ValueError, KeyboardInterrupt) as exc:
        result['reason'] = str(exc) or 'Test interrupted'
    return result
