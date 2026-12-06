"""Plan a vertical retreat followed by a high approach to d4 in the observed board frame."""
import math
import time

import numpy as np
from scipy.optimize import least_squares

from manipulation.calibration import arm_from_model, arm_to_model
from robot_calibration.collection.collect_robot_calibration import check_positions
from robot_calibration.collection.start_registration import BENCH_CELL_PITCH_M, ROOT, board_landmark, level_pose, load, median_fit
from robot_calibration.kinematics import fixed_tip_point, gripper_link_pose


# Indices count grid pitches from the a1-side outer board corner.
VALIDATION_HOVERS = {
    1: ('d4/e4/d5/e5', 4, 4, 60),
    2: ('f4/g4/f5/g5', 6, 4, 92),
    3: ('f6/g6/f7/g7', 6, 6, 60),
    # Rounded fixed-tip FK heights from e4-f4-e4-1795325443461197397:
    # e4 passive_start_verified and last feedback before f4_supported confirmation.
    4: ('e4 center', 4.5, 3.5, 14.2),
    5: ('f4 center', 5.5, 3.5, 13.2),
}


def plan(ik, initial, observations, limits, *, raise_only=False, validation=None, transfer=None):
    board = level_pose(median_fit(observations)['q'])
    board_from_base = np.linalg.inv(board)
    provenance = {}
    if transfer is not None:
        if tuple(transfer) not in (('e4','f4'), ('f4','e4')):
            raise ValueError('Supported planner transfer is e4 to f4 or its reverse')
        fit = ROOT/'board23-tip-analysis/filtered/results.json'
        tip = fixed_tip_point(load(fit))
        provenance = dict(transfer=list(transfer), fit_source=str(fit), point_gripper_link_mm=(tip[:3]*1000).tolist())
    elif validation is not None:
        target_name, file_index, rank_index, height_mm = VALIDATION_HOVERS[validation]
        path = ROOT/'board23-tip-analysis/filtered/results.json'
        tip = fixed_tip_point(load(path))
        provenance = dict(validation_trial=validation, intersection=target_name,
                          fit_source=str(path), point_gripper_link_mm=(tip[:3] * 1000).tolist())
    else:
        tip = fixed_tip_point(load(ROOT / 'calibration-delivery-20261119/post-reseat-three-contact-tip.json'))

    def point(q):
        return (board_from_base @ gripper_link_pose(ik.robot, q) @ tip)[:3]

    q = np.array(arm_to_model(ik.profile, initial))
    pitch, roll = sum(q[1:4]), q[4]
    start = point(q)
    high = start.copy()
    high[2] = start[2] + .003 if raise_only else max(.090, start[2])
    segments = [('raise', start, high)]
    end = high
    if transfer is not None:
        # Carry the grasp offset with the piece across one file on a clear rank.
        end = start + np.array([BENCH_CELL_PITCH_M[0] * (1 if transfer[1]=='f4' else -1), 0., 0.])
        high = start + np.array([0., 0., .003])
        above = end + (high - start)
        segments = [('raise', start, high), ('carry', high, above), ('lower_to_hover', above, end)]
    elif validation is not None:
        end = np.r_[np.asarray(BENCH_CELL_PITCH_M) * [file_index, rank_index], height_mm / 1000]
        high[2] = max(high[2], end[2])
        above = np.r_[end[:2], high[2]]
        segments.append(('approach', high, above))
        if validation in (4, 5):
            checkpoint = end + np.array([0., 0., .005])
            segments.extend([('descend_to_checkpoint', above, checkpoint), ('descend', checkpoint, end)])
        elif above[2] > end[2]:
            segments.append(('descend', above, end))
    elif not raise_only:
        end = board_landmark('d4', BENCH_CELL_PITCH_M, high[2] + .002)[:3]
        segments.append(('approach', high, end))
    phases = {}
    for name, a, b in segments:
        commands = []
        for frac in np.linspace(0, 1, max(1, math.ceil(np.linalg.norm(b-a)/.001))+1)[1:]:
            desired = a + frac*(b-a)
            def residual(x):
                return np.r_[1000*(point(np.r_[x,roll])-desired), .25*(sum(x[1:4])-pitch), .1*(x-q[:4])]
            fit = least_squares(residual,q[:4],bounds=(ik.robot.lo[:4]+np.deg2rad(5),ik.robot.hi[:4]-np.deg2rad(5)))
            next_q = np.r_[fit.x,roll]
            if not fit.success or np.linalg.norm(point(next_q)-desired) > .0003:
                raise ValueError(f'Unreachable {name} waypoint {desired} from {start}, residual {fit.fun}, angles {np.rad2deg(next_q)}')
            steps = max(1, math.ceil(max(abs(np.rad2deg(next_q-q)))/.20))
            for angles in np.linspace(q,next_q,steps+1)[1:]:
                xyz = point(angles)
                if xyz[2] < min(point(q)[2], desired[2])-.00005 or ik.robot.margin(angles)<=0:
                    raise ValueError('Hover path leaves the modeled height or joint range')
                hw = arm_from_model(ik.profile,angles) | {k:initial[k] for k in ('wrist_roll','gripper')}
                check_positions(hw,limits)
                commands.append(hw)
            q = next_q
        phases[name] = commands
    return dict(**provenance, square=transfer[1] if transfer else None if raise_only or validation is not None else 'd4', reference='fixed fingertip', start_board_m=start.tolist(),
                raised_board_m=high.tolist(), target_board_m=end.tolist(), phases=phases)


# Wrist roll and jaw are held throughout this experiment.
TRACKED = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex')


def corrected_tick(target, measured, written, tracking_ticks=8):
    if measured == target:
        return written
    candidate = written + (1 if target > measured else -1)
    return candidate if abs(candidate - measured) <= tracking_ticks else written


def feedback_goal(desired, actual, latched, *, elbow_tracking_ticks=8, hold_pan=False):
    """Increment the last goal toward the measured error, retaining its load bias."""
    result = dict(latched)
    for joint in TRACKED:
        if hold_pan and joint == 'shoulder_pan':
            continue
        limit = elbow_tracking_ticks if joint == 'elbow_flex' else 8
        result[joint] = corrected_tick(desired[joint], actual[joint], latched[joint], limit)
    return result

def suppress_closing_corrections(target, previous, measured, written, requested):
    """Retain the latched goal while measured motion is closing waypoint error."""
    skipped = []
    for joint in TRACKED:
        error = target[joint] - measured[joint]
        closing = abs(error) < abs(target[joint] - previous[joint])
        if requested[joint] != written[joint] and closing and error * (written[joint] - measured[joint]) > 0:
            requested[joint] = written[joint]
            skipped.append(joint)
    return skipped


def carry_height_goal(ik, measured, tip, actual, written):
    """Choose the upward shoulder tick at this measured pose; retain load bias."""
    joint = 'shoulder_lift'
    tick_deg = 360 / 4095
    minus, plus = [(ik.pose(dict(measured, shoulder_lift=measured[joint] + sign*tick_deg)) @ tip)[2]
                   for sign in (-1, 1)]
    if not np.isfinite([minus, plus]).all() or abs(plus-minus) < 1e-8:
        raise RuntimeError('Cannot resolve an upward shoulder correction at the measured pose')
    direction = 1 if plus > minus else -1
    goal = dict(written)
    goal[joint] = corrected_tick(actual[joint]+direction, actual[joint], written[joint])
    return goal


def run_hover(hover_plan, controller, ik, cycle, confirm, log, positions, *, validation, raise_only):
    """Execute a reviewed empty-arm validation path using the caller's bus owner."""
    if validation is not None:
        target_name, _, _, height = VALIDATION_HOVERS[validation]
    confirm('raise_ready', 'Enter for the 3 mm raise only. S stops.' if raise_only else
            'Enter to raise the empty gripper vertically from its current pose. S stops.')
    def validation_endpoint_close(actual):
        if any(abs(desired[j] - actual[j]) > 2 for j in TRACKED):
            return False
        measured_tip = (ik.pose(controller.measured) @ tip)[:3]
        return np.linalg.norm(measured_tip - planned_tip) <= .001

    def correct(*, hold_pan=False, settling=False):
        measured_ticks = positions()
        if settling and validation_endpoint_close(measured_ticks):
            return 0

        latched = controller.raw(controller.goal)
        requested = feedback_goal(desired, measured_ticks, latched,
                                  elbow_tracking_ticks=controller.elbow_tracking_ticks, hold_pan=hold_pan)
        goal = controller.apply_raw_arm_goal(requested, latched)
        if goal is not None:
            log('command', dict(command=goal, phase=phase, desired_ticks=desired,
                                measured_ticks=measured_ticks, written_ticks=requested))
        error = max(abs(measured_ticks[j] - desired[j]) for j in TRACKED)
        return max(1, error) if settling else error

    for phase, commands in hover_plan['phases'].items():
        if phase == 'approach':
            target = hover_plan.get('intersection', 'd4')
            confirm('lateral_clear', f'Verify gripper clearance across to {target}. Enter to traverse. S stops.',
                    maintain=lambda: correct(hold_pan=True, settling=validation is not None))
        if phase == 'descend_to_checkpoint':
            confirm('near_board_path_clear', f'Check the empty vertical path. Enter to descend to '
                    f'{height + 5:g} mm above the board. S stops.',
                    maintain=lambda: correct(hold_pan=True, settling=True))
        if phase == 'descend' and validation in (4, 5):
            confirm('near_board_checkpoint', f'Measure the fixed tip at {height + 5:g} mm and inspect '
                    'both pads. Enter only after verifying the remaining 5 mm descent is clear. S stops.',
                    maintain=lambda: correct(hold_pan=True, settling=True))
        elif phase == 'descend':
            confirm('descent_clear', f'Check the vertical path over {target_name}. Enter to lower to the '
                    f'{height} mm hover. S stops.', maintain=lambda: correct(hold_pan=True, settling=True))
        for index, command in enumerate(commands):
            intermediate = index + 1 < len(commands)
            desired = controller.raw(command)
            settling = validation is not None and not intermediate
            if settling:
                tip = fixed_tip_point(hover_plan)
                planned_tip = (ik.pose(command) @ tip)[:3]
            consecutive = 0
            until = time.monotonic() + 3
            best_error = None
            while True:
                cycle()
                error = correct(settling=settling)
                consecutive = consecutive + 1 if error == 0 else 0
                if consecutive >= (3 if settling else 1) or (intermediate and error <= 8):
                    break
                if best_error is None or error < best_error:
                    best_error = error
                    until = time.monotonic() + 3
                if time.monotonic() >= until:
                    raise RuntimeError(f'Measured pose stalled during {phase}: measured {positions()}, '
                                       f'written {controller.raw(controller.goal)}, desired {desired}')
        log('measured_phase_endpoint', dict(phase=phase, desired_ticks=desired,
                                            measured_ticks=positions(), written_ticks=controller.raw(controller.goal)))
    if raise_only:
        print(f'Elbow planned {desired["elbow_flex"]}, written {controller.raw(controller.goal)["elbow_flex"]}, '
              f'measured {positions()["elbow_flex"]} ticks.', flush=True)
        confirm('raise_only_inspection', 'Holding the final raise command. Inspect the actual rise. '
                'Enter to finish in supervised recovery. S stops.', maintain=correct)
        return
    if validation is not None:
        confirm('tip_validation_inspection', f'Holding over {target_name}. Measure the fixed fingertip '
                f'XY offsets and height above the board. After measuring, support the arm, then enter '
                'to end the session in supervised recovery. S stops.',
                maintain=lambda: correct(hold_pan=True, settling=True))
        return
    confirm('d4_hover_inspection', 'Holding the planned d4 hover. Inspect the fixed fingertip over d4. '
            'Enter to finish in supervised recovery; S to stop.', maintain=lambda: correct(hold_pan=True))
    return
