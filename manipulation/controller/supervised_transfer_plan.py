"""Generate one geometry-checked hardware phase from current encoders and board registration."""
import json
import math
import sys
from itertools import chain, product
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from manipulation import board_clearance as planner
from manipulation.piece_profiles import round_trip_profile
from manipulation.calibration import jaw_gap_m
from robot_calibration.collection.start_registration import level_pose, median_fit
from manipulation.controller.supervised_transfer import (
    APPROACH_TRACK_TICKS, APPROACH_TRIM_TICKS, ARM_TAP_TICKS, D4_GRASP_ACCEPT_M, D4_HOVER_RADIUS_M,
    FREE_TRAVEL_RADIUS_M, WITHDRAW_TRAVEL_RADIUS_M, B5_CENTER_RADIUS_M, B5_HEADING_TOL_DEG, B5_HOVER_GAP_M, B5_KNIGHT_FILE_BIAS_M,
    B5_RELEASE_MAX_HEIGHT_M, B5_RELEASE_MIN_HEIGHT_M, B5_RELEASE_RADIUS_M, B5_TAP_EXTRA_TICKS, JAW_TAP_TICKS,
    KNIGHT_PICKUP, KNIGHT_PLACE, OBSERVATION_PHASES, OPENING_TRACK_TICKS, POST_LIFT_PHASES, TEST_LIFT_RISE_M,
    TRACK_TICKS, descent_box_covers, knight_heading_deg, landing_hold, tap_response_edge, travel_radius_covers, withdrawal_span,
)
from robot_calibration.records import ARM, JOINTS, read_json

ARM_BOARD_MARGIN_MM = 1.
WITHDRAW_MARGIN_MM = .5  # Board clearance during withdrawal.
PIECE_MARGIN_MM = 1000 * planner.PIECE_CLEARANCE_M
EMPTY_TRAVEL_PHASES = ('reference-start', 'approach', 'pickup-hover')
DESCENT_PHASES = (planner.PICKUP_ELBOW_ENTRY, 'pickup-descent')


def rook_opening_ticks(profile, calibration):
    """Use the narrower measured pad section, 5 mm back from the fixed tip."""
    measurements = read_json(Path(__file__).resolve().parents[2] / 'robot_calibration/configs/physical_measurements.json')
    width = measurements['pieces']['rook']['base_ring_diameter_mm']
    motor = calibration['gripper']
    low, high = motor['range_min'], motor['range_max']
    if motor['drive_mode'] != 0 or high <= low:
        raise ValueError('Unsupported opening calibration')
    domain = profile['gripper_geometry']['post_reseat_opening_map']['candidate']['normalized_domain']
    ticks = []
    for tick in range(low, high + 1):
        normalized = (tick - low) * 100 / (high - low)
        if domain[0] <= normalized <= domain[1]:
            gap = 1000 * jaw_gap_m(profile, normalized, 5)
            if width + 2 <= gap <= width + 3:
                ticks.append(tick)
    if not ticks:
        raise ValueError('Rook opening outside the measured taped-jaw range')
    return [ticks[0], ticks[-1]]


def quantized_route(model, route, *, full_arm_taps=False):
    """Score every intermediate pose of the single-joint jogger taps."""
    exact = planner.Route(model, model.goal)
    exact.release_exit = route.release_exit
    previous = model.geo.ticks(model.goal)
    goals = []
    for phase, _, target in route.edges:
        end = model.geo.ticks(target)
        start = previous
        arm_step = ARM_TAP_TICKS if phase in EMPTY_TRAVEL_PHASES else JAW_TAP_TICKS
        count = max(1, *(math.ceil(abs(end[j] - start[j]) / (arm_step if j in ARM else JAW_TAP_TICKS))
                         for j in JOINTS))
        for step in range(1, count + 1):
            for joint in JOINTS:
                tick = round(start[joint] + (end[joint] - start[joint]) * step / count)
                if tick == previous[joint]:
                    continue
                previous = previous | {joint: tick}
                following = model.geo.command(previous)
                exact.edges.append((phase, exact.q, following))
                exact.q = following
                goals.append(previous)
    if full_arm_taps and goals:
        return full_descent_taps(model, exact, goals)
    return exact, goals


def full_descent_taps(model, route, goals):
    """Use full jogger taps through descent while keeping the exact pickup endpoint."""
    tapped = planner.Route(model, model.goal)
    previous = model.geo.ticks(model.goal)
    endpoint = goals[-1]
    waypoints = []
    for index, ((phase, _, _), goal) in enumerate(zip(route.edges, goals, strict=True), 1):
        for joint in ARM:
            tick = goal[joint]
            if index < len(goals):
                tick = endpoint[joint] + ARM_TAP_TICKS * round((tick - endpoint[joint]) / ARM_TAP_TICKS)
            if tick == previous[joint]:
                continue
            if abs(tick - previous[joint]) > ARM_TAP_TICKS:
                raise ValueError('Descent tap exceeds the jogger step')
            previous = previous | {joint: tick}
            following = model.geo.command(previous)
            tapped.edges.append((phase, tapped.q, following))
            tapped.q = following
            waypoints.append(previous)
    return tapped, waypoints


def before(route, allowed):
    route.edges = [edge for edge in route.edges if edge[0] in allowed]
    if not route.edges:
        raise ValueError('The planner returned an empty phase')
    route.q = route.edges[-1][2]
    return route


def approach_tracking(model, route, goals, resting, neighbors, *, phases=EMPTY_TRAVEL_PHASES, certify_stationary=False,
                      clearance_rows=None, attachment=None, jaw_ticks=TRACK_TICKS, spatial=False, held_board_floor=0., pickup_close=False, pickup_descent=False,
                      obstacle_margin_mm=ARM_BOARD_MARGIN_MM, travel_radius=FREE_TRAVEL_RADIUS_M):
    """Bound link motion and obstacle clearance about each nominal route pose."""
    world = model.world
    bullet = planner.pb
    client = {'physicsClientId': world.client}
    links = [-1, *range(bullet.getNumJoints(world.robot, **client))]
    links = [link for link in links if bullet.getCollisionShapeData(world.robot, link, **client)]
    joints = world.joints
    for joint, value in zip(joints, model.goal, strict=True):
        bullet.resetJointState(world.robot, joint, value, **client)
    local_axes = {}
    for joint, value in zip(joints, model.goal, strict=True):
        initial = Rotation.from_quat(bullet.getLinkState(world.robot, joint, computeForwardKinematics=True, **client)[5])
        bullet.resetJointState(world.robot, joint, value + .1, **client)
        moved = Rotation.from_quat(bullet.getLinkState(world.robot, joint, computeForwardKinematics=True, **client)[5])
        axis = (initial.inv() * moved).as_rotvec()
        local_axes[joint] = axis / np.linalg.norm(axis)
        bullet.resetJointState(world.robot, joint, value, **client)
    ancestors = {}
    for link in links:
        parent = link
        chain = []
        while parent != -1:
            if parent in joints:
                chain.append(parent)
            parent = bullet.getJointInfo(world.robot, parent, **client)[16]
        ancestors[link] = chain
    obstacles = [(world.board, obstacle_margin_mm / 1000)]
    if attachment is None:
        obstacles.append((world.piece, planner.PIECE_CLEARANCE_M))
    pads = {link for side in world.jaw_links for link in side} if attachment is not None or pickup_close else set()
    target_mask = planner.excluded_target_links(world) if pickup_descent else (pads if pickup_close else ())
    obstacles += [(body, planner.NEIGHBOR_MARGIN) for body in neighbors.values()]
    planner.put_piece(world, resting)
    bounds = []
    if spatial:
        # The calibrated encoder-to-angle map is affine. Use its physical
        # scale once for the route, independently of any tracking tolerance.
        ref = model.geo.ticks(model.goal)
        offset = ref | {j: ref[j]+1 for j in ARM}
        jaw_step = -1 if ref['gripper'] == model.geo.cal['gripper']['range_max'] else 1
        offset['gripper'] += jaw_step
        per_unit = dict(zip(joints, np.abs(model.geo.command(offset) - model.geo.command(ref)), strict=True))
    else:
        arm_fraction = APPROACH_TRACK_TICKS / APPROACH_TRIM_TICKS
    previous = model.geo.ticks(model.goal)
    for (phase, _, q), goal in zip(route.edges, goals, strict=True):
        moving = next((j for j in ARM if goal[j] != previous[j]), None)
        previous = goal
        if phase not in phases:
            bounds.append(0)
            continue
        if spatial:
            q = model.geo.command(goal)
            angular_error = per_unit
        else:
            plus = goal | {name: goal[name] + APPROACH_TRIM_TICKS for name in ARM}
            jaw_max = model.geo.cal['gripper']['range_max']
            plus['gripper'] += jaw_ticks if plus['gripper'] + jaw_ticks <= jaw_max else -jaw_ticks
            angular_error = dict(zip(joints, np.abs(model.geo.command(plus) - q), strict=True))
        for joint, value in zip(world.joints, q, strict=True):
            bullet.resetJointState(world.robot, joint, value, **client)
        centers, axes = {}, {}
        for joint in joints:
            state = bullet.getLinkState(world.robot, joint, computeForwardKinematics=True, **client)
            centers[joint] = np.asarray(state[4])
            axes[joint] = Rotation.from_quat(state[5]).apply(local_axes[joint])
        displacement, travel_displacement, focused_displacement = {}, {}, {}
        per_tick = {}
        focused_joint = joints[ARM.index(moving)] if moving is not None else None
        for link, chain in ancestors.items():
            corners = np.asarray(list(product(*np.asarray(bullet.getAABB(world.robot, link, **client)).T)))
            # Apply rotations from base to tip. Earlier rotations move each
            # descendant and its joint together, preserving that joint radius.
            effects = {j: angular_error[j] * np.linalg.norm(
                np.cross(corners - centers[j], axes[j]), axis=1).max() for j in chain}
            if spatial:
                per_tick[link] = [effects.get(j, 0.) for j in joints]
                continue
            displacement[link] = sum(effects.values())
            if clearance_rows is not None:
                per_tick[link] = [effects.get(j, 0.) / (jaw_ticks if j == joints[-1] else APPROACH_TRIM_TICKS)
                                  for j in joints]
            jaw = effects.get(joints[-1], 0.)
            travel_displacement[link] = (displacement[link] - jaw) * arm_fraction + jaw
            active = effects.get(focused_joint, 0.)
            focused_displacement[link] = ((displacement[link] - jaw - active) *
                                          TRACK_TICKS / APPROACH_TRIM_TICKS + jaw + active)
        # A point outside the query radius already clears every link's bound.
        reach = (travel_radius if spatial else max(displacement.values())) + 2e-5
        gaps = [(point[3], point[8] - margin - 1e-5) for body, margin in obstacles
                for point in bullet.getClosestPoints(world.robot, body, reach + margin, **client)
                if not (body == world.piece and point[3] in target_mask)]
        if clearance_rows is not None:
            closest = {}
            for link, gap in gaps:
                closest[link] = min(gap, closest.get(link, gap))
            if spatial:
                # A row bounds the travel of every point on a collision link, in
                # metres, for all combinations of joint lag in the observed span.
                metric_rows = [[min(travel_radius, closest.get(link, travel_radius)),
                                *weights] for link, weights in per_tick.items() if any(weights) or link in closest]
                certificate = {'path_rows_m': metric_rows, 'travel_row_count': len(metric_rows)}
                if travel_radius != FREE_TRAVEL_RADIUS_M:
                    certificate['travel_radius_m'] = travel_radius
                clearance_rows.append(certificate)
            else:
                clearance_rows.append([[gap, *per_tick[link]] for link, gap in closest.items()
                                       if gap <= displacement[link]])
            active_rows = clearance_rows[-1]['path_rows_m'] if spatial else clearance_rows[-1]
        if attachment is not None:
            # Treat the held knight as rigidly attached to the wrist. Its
            # displacement depends on the five arm axes, never the jaw angle.
            planner.put_piece(world, model.geo.fk(q) @ attachment)
            corners = np.asarray(list(product(*np.asarray(bullet.getAABB(world.piece, **client)).T)))
            piece = np.array([(per_unit[j] if spatial else angular_error[j] / APPROACH_TRIM_TICKS) * np.linalg.norm(
                np.cross(corners - centers[j], axes[j]), axis=1).max() for j in joints[:-1]] + [0.])
            radius = travel_radius if spatial else float(piece.sum() * APPROACH_TRIM_TICKS)
            if spatial:
                active_rows.append([travel_radius, *piece])
                clearance_rows[-1]['travel_row_count'] += 1
            for body, margin in [(world.board, held_board_floor), *((b, planner.NEIGHBOR_MARGIN) for b in neighbors.values())]:
                points = bullet.getClosestPoints(world.piece, body, radius + margin + 2e-5, **client)
                if points:
                    active_rows.append([min(pt[8] for pt in points) - margin - 1e-5, *piece])
            # Common ancestor rotations move both bodies together and cannot
            # change their relative distance. Bound the remaining axes.
            points = bullet.getClosestPoints(world.robot, world.piece, radius + reach, **client)
            for link in {pt[3] for pt in points} - pads:
                relative = piece + per_tick[link]
                for j in ancestors[link]:
                    if j in joints[:-1]:
                        relative[joints.index(j)] = 0.
                active_rows.append([min(pt[8] for pt in points if pt[3] == link)-1e-5, *relative])
        if spatial:
            bounds.append(0)  # Only older callers use per-axis tracking classifications.
            continue
        if all(gap > displacement[link] for link, gap in gaps):
            bounds.append(APPROACH_TRIM_TICKS)
        elif all(gap > travel_displacement[link] for link, gap in gaps):
            bounds.append(APPROACH_TRACK_TICKS)
        elif moving is not None and all(gap > focused_displacement[link] for link, gap in gaps):
            bounds.append(dict.fromkeys(ARM, TRACK_TICKS) | {moving: APPROACH_TRIM_TICKS})
        elif certify_stationary and moving is None and all(gap > focused_displacement[link] for link, gap in gaps):
            # With no active joint this displacement is the all-three-tick box.
            bounds.append(dict.fromkeys(ARM, TRACK_TICKS))
        else:
            bounds.append(0)
    return bounds


def certify_correction_box(model, resting, neighbors, low, high, depth=0):
    """Cover the continuous joint interval with clearance-checked subregions."""
    center = {j: (low[j] + high[j]) / 2 for j in JOINTS}
    q = model.geo.command(center)
    route = planner.Route(model, q)
    route.edges = [('grasp-correction', q, q)]
    rows = []
    approach_tracking(model, route, [center], resting, neighbors, phases={'grasp-correction'},
                      clearance_rows=rows, jaw_ticks=OPENING_TRACK_TICKS)
    if descent_box_covers(center, rows[0], low, high, jaw_ticks=OPENING_TRACK_TICKS):
        return True
    # A colliding midpoint cannot be repaired by splitting. Limit work per
    # candidate; any unresolved subregion rejects the entire candidate.
    if depth >= 5 or not rows[0] or any(row[0] <= 0 for row in rows[0]):
        return False
    widths = np.array([high[j] - low[j] for j in JOINTS])
    limiting = min(rows[0], key=lambda row: row[0] - np.dot(row[1:], widths) / 2)
    axis = JOINTS[int(np.argmax(widths * limiting[1:]))]
    cut = center[axis]
    if not low[axis] < cut < high[axis]:
        return False
    return (certify_correction_box(model, resting, neighbors, low, high | {axis: cut}, depth + 1)
            and certify_correction_box(model, resting, neighbors, low | {axis: cut}, high, depth + 1))


def setup_model(request):
    trial = request['trial']
    source, destination, kind = trial['source'], trial['destination'], trial['piece']
    registered = request['registration']
    if len(registered) != 14:
        raise ValueError('A complete fresh registration is required')
    geo, _ = planner.calibration()
    if request['calibration'] != geo.cal or request['profile'] != geo.profile:
        raise ValueError('Current motor calibration does not match the planner')
    board = np.linalg.inv(level_pose(median_fit(registered)['q']))
    bench = dict(board_from_base=board, start_ticks=request['start'], limits=request['limits'],
                 game_demo='game_total' in trial)
    variation = planner.TransferVariation(tuple(trial['offset_mm']), trial['yaw_deg'], trial['color'])
    piece_profile = None if kind == 'knight' else round_trip_profile(kind)
    return planner.setup(kind, 0., source, destination, archived_wrist=True, variation=variation, bench=bench,
                         piece_profile=piece_profile)


def plan(request):
    model = setup_model(request)
    try:
        return plan_route(model, request['trial'], request['phase'], request)
    finally:
        planner.pb.disconnect(model.world.client)


def local_travel_region(model, resting, neighbors, attachment, poses, *, subdivide=False, jog_origin=None,
                        lift_floor=None, obstacle_margin_mm=ARM_BOARD_MARGIN_MM, travel_radius=FREE_TRAVEL_RADIUS_M,
                        check_limits=False, full_budget=False, released_piece=False, pickup_descent=False):
    low = {j: min(p[j] for p in poses) for j in JOINTS}
    high = {j: max(p[j] for p in poses) for j in JOINTS}
    for j in JOINTS:
        cal = model.geo.cal[j]
        if not cal['range_min'] <= low[j] <= high[j] <= cal['range_max']:
            return None
    if (jog_origin is not None or lift_floor is not None or check_limits) and any(
            planner.bench_limit_violation(model, model.geo.command(p)) for p in (low, high)):
        return None

    def certificate(center):
        middle = model.geo.command(center)
        route = planner.Route(model, middle)
        route.edges = [('travel-clearance', middle, middle)]
        rows = []
        approach_tracking(model, route, [center], resting, neighbors, phases={'travel-clearance'},
                          clearance_rows=rows, attachment=attachment, spatial=True,
                          held_board_floor=0. if lift_floor is None else lift_floor, obstacle_margin_mm=obstacle_margin_mm,
                          travel_radius=travel_radius, pickup_descent=pickup_descent)
        return rows[0]

    if jog_origin is not None and not travel_radius_covers(jog_origin, certificate(jog_origin), low, high):
        return None

    # Six axes of persistent release lag need more subdivisions than the
    # padded previews. Bound the exact proof too, so another route can be tried.
    remaining = 4095 if full_budget else 511
    def cover(lo, hi, depth):
        nonlocal remaining
        if remaining == 0:
            return None
        remaining -= 1
        center = {j: (lo[j] + hi[j]) / 2 for j in JOINTS}
        cert = certificate(center)
        if descent_box_covers(center, cert, lo, hi):
            return [center, cert]
        if not subdivide or (depth >= 12 and not full_budget):
            return None
        if released_piece and depth == 0:
            # A colliding corner disproves this whole-box claim. This matters
            # near an open finger, where subdivisions can be very expensive.
            planner.put_piece(model.world, resting)
            if released_piece_in_span(model, lo, hi):
                return None
        # A spherical displacement bound can be pessimistic close to the pads.
        # Prove both halves of the same swept joint box, including mixed lag.
        half = np.array([(hi[j]-lo[j])/2 for j in JOINTS])
        limiting = min(cert['path_rows_m'], key=lambda row: row[0] - np.dot(row[1:], half))
        axis = JOINTS[int(np.argmax(half * limiting[1:]))]
        cut = center[axis]
        if limiting[0] <= 0 or not lo[axis] < cut < hi[axis]:
            return None
        if cover(lo, hi | {axis: cut}, depth+1) and cover(lo | {axis: cut}, hi, depth+1):
            return [center, {'certified_span': [lo, hi]}]

    region = cover(low, high, 0)
    if region and jog_origin is not None:
        # Only this interval was checked against the measured jog origin.
        return [region[0], {'certified_span': [low, high]}]
    return region


def shoulder_rise(model, route, phase, *, target_z=None):
    """Raise the tool using a monotonic, calibrated shoulder stroke."""
    start = model.geo.ticks(route.q)
    initial = model.point(route.q)
    initial_z = initial[2]
    if target_z is None:
        target_z = initial_z + TEST_LIFT_RISE_M
    motor = model.geo.cal['shoulder_lift']
    for step, end in ((-1, motor['range_min']), (1, motor['range_max'])):
        previous_z = initial_z
        for tick in range(start['shoulder_lift'] + step, end + step, step):
            target = model.geo.command(start | {'shoulder_lift': tick})
            point = model.point(target)
            z = point[2]
            if phase == 'withdraw-shoulder' and np.linalg.norm(point[:2] - initial[:2]) > WITHDRAW_TRAVEL_RADIUS_M:
                break
            if z <= previous_z or planner.bench_limit_violation(model, target):
                break
            if z >= target_z:
                route.edges.append((phase, route.q, target))
                route.q = target
                return
            previous_z = z
    raise ValueError('Shoulder cannot reach the requested height inside the reviewed lift path')


def sideways_withdrawal(model, resting, *, opening=None, separation=.004, tangent=0):
    """Withdraw radially or along the gap between the fingers before rising."""
    route = planner.Route(model, model.goal)
    if opening is not None:
        route.jaw('withdraw-open', opening)
    tip = model.point(route.q)
    away = tip[:2] - resting[:2, 3]
    distance = np.linalg.norm(away)
    if distance == 0:
        raise ValueError('Fixed fingertip coincides with the released piece center')
    if tangent:
        away = tangent * np.array([-away[1], away[0]])
    route.move('withdraw-separate', tip + np.r_[separation * away / distance, 0.])
    route.move('withdraw', np.r_[model.point(route.q)[:2], planner.TRANSIT_Z], fixed_pan=True)
    return route


def hand_piece_gap(model, raw):
    """Include the entire jaw housing when checking the released piece."""
    world = model.world
    for joint, value in zip(world.joints, model.geo.command(raw), strict=True):
        planner.pb.resetJointState(world.robot, joint, value, physicsClientId=world.client)
    return planner.gap(world, world.robot, world.piece)


def released_piece_in_span(model, low, high):
    corners = [(low[j], high[j]) if low[j] != high[j] else (low[j],) for j in JOINTS]
    return any(hand_piece_gap(model, dict(zip(JOINTS, corner, strict=True))) < planner.PIECE_CLEARANCE_M
               for corner in product(*corners))


def withdrawal_hits_piece(model, resting, start, goals, rows):
    """Reject a route when a later tap can drive the other finger into the piece."""
    planner.put_piece(model.world, resting)
    previous = start
    for i, goal in enumerate(goals):
        joint = next(j for j in JOINTS if goal[j] != previous[j])
        response = tap_response_edge(previous, joint, goal[joint] - previous[joint])
        span = withdrawal_span(previous, previous, goal, response)
        if not (descent_box_covers(previous, rows[i], *span) or descent_box_covers(goal, rows[i+1], *span)):
            if released_piece_in_span(model, *span[-2:]):
                return True
        previous = goal
    return False


def withdrawal_region(model, resting, neighbors, poses):
    """Try wider feedback boxes first; each accepted box clears the entire scene."""
    low, high = ({j: bound(p[j] for p in poses) for j in JOINTS} for bound in (min, max))
    for extra in (4, 2, 0):
        span = ({j: low[j] - (extra if j in ARM else 0) for j in JOINTS},
                {j: high[j] + (extra if j in ARM else 0) for j in JOINTS})
        # A tight release can need more than 12 splits on one branch. Spend
        # the full node budget on the required tap after trying optional padding.
        region = local_travel_region(model, resting, neighbors, None, span, subdivide=True,
                                     obstacle_margin_mm=WITHDRAW_MARGIN_MM,
                                     travel_radius=WITHDRAW_TRAVEL_RADIUS_M,
                                     check_limits=True, full_budget=extra == 0, released_piece=True)
        if region is not None:
            return region


def spawn_trial_neighbors(model, trial):
    poses = trial.get('neighbor_poses_mm_deg')
    return planner.spawn_neighbors(model.world, trial['neighbors'], **({'poses': poses} if poses else {}))


def knight_hover_xy(geo, destination):
    """Reverse the measured lowering drift in the destination's radial frame."""
    center = planner.location(destination)[:2]
    pan_origin = (geo.board_from_base @ geo.robot.joints[0]['origin'])[:2, 3]
    outward = center - pan_origin
    distance = np.linalg.norm(outward)
    if not distance:
        return center.copy()
    radial = outward / distance
    counterclockwise = np.array([-radial[1], radial[0]])
    return center + (KNIGHT_PLACE['hover_lead_outward_mm'] * radial
                     + KNIGHT_PLACE['hover_lead_counterclockwise_mm'] * counterclockwise) / 1000


def plan_route(model, trial, phase, request, *, neighbors=None):
    kind, source, destination = trial['piece'], trial['source'], trial['destination']
    square_move = trial.get('square_transfer', False)
    full_move = square_move or request.get('d4_b5_move')
    profiled = trial.get('profiled_square_transfer', False)
    checked_move = full_move or profiled
    def blocked(reason):
        return ValueError(f'{phase} blocked: {reason}' if request.get('preflight') else reason)

    margin_mm = WITHDRAW_MARGIN_MM if checked_move and phase in ('withdraw', 'withdraw-clearance') else ARM_BOARD_MARGIN_MM
    taught_knight = (kind, trial['color']) == ('knight', 'white') and (source == KNIGHT_PICKUP['reference_square'] or square_move)
    if square_move and (not taught_knight or trial['yaw_deg'] != 90):
        raise ValueError('This contact profile requires the rank-8-facing white knight')
    if neighbors is None:
        neighbors = spawn_trial_neighbors(model, trial)
    resting = planner.piece_pose(source, trial['yaw_deg'])
    resting[:2, 3] += np.asarray(trial['offset_mm']) / 1000
    model.pickup_center = resting[:2, 3]
    q = model.goal
    attachment = None
    # The operator verifies an upright grip after a short lift. Use the surveyed
    # source pose and the actual closure encoders for the modeled carried pose.
    observing = phase in OBSERVATION_PHASES
    released_scene = phase in ('withdraw', 'withdraw-clearance', 'observe-end', 'observe-end-clearance')
    if released_scene or phase in ('test-lift', 'test-lift-tap-clearance', 'test-lift-clearance',
                                   'carry', 'carry-clearance', 'lower', 'lower-clearance', 'open'):
        attached_at = model.geo.command(request['clamped_at'])
        grasp_pose = resting
        if 'clamp_registration' in request:
            if (not released_scene and phase not in ('lower', 'open')) or len(request['clamp_registration']) != 14:
                raise ValueError('A placement restart needs the full registration from its pickup')
            original_base_from_board = level_pose(median_fit(request['clamp_registration'])['q'])
            grasp_pose = model.geo.board_from_base @ original_base_from_board @ resting
        attachment = np.linalg.solve(model.geo.fk(attached_at), grasp_pose)
    if phase == 'test-lift-tap-clearance':
        # The piece starts seated during this stroke. Carry entry has a
        # separate positive board-gap requirement below.
        low, high = request['span']
        poses = (request['start'], request['held'])
        if not all(low[j] <= p[j] <= high[j] for p in poses for j in JOINTS):
            raise ValueError('Lift span must include the measured pose and latched goals')
        region = local_travel_region(model, resting, neighbors, attachment, (low, high),
                                     subdivide=True, lift_floor=-planner.MODEL_TOL, check_limits=True)
        return dict(phase=phase, start=request['start'], region=region, clearance={'clear': region is not None})
    if phase == 'test-lift-clearance':
        poses = (request['start'], request['held'])
        origin = request.get('lift_exit_origin')
        if origin is not None:
            low, high = request['span']
            if not all(low[j] <= p[j] <= high[j] for p in poses for j in JOINTS):
                raise ValueError('Lift exit span must include the measured pose and held goals')
            poses = (low, high)
        region = local_travel_region(model, resting, neighbors, attachment, poses, jog_origin=origin,
                                     subdivide=True, lift_floor=planner.LIFT_CLEAR_GAP_M)
        return dict(phase=phase, start=request['start'], region=region, clearance={'clear': region is not None})
    if released_scene:
        before_open = model.geo.command(request['before_open'])
        resting = planner.settled_pose_from_release(destination, model.geo.fk(before_open) @ attachment)
        attachment = None
    if profiled and phase == 'descend-clearance' or phase in ('approach-clearance', 'carry-clearance', 'lower-clearance', 'withdraw-clearance',
                 'observe-start-clearance', 'observe-end-clearance'):
        if not (profiled or square_move or full_move and (source, destination, kind) == ('d4', 'b5', 'knight')):
            raise ValueError('Local travel clearance requires a checked transfer phase')
        low, high = request['span']
        region = None
        if all(low[j] <= request['start'][j] <= high[j] for j in JOINTS):
            if phase == 'withdraw-clearance' and not request.get('withdrawal_jog'):
                region = withdrawal_region(model, resting, neighbors, (low, high))
            elif phase == 'lower-clearance':
                region = local_travel_region(model, resting, neighbors, attachment, (low, high),
                                             subdivide=True, lift_floor=-planner.MODEL_TOL, check_limits=True)
            else:
                jog = phase == 'withdraw-clearance'
                carry = phase == 'carry-clearance'
                region = local_travel_region(model, resting, neighbors, attachment, (low, high),
                                             pickup_descent=phase == 'descend-clearance', subdivide=carry or jog or phase == 'descend-clearance',
                                             obstacle_margin_mm=margin_mm, jog_origin=request['start'] if jog else None,
                                             travel_radius=WITHDRAW_TRAVEL_RADIUS_M if jog else FREE_TRAVEL_RADIUS_M,
                                             check_limits=carry or phase in ('descend-clearance', 'observe-start-clearance', 'observe-end-clearance'))
        return dict(phase=phase, start=request['start'], region=region, clearance=dict(clear=region is not None))

    compact_entry = destination[0] + '3' if not square_move and (source, destination) == ('d4', 'd1') else None
    close_landing = not square_move and (source, destination, kind) == ('c4', 'g4', 'knight')
    release_gap = .0004 if compact_entry or close_landing else None
    reference_approach = (kind, source, destination) == ('pawn', 'c4', 'g4')
    heights = (planner.TRANSIT_Z, .075, .092)
    game_demo = 'game_total' in trial
    elbow_entry = planner.use_pickup_elbow_entry(model)
    candidates = []
    from_above = request.get('d4_from_above', False)
    opening_window = None
    if phase in ('approach', 'open'):
        if kind == 'knight':
            opening_window = rook_opening_ticks(request['profile'], request['calibration'])
        else:
            stage = 'pickup' if phase == 'approach' else 'place'
            opening_window = round_trip_profile(kind)[stage]['opening_window_ticks']
    pickup = trial.get('pickup_geometry')
    if pickup and (not square_move or not from_above or not taught_knight):
        raise ValueError('Surveyed pickup geometry requires the registered square-transfer knight')
    if pickup and phase == 'approach':
        low, high = pickup['opening_window_ticks']
        jaw = request['calibration']['gripper']
        if type(low) is not int or type(high) is not int or low > high or jaw['drive_mode'] != 0:
            raise ValueError('Expected ordered calibrated pickup opening encoders')
        for tick in (low, high):
            normalized = 100 * (tick - jaw['range_min']) / (jaw['range_max'] - jaw['range_min'])
            jaw_gap_m(request['profile'], normalized, 5)
            if not request['limits']['gripper'][0] <= normalized <= request['limits']['gripper'][1]:
                raise ValueError('Pickup opening outside the reviewed gripper limits')
        opening_window = [low, high]

    def sized_start(window=None):
        route = planner.Route(model, q)
        low, high = window or opening_window
        start = request['start']['gripper']
        if not low <= start <= high:
            target = high if start < low else low
            route.jaw('size-jaw', model.geo.command(request['start'] | {'gripper': target})[5])
        return route
    if full_move:
        if not from_above or not square_move and destination != 'b5':
            raise ValueError('Full d4 pickup requires the b5 destination')
        release_gap = KNIGHT_PLACE['planned_piece_base_gap_mm'] / 1000
        if phase in ('carry', 'lower'):
            carry_hover_xy = planner.location(destination)[:2]
            if kind == 'knight':
                carry_hover_xy = knight_hover_xy(model.geo, destination)
            hover_xy = carry_hover_xy.copy()
            if destination == 'b5' and kind == 'knight':
                # The original b5 route applies the R20 trim at the feedback handoff.
                hover_xy[0] -= B5_KNIGHT_FILE_BIAS_M
    if checked_move:
        def at_destination(joints, low, high, radius, *, face_rank8=False):
            held = model.geo.fk(joints) @ attachment
            planner.put_piece(model.world, held)
            floor = planner.gap(model.world, model.world.piece, model.world.board)
            center = hover_xy if face_rank8 else planner.piece_pose(destination)[:2, 3]
            xy = np.linalg.norm(held[:2, 3] - center)
            tilt = np.rad2deg(np.arccos(np.clip(held[2, 2], -1, 1)))
            return (low <= floor <= high and xy <= radius and tilt < 14
                    and (not face_rank8 or abs(knight_heading_deg(held)) <= B5_HEADING_TOL_DEG))

    if checked_move and phase == 'open' and not request.get('live_release_review'):
        planner.put_piece(model.world, model.geo.fk(q) @ attachment)
        if planner.gap(model.world, model.world.piece, model.world.board) > B5_RELEASE_MAX_HEIGHT_M:
            raise blocked('Measured piece base exceeds the 5 mm release height')
    if phase == 'grasp-correction':
        if not from_above or not taught_knight:
            raise ValueError('Measured grasp corrections require the taught knight setup')
        measured, held = request['start'], request['held']
        if 'span' in request or 'rank_spans' in request:
            rank_trim = 'rank_spans' in request
            spans = request['rank_spans'] if rank_trim else [request['span']]
            for low, high in spans:
                if (full_move and all(low[j] <= p[j] <= high[j] for j in JOINTS for p in (measured, held))
                        and local_travel_region(model, resting, neighbors, None, (low, high),
                                                subdivide=True, check_limits=rank_trim) is not None):
                    return dict(start=measured, phase=phase, correction_boxes=[[low, high]], clearance=dict(clear=True))
            return dict(start=measured, phase=phase, correction_boxes=[], clearance=dict(clear=False))
        # Integer midpoints keep both the measured and commanded poses close
        # to a common center. Rounding each axis independently matters here.
        centers = [sorted({(measured[j]+held[j])//2, (measured[j]+held[j]+1)//2}) for j in JOINTS]
        if 'repeat_joint' in request:
            axis = request['repeat_joint']
            if axis not in ARM:
                raise ValueError('A grasp correction repeat requires an arm joint')
            # Screen additional centers along the lagging axis for the two
            # adjoining halves of its feedback-to-next-command interval.
            low, high = sorted((measured[axis], held[axis]))
            centers[JOINTS.index(axis)] = range(low - 1, high + 2)
        anchors = [dict(zip(JOINTS, ticks, strict=True)) for ticks in product(*centers)]
        route = planner.Route(model, q)
        for anchor in anchors:
            center = model.geo.command(anchor)
            route.edges.append((phase, center, center))
        rows = []
        approach_tracking(model, route, anchors, resting, neighbors, phases={phase},
                          clearance_rows=rows, jaw_ticks=OPENING_TRACK_TICKS, spatial=bool(full_move), obstacle_margin_mm=margin_mm)
        def already_covered(low, high):
            return any(descent_box_covers(a, r, low, high, jaw_ticks=OPENING_TRACK_TICKS)
                       for a, r in zip(anchors, rows, strict=True))

        low = {j: min(measured[j], held[j]) for j in JOINTS}
        high = {j: max(measured[j], held[j]) for j in JOINTS}
        boxes = []
        clear = already_covered(low, high)
        if not clear:
            clear = certify_correction_box(model, resting, neighbors, low, high)
            if clear:
                boxes.append((low, high))
        # A certificate for the present hold does not necessarily cover a tap
        # that brings the command back toward the encoder.
        if clear:
            for joint in ('shoulder_pan', 'shoulder_lift', 'wrist_flex', 'wrist_roll'):
                motor = request['calibration'][joint]
                for direction in (-1, 1):
                    # Include stationary, partial and full shaft responses and
                    # the original and new goals. The jaw and elbow stay latched.
                    for size in range(ARM_TAP_TICKS, 0, -1):
                        delta = direction * size
                        lo = low | {joint: max(motor['range_min'], low[joint] + min(delta, 0))}
                        hi = high | {joint: min(motor['range_max'], high[joint] + max(delta, 0))}
                        if already_covered(lo, hi):
                            break
                        if certify_correction_box(model, resting, neighbors, lo, hi):
                            boxes.append((lo, hi))
                            break
        return dict(start=measured, phase=phase, anchors=anchors, rows=rows,
                    correction_boxes=boxes, clearance=dict(clear=clear))
    if from_above and not observing:
        if not request.get('aligned_d4_pickup') or not taught_knight:
            raise ValueError('The from-above reference is for the registered white d4 knight')
        reference = Path(__file__).resolve().parents[2] / KNIGHT_PICKUP['reference_run']
        demo = read_json(reference/'pickup-evidence.json')[str(KNIGHT_PICKUP['reference_frame'])]
        grasp = np.asarray(demo['tip_board_mm']) / 1000
        # Translate the taught contact in registered board axes. Both descent
        # and clamp use the adjusted height relative to the resting piece.
        grasp[:2] += resting[:2, 3] - planner.location(KNIGHT_PICKUP['reference_square'])[:2]
        # The knight's local +X points toward its nose in the registered board frame.
        grasp[:2] += resting[:2, 0] * (KNIGHT_PICKUP['grasp_forward_mm'] / 1000)
        grasp[2] += KNIGHT_PICKUP['height_above_taught_mm'] / 1000
        taught = model.geo.command(demo['measured_ticks'])
        # A surveyed IK candidate changes the planned approach. Grasp acceptance
        # below still compares against the shared pickup target.
        contact_target, pitch, roll, entry_z = grasp, taught[1:4].sum(), taught[4], planner.TRANSIT_Z
        if pickup:
            offset = np.asarray(pickup['tip_offset_mm'], dtype=float)
            pitch, roll = np.deg2rad([pickup['pitch_deg'], pickup['roll_deg']])
            entry_z = pickup['entry_height_mm'] / 1000
            if offset.shape != (3,) or not np.isfinite([*offset, pitch, roll, entry_z]).all():
                raise ValueError('Invalid surveyed pickup geometry')
            contact_target = grasp + offset / 1000
        minimum_hover = planner.mesh_vertices(kind)[:, 2].max() + .005
        if (phase == 'descend' or phase == 'approach' and not square_move) and model.point(q)[2] < minimum_hover:
            raise blocked('The registered hover needs clearance above the knight before descent')
        if phase in ('descend', 'clamp') or square_move and phase == 'approach':
            # Compare the entire knight in the two gripper frames. A fixed-elbow
            # descent can reach the fingertip target with a different pad pitch.
            ref_board = level_pose(median_fit(read_json(reference/'registration.json')['observations'])['q'])
            ref_pose = np.linalg.solve(ref_board, model.geo.base_from_board @ model.geo.fk(taught))
            mesh = planner.mesh_vertices(kind)
            vertices = mesh[ConvexHull(mesh).vertices] @ resting[:3, :3].T + resting[:3, 3]
            local_offsets = (vertices - grasp) @ ref_pose[:3, :3]

            def grasp_error(joints):
                tip = model.point(joints)
                projected = tip + local_offsets @ model.geo.fk(joints)[:3, :3].T
                return max(np.linalg.norm(tip - grasp), np.linalg.norm(projected - vertices, axis=1).max())

            if phase == 'clamp' and grasp_error(q) > D4_GRASP_ACCEPT_M:
                raise blocked('Measured pose is outside the demonstrated knight grasp neighborhood')
    if observing:
        # Fixed-pad point in registered board metres and tool pitch/roll from
        # the twice-voted 2hljwhhm preflight. The jaw stays at its current opening.
        xyz = np.array([.08391258, .08365916, .06942530])
        pitch, roll = np.deg2rad([75.31737567, -92.77130962])

        def observation_route(height=None, via=()):
            route = planner.Route(model, q)
            if height is not None:
                crossing = max(height, xyz[2], model.point(q)[2])
                route.reach('approach', np.r_[model.point(q)[:2], crossing])
                for cell in via:
                    route.reach('approach', planner.location(cell, crossing))
                route.reach('approach', np.r_[xyz[:2], crossing])
            seed = route.q.copy()
            seed[4] = roll
            model.pitch = pitch
            end = model.ik(seed, xyz)
            route.edges.append(('approach', route.q, end))
            route.q = end
            return route

        candidates.append(observation_route)
        for via in ([(), planner.BYPASS] if trial['neighbors'] else [()]):
            for h in heights:
                candidates.append(lambda h=h, via=via: observation_route(h, via))
    elif from_above and phase == 'approach':
        hover_tip = np.r_[grasp[:2], model.point(q)[2]]

        entry = np.r_[grasp[:2], minimum_hover]
        near_source = (model.point(q)[2] >= minimum_hover and
                       np.linalg.norm(model.point(q) - entry) <= D4_HOVER_RADIUS_M)
        hover_phase = 'approach' if square_move and not near_source else 'pickup-hover'

        def hover(*, coarse=False):
            route = sized_start()
            offset = model.point(route.q) - hover_tip
            distance = np.linalg.norm(offset)
            if not coarse:
                route.move(hover_phase, hover_tip)
            elif distance > D4_HOVER_RADIUS_M:
                route.move(hover_phase, hover_tip + offset * (D4_HOVER_RADIUS_M / distance))
            if square_move:
                # A nearby tip can have the wrong elbow for the fixed-elbow descent.
                # Prefer the R36 shortcut only if this posture admits that descent.
                preview = planner.Route(model, route.q)
                preview.move('pickup-descent', contact_target, roll=roll, fixed_elbow=True)
                if (grasp_error(preview.q) > D4_GRASP_ACCEPT_M
                        or not planner.check(model, preview, resting, neighbors, stop_at_block=True)['clear']):
                    raise ValueError('Measured hover posture does not reach the checked grasp')
            return route
        # The full approach supplies fallback taps if an early descent is
        # obstructed. A reachable coarse hover can also stand on its own.
        if not square_move or near_source:
            candidates.extend((hover, lambda: hover(coarse=True)))
        if square_move:
            # Work backwards from the grasp to select the hover elbow. The
            # approach starts at the encoders, even below or across the board.
            def entry_route(height=None, via=()):
                route = sized_start()
                model.pitch = pitch
                seed = taught.copy()
                seed[4] = roll
                seed[5] = route.q[5]
                contact = model.ik(seed, contact_target)
                reverse = planner.Route(model, contact)
                reverse.move('pickup-descent', np.r_[contact_target[:2], entry_z], fixed_elbow=True)
                if height is not None:
                    crossing = max(height, model.point(route.q)[2])
                    route.reach('approach', np.r_[model.point(route.q)[:2], crossing])
                    for cell in via:
                        route.reach('approach', planner.location(cell, crossing))
                    route.reach('approach', np.r_[grasp[:2], crossing])
                for endpoint in planner.joint_samples(route.q, reverse.q, 2.)[1:]:
                    route.edges.append(('approach', route.q, endpoint))
                    route.q = endpoint
                return route
            candidates.append(entry_route)
            for via in ([(), planner.BYPASS] if trial['neighbors'] else [()]):
                for height in heights:
                    candidates.append(lambda h=height, v=via: entry_route(h, v))
            if not near_source and model.point(q)[2] >= minimum_hover:
                # The R36 horizontal approach can also work from a distant
                # clear pose, with the crossing screened as empty free travel.
                candidates.extend((hover, lambda: hover(coarse=True)))
    elif from_above and phase == 'descend':
        def taught_descent():
            route = planner.Route(model, q)
            route.move('pickup-descent', contact_target, roll=roll, fixed_elbow=True)
            return route
        candidates.append(taught_descent)
    elif phase == 'approach':
        heights = planner.pickup_transit_heights(kind, source, destination, bench=True, game_demo=game_demo)
        hover_options = planner.pickup_hover_options(kind, source, destination, game_demo)
        wrist_rolls = [None]
        if kind != 'knight' and model.taught_pickup_roll is not None and not np.isclose(q[4], model.taught_pickup_roll):
            # At a demonstrated rook source use its measured grip orientation
            # first. Other shapes retain their existing route preference.
            prefer_taught = kind == 'rook' and profiled and not trial.get('bench_pickup_only')
            wrist_rolls.insert(0 if prefer_taught else 1, model.taught_pickup_roll)
        windows = [opening_window]
        if profiled:
            # A valid narrow opening can still clip the piece during descent.
            # Try the measured upper end only after the ordinary paths fail.
            low, high = opening_window
            upper = max(low, high - OPENING_TRACK_TICKS)
            if upper > low and not upper <= request['start']['gripper'] <= high:
                windows.append([upper, high])
            if request['start']['gripper'] != high:
                windows.append([high, high])
        for window, wrist_roll, height, (elbow_order, raised_hover) in product(windows, wrist_rolls, heights, hover_options):
            def approach(h=height, order=elbow_order, raised=raised_hover, roll=wrist_roll, w=window):
                sizing = sized_start(w)
                route = planner.pickup(model, source, sizing.q, transit=h, open_at_start=False,
                                       reference_approach=reference_approach, elbow_order=order, raised_hover=raised,
                                       wrist_roll=roll)
                route.edges = sizing.edges + route.edges
                route.sizing_window = w
                return before(route, ('size-jaw', *EMPTY_TRAVEL_PHASES, *DESCENT_PHASES))
            candidates.append(approach)
    elif phase == 'descend':
        def descend(drop=0.):
            route = planner.Route(model, q)
            if elbow_entry:
                planner.pickup_elbow_descent(model, route, source)
            else:
                height = max(model.point(q)[2], planner.mesh_vertices(kind)[:, 2].max() + .005)
                planner.pickup_descent(model, route, source, height, aligned_hover=reference_approach, alignment_drop=drop)
            return route
        if game_demo and not reference_approach and not elbow_entry:
            # Blend alignment into the descent to avoid a separate, shallow elbow reversal at the hover.
            candidates.append(lambda: descend(planner.GAME_DESCENT_ALIGNMENT_DROP_M))
        candidates.append(descend)
    elif phase in ('clamp', 'open'):
        def jaw():
            route = planner.Route(model, q)
            if phase == 'clamp':
                close_limit = KNIGHT_PICKUP['supervised_closing_goal_ticks'] if kind == 'knight' else model.close_target_ticks
                if request.get('aligned_d4_pickup'):
                    if not taught_knight:
                        raise ValueError('The demonstrated closing limit applies only to the white d4 knight')
                    if full_move:
                        # Screen the permitted jaw stroke. Contact feedback ends the clamp.
                        jaw = request['calibration']['gripper']
                        minimum = request['limits']['gripper'][0]
                        close_limit = jaw['range_min'] + math.ceil(
                            minimum * (jaw['range_max'] - jaw['range_min']) / 100)
                    else:
                        # Loaded hold in d4-supervised-knight-pickup-1796117320772442206.
                        close_limit = KNIGHT_PICKUP['aligned_reference_closing_goal_ticks']
                target = request['start'] | {'gripper': close_limit}
                if target['gripper'] >= request['start']['gripper']:
                    raise ValueError('Jaws must be open before automatic pickup')
                angle = model.geo.command(target)[5]
            else:
                if request['start']['gripper'] >= opening_window[0]:
                    raise ValueError('Jaws already at release width; inspect the held piece')
                angle = model.geo.command(request['start'] | {'gripper': opening_window[1]})[5]
            route.jaw('pickup-close' if phase == 'clamp' else 'release', angle)
            return route
        candidates.append(jaw)
    elif phase == 'test-lift':
        def lift():
            route = planner.Route(model, q)
            if from_above or profiled:
                shoulder_rise(model, route, 'lift')
                return route
            above = model.point(q) + [0., 0., .004]
            route.move('lift', above)
            return route
        candidates.append(lift)
    elif phase == 'carry':
        def direct_hover():
            route = planner.Route(model, q)
            route.move('placement-hover', planner.held_hover(
                model, q, attachment, destination, bool(compact_entry),
                center_xy=carry_hover_xy if full_move else None))
            return route

        heights = (*planner.CARRY_HEIGHTS, *planner.LOCAL_HEIGHTS) if compact_entry else planner.CARRY_HEIGHTS
        if 'screened_carry_height_mm' in trial:
            height = trial['screened_carry_height_mm'] / 1000
            available = planner.available_carry_heights('combined' if trial['neighbors'] else 'clear', source, destination)
            if height not in available:
                raise blocked('Screened carry height is outside the available routes')
            heights = (height,)
        carry_resume = checked_move and 'held' in request and (request.get('carry_resume') or request.get('try_carry_rise'))
        if carry_resume:
            center = carry_hover_xy if full_move else planner.location(destination)[:2]
            piece_xy = (model.geo.fk(q) @ attachment)[:2, 3]
            if np.linalg.norm(piece_xy - center) <= FREE_TRAVEL_RADIUS_M:
                candidates.append(direct_hover)
        options = [(height, ()) for height in heights]
        if trial['neighbors']:
            options += [(height, planner.BYPASS) for height in heights]
        departures = (True, False) if checked_move and request.get('try_carry_rise') else (False,)
        for rise, (height, via) in product(departures, options):
            def carry(h=height, v=via, lift_first=rise):
                departure = planner.Route(model, q)
                if lift_first:
                    shoulder_rise(model, departure, 'carry-rise')
                route = before(planner.deliver(model, destination, departure.q, attachment, h, via=v,
                                               compact_entry=compact_entry, release_gap=release_gap,
                                               face_rank8=bool(full_move), hover_xy=carry_hover_xy if full_move else None),
                               ('lift', 'carry', 'placement-hover'))
                route.edges = departure.edges + route.edges
                return route
            candidates.append(carry)
    elif phase == 'lower':
        def lower(roll_deg=0):
            route = planner.Route(model, q)
            if roll_deg:
                # Use the grip as the orientation reference across encoder replans.
                route.move('placement-descent', model.point(q), roll=attached_at[4] + np.deg2rad(roll_deg))
            return before(planner.lower_and_open(route, destination, attachment, release_gap), ('placement-descent',))
        candidates.append(lower)
        if profiled:
            widths = round_trip_profile(kind)['place']['opening_window_ticks']
            def release_gap_after_opening(closed):
                held_pose = model.geo.fk(model.geo.command(closed)) @ attachment
                planner.put_piece(model.world, planner.settled_pose_from_release(destination, held_pose))
                return min(hand_piece_gap(model, closed | {'gripper': width}) for width in widths)

            def turned_landings():
                # Rank IK endpoints cheaply before screening the taps. Rotating the
                # hand while holding the piece can leave both fingers a clear exit.
                choices = []
                for roll in range(-60, 61, 10):
                    if not roll:
                        continue
                    try:
                        route = lower(roll)
                        gap = release_gap_after_opening(model.geo.ticks(route.q))
                    except ValueError:
                        continue
                    if gap >= planner.PIECE_CLEARANCE_M:
                        choices.append((gap, route))
                for _, route in sorted(choices, key=lambda choice: choice[0], reverse=True):
                    yield lambda selected=route: selected
            # A standalone supported set-down still has its ordinary descent.
            # A full transfer always screens withdrawal from the actual release.
            def original_landing():
                return lower()
            candidates = chain(candidates, turned_landings(), (original_landing,))
    elif phase == 'withdraw':
        if profiled:
            # The opposite finger may meet a broad top before a full 4 mm exit.
            candidates.append(lambda: sideways_withdrawal(model, resting))
            # Slide along the space between the fingers far enough to clear a
            # crown before rising. Each intermediate tap stays in the normal screen.
            for distance, direction in product((.004, .012), (1, -1)):
                candidates.append(lambda d=distance, s=direction: sideways_withdrawal(
                    model, resting, separation=d, tangent=s))
            for distance in (.002, .001):
                candidates.append(lambda d=distance: sideways_withdrawal(model, resting, separation=d))
        if checked_move:
            def upward(shoulder_only=False, shoulder_first=False):
                route = planner.Route(model, q)
                if shoulder_only:
                    shoulder_rise(model, route, 'withdraw-shoulder', target_z=planner.TRANSIT_Z)
                else:
                    if shoulder_first:
                        shoulder_rise(model, route, 'withdraw-shoulder')
                    route.move('withdraw', np.r_[model.point(route.q)[:2], planner.TRANSIT_Z], fixed_pan=True)
                return route
            candidates.extend((lambda: upward(shoulder_only=True), lambda: upward(shoulder_first=True), upward))
        if not full_move:
            exits = (-.004, .004) if compact_entry or close_landing else (0.,)
            for height in heights:
                for side in exits:
                    candidates.append(lambda h=height, s=side: planner.withdraw(model, q, h, side_exit=s,
                                                                                corridor=compact_entry))
        if checked_move:
            if not profiled:
                candidates.append(lambda: sideways_withdrawal(model, resting))
            low, high = (rook_opening_ticks(request['profile'], request['calibration']) if kind == 'knight'
                         else round_trip_profile(kind)['place']['opening_window_ticks'])
            if low <= request['start']['gripper'] < high and request.get('held', request['start'])['gripper'] <= high:
                candidates.append(lambda: sideways_withdrawal(
                    model, resting, opening=model.geo.command(request['start'] | {'gripper': high})[5]))
    else:
        raise ValueError(f'Unknown transfer phase: {phase}')

    failures = []
    # Endpoint-based rounding can change a stationary elbow on the very first tap.
    tap_options = (True, False) if phase == 'descend' and game_demo and not from_above else (False,)
    for build, full_taps in ((build, taps) for build in candidates for taps in tap_options):
        try:
            route = build()
            sizing_window = getattr(route, 'sizing_window', opening_window)
            pickup_target = model.point(route.q) if full_move and phase == 'approach' else None
            upward_exit = checked_move and phase == 'withdraw' and all(
                label in ('withdraw-shoulder', 'withdraw') for label, _, _ in route.edges)
            if upward_exit:
                route = before(route, ('withdraw-shoulder', 'withdraw'))
            route, goals = quantized_route(model, route, full_arm_taps=full_taps)
            if full_move and phase == 'carry':
                stop = next((i for i, (name, _, joints) in enumerate(route.edges, 1)
                             if name == 'placement-hover' and at_destination(
                                 joints, *B5_HOVER_GAP_M, B5_CENTER_RADIUS_M, face_rank8=True)), None)
                if stop is None:
                    if not at_destination(route.q, *B5_HOVER_GAP_M, B5_CENTER_RADIUS_M, face_rank8=True):
                        raise ValueError('Carry path misses the centered destination hover')
                else:
                    route.edges = route.edges[:stop]
                    goals = goals[:stop]
                    route.q = route.edges[-1][2]
            if full_move and phase == 'lower':
                # Keep the checked descent toward the nominal support height even when the
                # starting hover is already inside the broader opening tolerance.
                positions = [q, *(edge[2] for edge in route.edges)]
                stop = next((i for i in reversed(range(len(positions))) if at_destination(
                    positions[i], B5_RELEASE_MIN_HEIGHT_M, B5_RELEASE_MAX_HEIGHT_M, B5_RELEASE_RADIUS_M)), None)
                if stop is None:
                    raise ValueError('Lowering path misses the centered, upright destination release range')
                route.edges = route.edges[:stop] or [('placement-descent', q, q)]
                goals = goals[:stop] or [model.geo.ticks(q)]
                route.q = positions[stop]
            stationary_hover = (from_above and phase == 'approach'
                                and not any(edge[0] in EMPTY_TRAVEL_PHASES for edge in route.edges))
            if observing and not goals:
                route.edges.append(('approach', q, q))
                goals.append(request['start'])
            if stationary_hover:
                # Include the stationary open-jaw hold even for a jaw-only approach.
                route.edges.append(('pickup-hover', route.q, route.q))
                goals.append(model.geo.ticks(route.q))
        except (ValueError, planner.IKFailure) as exc:
            failures.append(str(exc))
            continue
        def check_route():
            return planner.check(model, route, resting, neighbors, attachment=attachment,
                                 placement_floor=B5_RELEASE_MIN_HEIGHT_M if full_move else -planner.MODEL_TOL,
                                 stop_at_block=True, record_block_pose=bool(trial.get('record_block_pose')))

        result = check_route()
        if checked_move and phase == 'lower' and not result['clear'] and result['blocker']['pair'] == 'held_board':
            floor_limit = B5_RELEASE_MIN_HEIGHT_M if full_move else -planner.MODEL_TOL
            # Quantized wrist/shoulder taps can dip below the floor and then rise back
            # into range. Keep the last reachable in-range waypoint before that dip.
            for index, (_, _, end) in enumerate(route.edges):
                planner.put_piece(model.world, model.geo.fk(end) @ attachment)
                if planner.gap(model.world, model.world.piece, model.world.board) < floor_limit:
                    break
            else:
                index = 0  # No endpoint identifies a usable prefix.
            stop = next((i for i in range(index, 0, -1) if at_destination(
                route.edges[i-1][2], floor_limit, B5_RELEASE_MAX_HEIGHT_M, B5_RELEASE_RADIUS_M)), None)
            if stop is not None:
                route.edges = route.edges[:stop]
                route.q = route.edges[-1][2]
                goals = goals[:stop]
                result = check_route()
        if not result['clear']:
            failures.append(str(result['blocker']))
            continue
        if (observing or checked_move and phase == 'withdraw') and result['minima']['arm_target']['gap_mm'] < PIECE_MARGIN_MM:
            failures.append(f'{phase} would enter the piece clearance margin')
            continue
        board_gap = result['minima']['arm_board']['gap_mm']
        if board_gap < margin_mm:
            failures.append(f'arm-to-board gap {board_gap:.2f} mm is below {margin_mm:g} mm')
            continue
        if profiled and phase == 'lower' and goals and build is not original_landing:
            # At release the piece settles upright while the fixed finger stays put.
            # Choose the hand posture before letting go, when both can still move.
            closed = goals[-1]
            if release_gap_after_opening(closed) < planner.PIECE_CLEARANCE_M:
                failures.append('Open hand would be inside the released-piece clearance margin')
                continue
            if build is lower:
                # The open hand can clear the settled piece at nominal ticks yet
                # intersect it in the first withdrawal tap's existing encoder box.
                # Try the other screened landing postures while still holding it.
                opened = closed | {'gripper': widths[0]}
                if released_piece_in_span(model, *withdrawal_span(opened, opened, opened, opened)[-2:]):
                    failures.append('Landing posture leaves no clearance for withdrawal settling')
                    continue
            else:
                pose = model.geo.fk(route.q) @ attachment
                planner.put_piece(model.world, pose)
                floor = planner.gap(model.world, model.world.piece, model.world.board)
                if not (B5_RELEASE_MIN_HEIGHT_M <= floor <= B5_RELEASE_MAX_HEIGHT_M
                        and pose[2, 2] > np.cos(np.deg2rad(14))
                        and np.linalg.norm(pose[:2, 3] - planner.location(destination)[:2]) <= B5_RELEASE_RADIUS_M):
                    failures.append('Alternative placement misses the upright release window')
                    continue
                opened = closed | {'gripper': widths[0]}
                try:
                    plan(request | dict(phase='withdraw', start=opened, held=opened, before_open=closed))
                except ValueError as exc:
                    failures.append(str(exc))
                    continue
        bounds = None
        extra = {}
        carry_rise_end = shoulder_end = 0
        if phase == 'carry' and request.get('try_carry_rise'):
            carry_rise_end = sum(label == 'carry-rise' for label, _, _ in route.edges)
            if carry_rise_end:
                extra['carry_rise_end'] = carry_rise_end
        if phase == 'withdraw':
            if any(label == 'withdraw-separate' for label, _, _ in route.edges):
                extra['sideways_withdrawal'] = True
            if any(label == 'withdraw-open' for label, _, _ in route.edges):
                extra['withdraw_open_limit'] = goals[-1]['gripper']
            if upward_exit:
                extra['upward_withdrawal'] = True
            shoulder_end = max((i for i, (label, _, _) in enumerate(route.edges, 1)
                                if label == 'withdraw-shoulder'), default=0)
            if shoulder_end:
                extra['withdraw_shoulder_end'] = shoulder_end
        if phase == 'clamp' and checked_move and 'held' in request:
            # Close around the surveyed target with the same intentional pad
            # contact as the nominal stroke. Board and neighbor checks include both pads.
            held = request['held']
            midpoint = {j: (request['start'][j] + held[j]) / 2 for j in ARM}
            centers = [point | midpoint for point in (request['start'], *goals)]
            stroke = planner.Route(model, q)
            for center in centers:
                joints = model.geo.command(center)
                stroke.edges.append(('pickup-close', joints, joints))
            rows = []
            approach_tracking(model, stroke, centers, resting, neighbors, phases={'pickup-close'},
                              clearance_rows=rows, spatial=True, pickup_close=True)
            extra.update(clamp_centers=centers, clamp_rows=rows, held_start=held)
        if profiled and (phase == 'descend' or phase == 'clamp' and 'held' in request):
            # Descent aims for the planned grasp. Once straddling is confirmed,
            # the clamp holds the pose the operator actually reviewed.
            pose = goals[-1] if phase == 'descend' else request.get('straddle', request['start'])
            wrist = model.geo.fk(model.geo.command(pose))
            mesh = planner.mesh_vertices(kind)
            vertices = mesh[ConvexHull(mesh).vertices] @ resting[:3, :3].T + resting[:3, 3]
            local = np.vstack([model.geo.tip[:3], (vertices - wrist[:3, 3]) @ wrist[:3, :3]])
            base = model.geo.base_from_board @ wrist
            extra['grasp_range'] = dict(local_points=local.tolist(),
                                        base_targets=(local @ base[:3, :3].T + base[:3, 3]).tolist())
        if opening_window:
            extra['opening_window'] = opening_window
            if phase == 'approach':
                prefix = [edge for edge in route.edges if edge[0] == 'size-jaw']
                if prefix:
                    sizing = planner.Route(model, q)
                    sizing.edges = [('size-jaw', q, q), *prefix]
                    rows = []
                    approach_tracking(model, sizing, [request['start'], *goals[:len(prefix)]], resting, neighbors,
                                      phases={'size-jaw'}, clearance_rows=rows, jaw_ticks=OPENING_TRACK_TICKS)
                    extra['jaw_setup'] = dict(phase='size-jaw', start=request['start'], goals=goals[:len(prefix)],
                                              opening_window=sizing_window, transit_clearance_rows=rows)
        if full_move and phase in ('carry', 'lower', 'open') or profiled and phase in ('lower', 'open'):
            pose = model.geo.fk(route.q if phase == 'carry' else q) @ attachment
            planner.put_piece(model.world, pose)
            window_name = 'release_window' if phase == 'open' or not full_move else 'placement_window'
            extra[window_name] = dict(board_from_base=model.geo.board_from_base.tolist(),
                attachment=attachment.tolist(), reference=pose.tolist(), xy=planner.piece_pose(destination)[:2, 3].tolist(),
                base_gap=planner.gap(model.world, model.world.piece, model.world.board),
                radius=float(np.linalg.norm(planner.mesh_vertices(kind), axis=1).max()) + .002)
            if full_move and phase in ('carry', 'lower'):
                extra['placement_window']['hover_xy'] = hover_xy.tolist()
            if profiled and not full_move and 'held' in request:
                # A fresh plan knows the exact modeled gap at both ends of the hold.
                # Store the second endpoint so tilt padding at the measured reference
                # cannot change the release decision on a replan of the same pose.
                held = request['held']
                planner.put_piece(model.world, model.geo.fk(model.geo.command(held)) @ attachment)
                extra[window_name].update(held_ticks=held, held_gap=planner.gap(
                    model.world, model.world.piece, model.world.board))
        if (from_above or profiled) and phase == 'test-lift' and 'held' in request:
            start, held = request['start'], request['held']
            shoulder = 'shoulder_lift'
            # Include catch-up to the final command and a further tap of breakaway.
            endpoint = goals[-1][shoulder]
            direction = 1 if endpoint > start[shoulder] else -1
            edge = start | {shoulder: endpoint + direction * (ARM_TAP_TICKS + 1)}
            region = local_travel_region(model, resting, neighbors, attachment, (start, held, edge),
                                         subdivide=True, lift_floor=-planner.MODEL_TOL)
            if region is None:
                raise blocked('Loaded encoder-to-goal span lacks clearance for the test lift')
            # Above the board, an unchanged joint can settle on a different tick.
            # Certify nearby poses along the stroke with the held piece attached.
            centers = [start, *goals]
            stroke = planner.Route(model, q)
            stroke.edges = [('lift', q, model.geo.command(p)) for p in centers]
            rows = []
            approach_tracking(model, stroke, centers, resting, neighbors, phases={'lift'}, clearance_rows=rows,
                              attachment=attachment, spatial=True, held_board_floor=-planner.MODEL_TOL)
            extra.update(lift_regions=[region, *zip(centers, rows, strict=True)],
                         target_rise_m=TEST_LIFT_RISE_M, held_start=held, board_from_base=model.geo.board_from_base.tolist(),
                         tip=model.geo.tip.tolist())
        elif from_above and phase == 'test-lift' and 'held_elbow' in request:
            measured = request['start']['elbow_flex']
            held = request['held_elbow']
            motor = request['calibration']['elbow_flex']
            if type(held) is not int or not motor['range_min'] <= held <= motor['range_max']:
                raise ValueError('Held elbow is outside its calibrated range')
            # Keep the attachment at the measured clamp pose. Screen the same
            # shoulder taps at each adjacent encoder reading, including the goal
            # that supplies the holding effort. Stop each side at its first blocker.
            limits = [measured, measured]
            for side, direction in enumerate((-1, 1)):
                for step in range(1, max(TRACK_TICKS, direction * (held - measured)) + 1):
                    tick = measured + direction * step
                    if not motor['range_min'] <= tick <= motor['range_max']:
                        break
                    positions = [model.geo.command(raw | {'elbow_flex': tick}) for raw in [request['start'], *goals]]
                    shifted = planner.Route(model, positions[0])
                    shifted.edges = [('lift', a, b) for a, b in zip(positions, positions[1:])]
                    check = planner.check(model, shifted, resting, neighbors, attachment=attachment,
                                          lift_floor=-planner.MODEL_TOL, stop_at_block=True)
                    if not check['clear'] or check['minima']['arm_board']['gap_mm'] < ARM_BOARD_MARGIN_MM:
                        break
                    limits[side] = tick
            if not limits[0] <= held <= limits[1]:
                raise ValueError('Existing elbow hold does not clear the shoulder-only d4 lift')
            extra.update(held_elbow=held, lift_elbow_range=limits)
        if phase == 'open' or observing or profiled and phase == 'descend' or checked_move and phase in ('carry', 'lower', 'withdraw'):
            rows = []
            held_board_floor = 0.
            if checked_move and phase in ('lower', 'open'):
                held_board_floor = B5_RELEASE_MIN_HEIGHT_M if full_move else -planner.MODEL_TOL
            with_start = planner.Route(model, q)
            with_start.edges = [('transit-start', q, q), *route.edges]
            approach_tracking(model, with_start, [request['start'], *goals], resting, neighbors,
                              phases={edge[0] for edge in with_start.edges}, clearance_rows=rows,
                              attachment=attachment, jaw_ticks=APPROACH_TRIM_TICKS, held_board_floor=held_board_floor,
                              spatial=bool(checked_move or observing), obstacle_margin_mm=margin_mm, pickup_descent=phase == 'descend',
                              travel_radius=WITHDRAW_TRAVEL_RADIUS_M if phase == 'withdraw' else FREE_TRAVEL_RADIUS_M)
            if profiled and phase == 'descend' and full_taps:
                # A nominal full tap may clip the margin on the way down a tall
                # piece. Try the existing finer quantization before dispatch.
                # Inside grasp range the controller can hold for the straddle check.
                def blocked_before_grasp(goal, row):
                    if descent_box_covers(goal, row, goal):
                        return False
                    pose = model.geo.base_from_board @ model.geo.fk(model.geo.command(goal))
                    points = local @ pose[:3, :3].T + pose[:3, 3]
                    return np.linalg.norm(points - extra['grasp_range']['base_targets'], axis=1).max() > D4_GRASP_ACCEPT_M
                if any(blocked_before_grasp(goal, row) for goal, row in zip(goals, rows[1:], strict=True)):
                    failures.append('Full descent tap lacks clearance before the grasp range')
                    continue
            if profiled and phase == 'withdraw' and withdrawal_hits_piece(model, resting, request['start'], goals, rows):
                failures.append('A withdrawal tap can enter the released piece')
                continue
            if (checked_move and phase == 'open') or (profiled and phase in ('descend', 'lower')):
                extra['contact_phase'] = phase
            if phase in ('carry', 'withdraw', *OBSERVATION_PHASES) and 'held' in request:
                starts = list(zip([request['start'], *goals[:1]], rows[:2], strict=True))
                direct = phase == 'carry' and build is direct_hover
                if not direct and not any(descent_box_covers(a, c, request['start'], request['held']) for a, c in starts):
                    poses = (request['start'], request['held'])
                    nearby = [c for a, c in starts if travel_radius_covers(a, c, *poses)]
                    # The R35 carry tap used a local proof for the held knight.
                    # Use the same board and piece geometry at a loaded replan start.
                    region = (local_travel_region(model, resting, neighbors, attachment, poses,
                                                  subdivide=True, obstacle_margin_mm=margin_mm,
                                                  travel_radius=WITHDRAW_TRAVEL_RADIUS_M if phase == 'withdraw' else FREE_TRAVEL_RADIUS_M,
                                                  check_limits=phase == 'withdraw' or observing,
                                                  full_budget=phase == 'withdraw') if nearby else None)
                    if region is not None:
                        for cert in nearby:
                            cert['travel_regions'] = [region]
                if not direct and not any(descent_box_covers(anchor, cert, request['start'], request['held'])
                           for anchor, cert in starts):
                    failures.append('Existing held command and measured pose lack shared start clearance')
                    continue
                if phase == 'withdraw' or phase == 'carry' and carry_resume:
                    # Check the first actionable tap before committing to this route.
                    # Skip rising waypoints the latched shoulder command already passed.
                    start, held = request['start'], request['held']
                    departure_clear = False
                    for i, (previous, waypoint) in enumerate(zip([start, *goals[:-1]], goals, strict=True)):
                        if carry_rise_end and i >= carry_rise_end:
                            break
                        joint = next((j for j in JOINTS if waypoint[j] != previous[j]), None)
                        if joint is None:
                            continue
                        cap = JAW_TAP_TICKS if joint == 'gripper' else ARM_TAP_TICKS
                        step = max(-cap, min(cap, waypoint[joint] - held[joint]))
                        forward_only = joint == 'gripper' or i < max(shoulder_end, carry_rise_end)
                        if not step or forward_only and step * (waypoint[joint] - previous[joint]) < 0:
                            continue
                        poses = (start, held, held | {joint: held[joint] + step}, tap_response_edge(start, joint, step))
                        if phase == 'withdraw':
                            poses = withdrawal_span(*poses)
                        regions = [(previous, rows[i]), (waypoint, rows[i+1])]
                        if direct:
                            # The new route starts between the measured pose and the goals
                            # already driving the arm. Bound the exact first response there.
                            middle = {j: (min(p[j] for p in poses) + max(p[j] for p in poses)) / 2 for j in JOINTS}
                            proof = local_travel_region(model, resting, neighbors, attachment, poses,
                                                        jog_origin=middle, subdivide=True, check_limits=True)
                            if proof is None:
                                break
                            extra['carry_entry'] = dict(region=proof, target=poses[2])
                        elif not any(descent_box_covers(a, c, *poses) for a, c in regions):
                            nearby = [c for a, c in regions if travel_radius_covers(a, c, *poses)]
                            if not nearby:
                                break
                            if phase == 'withdraw':
                                proof = withdrawal_region(model, resting, neighbors, poses)
                            else:
                                proof = local_travel_region(model, resting, neighbors, attachment, poses,
                                                            subdivide=True, check_limits=True)
                            if proof is None:
                                break
                            for cert in nearby:
                                cert.setdefault('travel_regions', []).append(proof)
                        if phase == 'withdraw':
                            extra['withdraw_departure'] = route.edges[i][0]
                        departure_clear = True
                        break
                    if not departure_clear:
                        departure = 'withdrawal' if phase == 'withdraw' else ('carry lift' if carry_rise_end else 'carry')
                        failures.append(f'No checked first {departure} tap from the measured and held poses')
                        continue
                extra['travel_held_start'] = request['held']
            if full_move and phase == 'carry':
                extra['placement_approach_index'] = next((i for i, edge in enumerate(route.edges)
                                                          if edge[0] == 'placement-hover'), len(goals))
            if phase == 'lower' and full_move:
                # Give the feedback planner screened lateral steps toward the
                # hover center as well as the existing landing corridor.
                local = planner.Route(model, q)
                center = np.asarray(extra['placement_window']['hover_xy'])
                for _ in range(3):
                    pose = model.geo.fk(local.q) @ attachment
                    planner.put_piece(model.world, pose)
                    floor = planner.gap(model.world, model.world.piece, model.world.board)
                    delta = np.r_[center - pose[:2, 3], sum(B5_HOVER_GAP_M) / 2 - floor]
                    if np.linalg.norm(delta) < .0003:
                        break
                    try:
                        local.move('placement-hover', model.point(local.q) + delta)
                    except planner.IKFailure:
                        break  # The existing landing corridor can still cover a centering tap.
                local, centers = quantized_route(model, local)
                center_rows = []
                approach_tracking(model, local, centers, resting, neighbors, phases={'placement-hover'},
                                  clearance_rows=center_rows, attachment=attachment, spatial=True)
                extra.update(hover_centers=centers, hover_rows=center_rows)
            if phase in ('lower', 'open') and 'held' in request:
                # The command stays latched across the phase change. Give the
                # measured-to-command span its own loaded-piece geometry check.
                held = request['held']
                offset = {j: (held[j] - request['start'][j]) // 2 for j in JOINTS}
                if phase == 'open':
                    # The jaw advances along the measured opening path. Center the stationary
                    # arm axes between the encoder pose and the goals supplying holding effort.
                    offset = {j: (held[j] - request['start'][j]) / 2 for j in ARM} | {'gripper': 0}
                centers = [{j: raw[j] + offset[j] for j in JOINTS} for raw in [request['start'], *goals]]
                shifted = planner.Route(model, q)
                for center in centers:
                    joints = model.geo.command(center)
                    shifted.edges.append(('landing-envelope', joints, joints))
                landing_rows = []
                approach_tracking(model, shifted, centers, resting, neighbors, phases={'landing-envelope'},
                                  clearance_rows=landing_rows, attachment=attachment, jaw_ticks=APPROACH_TRIM_TICKS,
                                  held_board_floor=held_board_floor, spatial=bool(checked_move), obstacle_margin_mm=margin_mm)
                if full_move and phase == 'lower':
                    # The jaw remains loaded. Screen the interval between measured and held
                    # joints plus the range a new jog can traverse on its first feedback.
                    measured = request['start']
                    response_centers = []
                    for joint in ARM:
                        for direction in (-1, 1):
                            delta = direction * ARM_TAP_TICKS
                            end = measured[joint] + delta + direction * B5_TAP_EXTRA_TICKS
                            motor = request['calibration'][joint]
                            low = max(motor['range_min'], min(measured[joint], held[joint], held[joint] + delta, end))
                            high = min(motor['range_max'], max(measured[joint], held[joint], held[joint] + delta, end))
                            midpoint = {j: (measured[j] + held[j]) / 2 for j in JOINTS}
                            for fraction in (.25, .5, .75):
                                response_centers.append(midpoint | {joint: low + fraction * (high - low)})
                    response_route = planner.Route(model, q)
                    for center in response_centers:
                        joints = model.geo.command(center)
                        response_route.edges.append(('placement-response', joints, joints))
                    response_rows = []
                    approach_tracking(model, response_route, response_centers, resting, neighbors,
                                      phases={'placement-response'}, clearance_rows=response_rows,
                                      attachment=attachment, jaw_ticks=OPENING_TRACK_TICKS, held_board_floor=held_board_floor, spatial=True)
                    extra.update(response_centers=response_centers, response_rows=response_rows)
                regions = ((request['start'], rows[0]), (centers[0], landing_rows[0]))
                if profiled and not full_move and landing_hold(request['start'], held, regions) is None:
                    # Near the board a single linear bound can reject a clear hold.
                    # Prove the actual joint interval with the same loaded-piece floor.
                    span = [request['start'], held]
                    if phase == 'open':
                        span.append(held | {'gripper': goals[-1]['gripper']})
                    proof = local_travel_region(model, resting, neighbors, attachment, span,
                                                subdivide=True, check_limits=True, lift_floor=held_board_floor)
                    if proof is not None:
                        for certificate in (landing_rows if phase == 'open' else landing_rows[:1]):
                            certificate.setdefault('travel_regions', []).append(proof)
                if landing_hold(request['start'], held, regions) is None:
                    raise blocked('Measured and latched landing start lack common clearance')
                extra.update(held_start=held, landing_centers=centers, landing_rows=landing_rows)
            extra['transit_clearance_rows'] = rows
        if pickup_target is not None and 'jaw_setup' not in extra:
            # Use the endpoint of the selected route, including a surveyed or
            # deliberately coarse entry, in all three registered board axes.
            extra['pickup_hover'] = dict(target_board_m=pickup_target.tolist(), tip=model.geo.tip.tolist(),
                                         board_from_base=model.geo.board_from_base.tolist(), anchor=goals[-1])
        if square_move and phase == 'approach' and any(e[0] == 'approach' for e in route.edges):
            # The jaw is sized separately. Only the empty crossing uses the
            # same spatial travel corridor as carry and withdrawal.
            if 'jaw_setup' not in extra:
                rows = []
                travel = planner.Route(model, q)
                travel.edges = [('approach', q, q), *route.edges]
                approach_tracking(model, travel, [request['start'], *goals], resting, neighbors,
                                  phases={'approach'}, clearance_rows=rows, spatial=True)
                extra['empty_travel'] = dict(phase='empty-travel', start=request['start'], goals=goals,
                                             transit_clearance_rows=rows)
                extra['pickup_hover']['certificate'] = rows[-1]
            return dict(phase=phase, start=request['start'], goals=goals, clearance=result, **extra)
        if phase == 'approach':
            if 'pickup_hover' in extra:
                # The short approach from an already nearby pose uses the
                # legacy traversal. Certify just its endpoint for optional trim.
                endpoint = planner.Route(model, route.q)
                endpoint.edges = [('pickup-hover', route.q, route.q)]
                rows = []
                approach_tracking(model, endpoint, [goals[-1]], resting, neighbors, clearance_rows=rows, spatial=True)
                extra['pickup_hover']['certificate'] = rows[0]
            if from_above:
                hover_board = np.r_[hover_tip, 1.]
                extra['hover_tip'] = dict(local_m=model.geo.tip[:3].tolist(),
                                          target_base_m=(model.geo.base_from_board @ hover_board)[:3].tolist())
            # Descent is planned separately from the measured hover.
            jaw_ticks = OPENING_TRACK_TICKS if from_above else TRACK_TICKS
            bounds = approach_tracking(model, route, goals, resting, neighbors, jaw_ticks=jaw_ticks)
            if from_above:
                extra['hover_jaw_ticks'] = jaw_ticks
            if stationary_hover and not bounds[-1]:
                failures.append('No checked clearance box for the stationary open hover')
                continue
            approved = [(goal, limit) for edge, goal, limit in zip(route.edges, goals, bounds, strict=True)
                        if edge[0] not in DESCENT_PHASES]
            if not approved and profiled:
                # The current open pose is already the start of the screened descent.
                approved = [(request['start'], 0)]
            goals, bounds = map(list, zip(*approved, strict=True))
            if profiled and 'jaw_setup' not in extra:
                travel = planner.Route(model, q)
                crossing = [e for e in route.edges if e[0] not in DESCENT_PHASES]
                travel.edges = [('approach', q, q), *(crossing or [('approach', q, q)])]
                rows = []
                approach_tracking(model, travel, [request['start'], *goals], resting, neighbors,
                                  phases={e[0] for e in travel.edges}, clearance_rows=rows, spatial=True)
                extra['empty_travel'] = dict(phase='empty-travel', start=request['start'], goals=goals,
                                             transit_clearance_rows=rows)
        elif not profiled and phase == 'descend' and (reference_approach or game_demo):
            # Settle in the last checked upper box before the elbow-fixed path.
            phases = (planner.PICKUP_ELBOW_ENTRY,) if elbow_entry and not from_above else ('pickup-descent',)
            rows = [] if from_above else None
            jaw_ticks = OPENING_TRACK_TICKS if from_above else TRACK_TICKS
            bounds = approach_tracking(model, route, goals, resting, neighbors, phases=phases, clearance_rows=rows,
                                       jaw_ticks=jaw_ticks, spatial=bool(full_move and from_above))
            if from_above:
                # The rigid-pose error attains its maximum on a vertex of the convex hull.
                local_points = np.vstack([model.geo.tip[:3], model.geo.tip[:3] + local_offsets])
                desired_board = np.vstack([grasp, vertices])
                base = model.geo.base_from_board
                extra['descent_range'] = dict(clearance_rows=rows, jaw_ticks=jaw_ticks, local_points=local_points.tolist(),
                                              rank_axis_base=base[:3, 1].tolist(),
                                              base_targets=(desired_board @ base[:3, :3].T + base[:3, 3]).tolist(),
                                              tolerance_m=D4_GRASP_ACCEPT_M)
        if not goals:
            failures.append('no calibrated waypoints')
            continue
        return dict(phase=phase, start=request['start'], goals=goals, clearance=result, approach_tracking_ticks=bounds, **extra)
    reason = failures[0] if failures else 'no candidate routes'
    if profiled and phase == 'withdraw' and failures:
        reason = ' / '.join(dict.fromkeys(failures))
    raise ValueError(f'{phase} blocked: {reason}')


def phase_session():
    model = None
    try:
        for line in sys.stdin:
            directory = Path(json.loads(line))
            try:
                request = read_json(directory / 'request.json')
                phase = request['phase']
                if phase not in POST_LIFT_PHASES | {'descend', 'descend-clearance', 'grasp-correction'} or 'jaw_shift_mm' in request:
                    raise ValueError('Unexpected request in transfer planner session')
                # These are the inputs to setup_model and spawn_trial_neighbors.
                # plan_route derives the attachment or released piece pose afresh.
                scene = {key: request.get(key) for key in ('trial', 'registration', 'calibration', 'profile', 'limits')}
                if model is not None and scene != registered_scene:
                    planner.pb.disconnect(model.world.client)
                    model = None
                if model is None:
                    model = setup_model(request)
                    neighbors = spawn_trial_neighbors(model, request['trial'])
                    initial_pitch = model.pitch
                    registered_scene = scene
                model.goal = model.geo.command(request['start'])
                model.pitch = initial_pitch
                result = plan_route(model, request['trial'], phase, request, neighbors=neighbors)
                pending = directory / 'plan.pending'
                pending.write_text(json.dumps(result, allow_nan=False))
                pending.replace(directory / 'plan.json')
            except (KeyError, OSError, RuntimeError, ValueError) as exc:
                with (directory / 'planner.log').open('a') as log:
                    print(str(exc), file=log)
                return 2
    finally:
        if model is not None:
            planner.pb.disconnect(model.world.client)
    return 0


def main():
    if sys.argv[1:] in (['--phase-session'], ['--descent-session']):
        return phase_session()
    try:
        print(json.dumps(plan(json.load(sys.stdin)), allow_nan=False))
    except (KeyError, OSError, RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
