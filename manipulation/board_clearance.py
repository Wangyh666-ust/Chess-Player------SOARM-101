"""Offline 64-square clearance sweep and guarded, known-scene Bullet transfers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, dataclass
import hashlib
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.spatial.transform import Rotation

from manipulation.alignment_sim import calibration, save
from manipulation.calibration import arm_from_model
from manipulation.full_transfer import (ASSETS, CARRY_Z, OPEN_ANGLE, START,
                                        TRANSIT_Z, TRAVEL_PITCH, Transfer, archived_wrist_limits,
                                        mesh_vertices)
from manipulation.grasp_planning import joint_samples
from manipulation.piece_profiles import round_trip_profile
from manipulation.rank4_transfer import TrialStop, arm_frame, location, pb
from manipulation.shared_alignment import KINDS
from robot_calibration.collection.start_registration import PAWN_REFERENCE_TRANSIT_HEIGHTS_M

PROFILES = Path('runs/manipulation/loaded-pad-fit-r4/robust-fit/profiles.json')
# The revised local poses are selected on the clear c4 pickup, then frozen
# across the board map and all neighbour cases.
GRASP_REVISIONS = {
    'knight': ((-4., -2.), 10., 0.),
    'bishop': ((-3., 0.), 8., 0.),
    'king': ((-3.5, .49309261373315716), 14., 0.),
}
REVISED = frozenset(GRASP_REVISIONS)
SQUARES = tuple(f'{f}{r}' for r in '12345678' for f in 'abcdefgh')
SOURCE, DESTINATION = 'c4', 'g4'
SPAWN_Z = .0011
QUERY_RADIUS = .010
PIECE_CLEARANCE_M = .00025
NEIGHBOR_MARGIN = PIECE_CLEARANCE_M
MODEL_TOL = .00005
LIFT_CLEAR_GAP_M = .002
STEP_DEG = 1.
RELEASE_TOUCH_LIMIT = .00025
CARRY_HEIGHTS = (.043, .060, .075, .092)
LOCAL_HEIGHTS = (.035, .028)
PICKUP_ELBOW_ENTRY = 'pickup-elbow-entry'
KNIGHT_ELBOW_ENTRY_HEIGHT_M = .028
GAME_DESCENT_ALIGNMENT_DROP_M = .006
COMPACT_SOURCES = frozenset(f'{f}1' for f in 'bcdef')
BYPASS = ('c3', 'g3')
SCENES = {
    'clear': (),
    'pickup': (('c5', 'king'),),
    'placement': (('g5', 'queen'),),
    'carry': (('e4', 'king'),),
    'combined': (('c5', 'king'), ('g5', 'queen'), ('e4', 'king')),
}
ROLES = ('pickup', 'placement')


@dataclass(frozen=True)
class TransferVariation:
    offset_mm: tuple[float, float] = (0., 0.)
    yaw_deg: float = 0.
    color: str = 'white'
    target_error_mm: tuple[float, float] = (0., 0.)
    close_tick_delta: int = 0
    release_delta_mm: float = 0.


def piece_pose(square, yaw=0.):
    return arm_frame(location(square, SPAWN_Z), pb.getQuaternionFromEuler([0., 0., np.deg2rad(yaw)]))


def settled_pose_from_release(square, held_pose):
    """Predict the upright footprint from the carried pose at opening."""
    yaw = np.rad2deg(np.arctan2(held_pose[1, 0], held_pose[0, 0]))
    pose = piece_pose(square, yaw)
    pose[:2, 3] = held_pose[:2, 3]
    return pose


def put_piece(world, pose):
    matrix = pose[:3, :3]
    rotation = Rotation.from_matrix(matrix).as_quat()
    pb.resetBasePositionAndOrientation(world.piece, pose[:3, 3] + matrix @ world.com,
                                       rotation, physicsClientId=world.client)


def setup(kind, shim, source=SOURCE, destination=DESTINATION, yaw=0., trace=None, output=None,
          board_away_mm=0., archived_wrist=False, variation=None, bench=None, piece_profile=None):
    offsets, height, roll = GRASP_REVISIONS.get(kind, ((-5., 0.) if kind=='rook' else None, None, 0.))
    if piece_profile is not None:
        height = piece_profile['pickup'].get('planned_fixed_tip_height_mm', piece_profile['pickup']['fixed_tip_height_mm'])
        offsets = piece_profile['pickup'].get('gripper_local_offset_mm', offsets)
    reference_pawn = bench is not None and (kind, source, destination) == ('pawn', 'c4', 'g4')
    if reference_pawn:
        c4_pickup = round_trip_profile('pawn')['pickup']['c4_g4_bench']
        offsets, height = c4_pickup['gripper_local_offset_mm'], c4_pickup['fixed_tip_height_mm']
    if bench is not None and (kind, source, destination) == ('knight', 'd4', 'b5'):
        # Replaying bench tracking error put the fixed pad into the knight.
        # Add 1.25 mm along the tool's lateral axis without changing grasp height.
        offsets = (-5.5, -2.) if bench.get('game_demo', False) else (-4.25, -2.)
    if bench is not None and (kind, source, destination) == ('rook', 'c3', 'f6'):
        # Seat the diagonal carry grip upright under the latched close goal.
        roll = 5.
    pickup_raise = piece_profile['pickup'].get('height_correction_mm', 0.) if piece_profile else 0.
    args = SimpleNamespace(base_shim_mm=shim, board_away_mm=board_away_mm, archived_wrist=archived_wrist,
                           pair=f'{source}-{destination}', piece=kind, color='white',
                           yaw_deg=yaw, offset_mm=(0., 0.), grasp_offset_mm=offsets,
                           grasp_height_mm=height + pickup_raise if piece_profile else height,
                           grasp_wrist_delta_deg=roll, contact_profiles=PROFILES,
                           vertical_approach=True, checkpoint=None, deadband_mm=.25, output=output, bench=bench)
    if piece_profile is not None:
        args.close_target_ticks = piece_profile['pickup']['closing_goal_ticks']
    if variation is not None:
        args.color, args.yaw_deg, args.offset_mm = variation.color, variation.yaw_deg, variation.offset_mm
    model = Transfer(args, trace, None)
    model.profiled_pickup = piece_profile is not None
    if piece_profile is not None:
        model.pick_pitch = np.deg2rad(piece_profile['pickup']['pitch_deg'])
        release_height = piece_profile['place']['pre_open_fixed_tip_height_mm']
        if piece_profile['place'].get('preserve_pickup_to_release_height_delta'):
            release_height += height - piece_profile['pickup']['fixed_tip_height_mm']
        # A higher grip leaves more piece below the fingers. Translate the
        # fingertip reference by the same amount to preserve the support height.
        model.release_tip_height = (release_height + pickup_raise) / 1000
        roll_ticks = piece_profile['pickup'].get('wrist_roll_ticks_by_source', {}).get(source)
        model.taught_pickup_roll = (None if roll_ticks is None else
                                    model.geo.command(model.geo.ticks(model.goal) | {'wrist_roll': roll_ticks})[4])
    if reference_pawn:
        model.pick_pitch = np.deg2rad(c4_pickup['pitch_deg'])
    if variation is not None:
        model.close_target_ticks += variation.close_tick_delta
        model.release_delta = variation.release_delta_mm / 1000
        model.target_error = np.asarray(variation.target_error_mm) / 1000
    return model


def spawn_neighbors(world, neighbors, *, poses=None):
    bodies = {}
    for square, kind in neighbors:
        dx, dy, yaw = (poses or {}).get(square, (0., 0., 0.))
        if not np.isfinite([dx, dy, yaw]).all():
            raise ValueError(f'Invalid neighbor pose on {square}')
        origin = location(square, SPAWN_Z) + np.array([dx, dy, 0.]) / 1000
        bodies[square] = pb.loadURDF(str(ASSETS/f'{kind}.urdf'), origin,
                                     pb.getQuaternionFromEuler((0., 0., np.deg2rad(yaw))),
                                     flags=pb.URDF_USE_INERTIA_FROM_FILE | pb.URDF_IGNORE_VISUAL_SHAPES,
                                     physicsClientId=world.client)
    if poses and poses.keys() - bodies.keys():
        raise ValueError('Neighbor pose supplied for an unoccupied square')
    return bodies


def gap(world, body, obstacle, accept=lambda _: True, **links):
    points = pb.getClosestPoints(body, obstacle, QUERY_RADIUS, physicsClientId=world.client, **links)
    if any(p[1]!=body or p[2]!=obstacle or not np.isfinite(p[8]) for p in points):
        raise RuntimeError('Invalid Bullet clearance query')
    return min((p[8] for p in points if accept(p)), default=QUERY_RADIUS)


def excluded_target_links(world, *, intentional=False):
    # Explicit Bullet closest-point queries include links disabled in contact
    # dynamics. Preserve the fitted target mask, while keeping every plastic
    # link active for the board and all surrounding pieces.
    disabled = world.materials.get('tape_contact', {}).get('disabled_plastic', ())
    return set(itertools.chain.from_iterable(world.jaw_links)) if intentional else {
        side[0] for name, side in zip(('fixed', 'moving'), world.jaw_links, strict=True) if name in disabled
    }


def target_gap(world, *, intentional=False):
    excluded = excluded_target_links(world, intentional=intentional)
    return gap(world, world.robot, world.piece, lambda p: p[3] not in excluded)


def shoulder_board_gap(world, pan):
    # The calibrated mesh has a small persistent shoulder/surround overlap off
    # the playing grid. Keep the same link, location and depth exception as Scene.check.
    shoulder = world.links['shoulder_link']
    if not hasattr(world, 'shoulder_board_gaps'):
        world.shoulder_board_gaps = {}
    if pan not in world.shoulder_board_gaps:
        world.shoulder_board_gaps[pan] = gap(
            world, world.robot, world.board, lambda p: not (p[6][1] < -.014 and p[8] >= -.0012),
            linkIndexA=shoulder)
    return world.shoulder_board_gaps[pan]


def arm_board_gap(world, pan):
    shoulder = world.links['shoulder_link']
    if not hasattr(world, 'fixed_board_gap'):
        world.fixed_board_gap = gap(world, world.robot, world.board, linkIndexA=-1)
    return min(world.fixed_board_gap, shoulder_board_gap(world, pan),
               *(gap(world, world.robot, world.board, linkIndexA=i)
                 for i in world.links.values() if i != shoulder))


def clearance(world, neighbors, pan, *, intentional=False, held=False, whole_board=False):
    board_gap = gap(world, world.robot, world.board) if whole_board else arm_board_gap(world, pan)
    result = {'arm_board': board_gap,
              'arm_target': target_gap(world, intentional=intentional)}
    if held:
        result['held_board'] = gap(world, world.piece, world.board)
    for square, body in neighbors.items():
        result[f'arm_{square}'] = gap(world, world.robot, body)
        result[f'piece_{square}'] = gap(world, world.piece, body)
    return result


class IKFailure(ValueError):
    def __init__(self, phase, original):
        self.phase = phase
        super().__init__(str(original))


class Route:
    """Use the calibrated transfer IK and sample the joint edges that will execute."""
    def __init__(self, transfer, start):
        self.transfer = transfer
        self.q = np.asarray(start).copy()
        self.edges = []
        self.release_exit = False

    def move(self, phase, xyz, pitch=None, *, roll=None, fixed_elbow=False, fixed_pan=False):
        t = self.transfer
        start = t.point(self.q)
        first_pitch = self.q[1:4].sum()
        first_roll = self.q[4]
        roll_change = 0. if roll is None else roll-first_roll
        change = 0. if pitch is None else pitch-first_pitch
        count = max(1, int(np.ceil(max(np.linalg.norm(xyz-start)/.003,
                                      abs(change)/np.deg2rad(2), abs(roll_change)/np.deg2rad(2)))))
        for f in np.linspace(0., 1., count+1)[1:]:
            t.pitch = first_pitch + f*change
            try:
                seed = self.q.copy()
                seed[4] = first_roll + f*roll_change
                target = start + f * (xyz - start)
                if fixed_pan:
                    final = t.ik(seed, target, fixed_pan=True, fixed_elbow=fixed_elbow)
                else:
                    final = t.ik(seed, target, fixed_elbow=True) if fixed_elbow else t.ik(seed, target)
            except ValueError as exc:
                raise IKFailure(phase, exc) from exc
            self.edges.append((phase, self.q, final))
            self.q = final

    def jaw(self, phase, angle):
        for value in np.linspace(self.q[5], angle, 17)[1:]:
            final = np.r_[self.q[:5], value]
            self.edges.append((phase, self.q, final))
            self.q = final

    def bridge(self, phase, xyz, pitch, *, elbow_order=None):
        """Reach a bounded IK endpoint along a sampled joint-space edge."""
        self.transfer.pitch = pitch
        try:
            goal = self.transfer.ik(self.q, xyz)
        except ValueError as exc:
            raise IKFailure(phase, exc) from exc
        endpoints = (goal,)
        if elbow_order:
            shoulder = self.q.copy()
            shoulder[0] = goal[0]
            # Leave room above hover for the existing eight-tick clearance check.
            shoulder[1] += .9 * (goal[1] - shoulder[1])
            elbow = shoulder.copy()
            elbow[2] = goal[2]
            endpoints = (shoulder, elbow, goal)
            if elbow_order == 'split':
                ticks = self.transfer.geo.ticks(shoulder)
                raised = self.transfer.geo.command(ticks | {'wrist_flex': ticks['wrist_flex'] + 15})
                shoulder[3] = elbow[3] = raised[3]
                elbow[2] = self.q[2] + .67 * (goal[2] - self.q[2])
                finish_shoulder = elbow.copy()
                finish_shoulder[1] = self.q[1] + .96 * (goal[1] - self.q[1])
                finish_elbow = finish_shoulder.copy()
                finish_elbow[2] = goal[2]
                endpoints = (shoulder, elbow, finish_shoulder, finish_elbow, goal)
        for endpoint in endpoints:
            for values in joint_samples(self.q, endpoint, 2.)[1:]:
                final = np.asarray(values)
                self.edges.append((phase, self.q, final))
                self.q = final

    def reach(self, phase, xyz):
        """Try a Cartesian segment and fall back to checked joint interpolation."""
        segment = Route(self.transfer, self.q)
        try:
            segment.move(phase, xyz)
        except IKFailure:
            segment = Route(self.transfer, self.q)
            segment.bridge(phase, xyz, self.q[1:4].sum())
        self.edges.extend(segment.edges)
        self.q = segment.q


def pickup_transit_heights(kind, source, destination, *, bench, game_demo=False):
    if bench and game_demo:
        # The 56 mm demo crossing reached the elbow posture that stalled on hardware.
        return (float(START[2]),)
    if bench and (kind, source, destination) == ('pawn', 'c4', 'g4'):
        # The low crossing left the elbow unable to reverse at the pawn hover.
        return PAWN_REFERENCE_TRANSIT_HEIGHTS_M
    local = LOCAL_HEIGHTS if source.endswith('1') else ()
    return (TRANSIT_Z, *local, .075, .092)


def pickup_hover_options(kind, source, destination, game_demo):
    if not game_demo:
        return ((None, False),)
    if (kind, source, destination) == ('knight', 'd4', 'b5'):
        return ((None, False),)
    return tuple(itertools.product(('staged', None), (True, False)))


def use_pickup_elbow_entry(t):
    return (t.args.bench is not None and t.args.bench.get('game_demo', False)
            and (t.kind, t.source, t.destination) == ('knight', 'd4', 'b5'))


def pickup(t, square, start, *, transit=TRANSIT_Z, open_at_start=True, reference_approach=False,
           elbow_order=None, raised_hover=False, wrist_roll=None):
    route = Route(t, start)
    game_demo = t.args.bench is not None and t.args.bench.get('game_demo', False)
    # At 92 mm over c4, this pitch keeps the elbow on the same side of the pawn hover goal.
    travel_pitch = np.deg2rad(66.) if reference_approach else TRAVEL_PITCH
    if t.args.bench is not None:
        if open_at_start:
            route.jaw('start-open', OPEN_ANGLE)
        if not game_demo:
            route.move('reference-start', START, travel_pitch)
    if game_demo:
        # Use the measured elbow through the empty high crossing. Reaching via
        # the center imposed an early elbow reversal before arriving at the source.
        point = t.point(route.q)
        crossing = max(transit, point[2])
        if point[2] < crossing:
            route.move('approach', np.r_[point[:2], crossing], fixed_elbow=True)
        route.move('approach', location(square, crossing), fixed_elbow=True)
    else:
        route.move('approach', np.r_[START[:2], transit], travel_pitch)
        route.move('approach', location(square, transit), travel_pitch)
    if use_pickup_elbow_entry(t):
        # Go directly from the high crossing to the elbow-set entry. The old
        # hover drove the elbow backward before immediately reversing again.
        pickup_elbow_descent(t, route, square)
    else:
        hover_extra = .010 if reference_approach else .012 if raised_hover else 0.
        observation = min(transit, max(.024, mesh_vertices(t.kind)[:, 2].max()) + hover_extra)
        hover = location(square, observation)
        if reference_approach or raised_hover or t.profiled_pickup:
            hover[:2] = getattr(t, 'pickup_center', hover[:2]) + t.grip_offset(route.q)
        if reference_approach:
            route.bridge('pickup-hover', hover, t.pick_pitch)
        elif game_demo:
            route.bridge('pickup-hover', hover, t.pick_pitch, elbow_order=elbow_order)
        else:
            route.move('pickup-hover', hover, t.pick_pitch)
        height = min(transit, max(observation, mesh_vertices(t.kind)[:, 2].max()+.005))
        if wrist_roll is not None or t.grasp_wrist_delta_deg:
            roll = wrist_roll if wrist_roll is not None else route.q[4]+np.deg2rad(t.grasp_wrist_delta_deg)
            hover = location(square, height)
            if t.profiled_pickup:
                oriented = route.q.copy()
                oriented[4] = roll
                hover[:2] = getattr(t, 'pickup_center', hover[:2]) + t.grip_offset(oriented)
            route.move('pickup-hover', hover, roll=roll)
        pickup_descent(t, route, square, height, aligned_hover=reference_approach)
    route.jaw('pickup-close', t.geo.command(t.geo.ticks(route.q) | {'gripper': t.close_target_ticks})[5])
    return route


def pickup_descent(t, route, square, height, *, aligned_hover=False, alignment_drop=0.):
    xy = getattr(t, 'pickup_center', location(square)[:2]) + t.grip_offset(route.q)
    descent_xy = xy
    if t.kind=='king':
        # Clear the shoulder of the king's taller silhouette before entering
        # laterally at the narrower section used by the grasp.
        axis = t.geo.fk(route.q)[:2, 0]
        descent_xy = xy - .005*axis/np.linalg.norm(axis)
    if not aligned_hover:
        height -= min(alignment_drop, max(0., height-t.height))
        route.move('pickup-descent', np.r_[descent_xy, height])
    route.move('pickup-descent', np.r_[descent_xy, t.height])
    if t.kind=='king':
        route.move('pickup-descent', np.r_[xy, t.height])


def pickup_elbow_descent(t, route, square):
    """Set the elbow above the knight and hold it during the final descent."""
    t.pitch = t.pick_pitch
    center = getattr(t, 'pickup_center', location(square)[:2])
    seed = t.ik(route.q, np.r_[center, t.height])
    endpoint = t.ik(seed, np.r_[center + t.grip_offset(seed), t.height])
    reverse = Route(t, endpoint)
    top = np.r_[t.point(endpoint)[:2], KNIGHT_ELBOW_ENTRY_HEIGHT_M]
    reverse.move('pickup-descent', top, fixed_elbow=True)
    if t.args.yaw_deg == 90 and t.geo.ticks(route.q)['elbow_flex'] > t.geo.ticks(reverse.q)['elbow_flex']:
        # Negative elbow taps repeatedly stalled in the extended high approach.
        # Bring the tip to the entry height first, then change posture above the piece.
        route.move(PICKUP_ELBOW_ENTRY, t.point(reverse.q), fixed_elbow=True)
    for target in joint_samples(route.q, reverse.q, 2.)[1:]:
        route.edges.append((PICKUP_ELBOW_ENTRY, route.q, target))
        route.q = target
    route.edges.extend((phase, end, start) for phase, start, end in reversed(reverse.edges))
    route.q = endpoint


def compact_pickup(t, square, start, rise, pitch_deg, side_mm):
    """Approach the inside of the workspace at grasp pitch, then engage low."""
    pitch = np.deg2rad(pitch_deg)
    route = Route(t, start)
    if t.args.bench is not None:
        route.jaw('start-open', OPEN_ANGLE)
        route.move('reference-start', START, TRAVEL_PITCH)
    route.move('approach', np.r_[START[:2], TRANSIT_Z], TRAVEL_PITCH)
    roll = route.q[4]+np.deg2rad(t.grasp_wrist_delta_deg) if t.grasp_wrist_delta_deg else None
    route.move('approach', location(square[0]+'3', CARRY_Z), pitch, roll=roll)
    center = getattr(t, 'pickup_center', location(square)[:2])
    # Solve the grasp offset at the near pose rather than using the yaw at rank 3.
    goal = route.q
    aim = center + t.grip_offset(goal)
    for _ in range(3):
        try:
            goal = t.ik(goal, np.r_[aim,t.height])
        except ValueError as exc:
            raise IKFailure('pickup-descent', exc) from exc
        aim = center + t.grip_offset(goal)
    axis = t.geo.fk(goal)[:2,0]
    stand_off = aim - side_mm/1000*axis/np.linalg.norm(axis)
    route.bridge('pickup-hover', np.r_[stand_off,t.height+rise], pitch)
    route.move('pickup-descent', np.r_[stand_off,t.height])
    if side_mm:
        route.move('pickup-descent', np.r_[aim,t.height])
    route.jaw('pickup-close', t.geo.command(t.geo.ticks(route.q) | {'gripper': t.close_target_ticks})[5])
    route.compact = dict(pitch_deg=pitch_deg, rise_mm=1000*rise, side_mm=side_mm)
    return route


def nominal_attachment(t):
    # The nominal mapping is independent of the success of the evaluated cell.
    t.pitch = t.pick_pitch
    _, seed = calibration()
    seed = seed.copy()
    seed[4] += np.deg2rad(t.grasp_wrist_delta_deg)
    goal = t.ik(np.r_[seed[:5], OPEN_ANGLE], location('e4', t.height))
    xy = location('e4')[:2] + t.grip_offset(goal)
    goal = t.ik(goal, np.r_[xy, t.height])
    return np.linalg.solve(t.geo.fk(goal), piece_pose('e4'))


def held_center_target(t, guess, attachment, square, z, *, center_xy=None):
    """Center the nominal or observed held base using the calibrated hand transform."""
    t.pitch = guess[1:4].sum()
    center = location(square)[:2] if center_xy is None else center_xy
    if hasattr(t, 'target_error'):
        center = center + t.target_error
    xy = center.copy()
    for _ in range(4):
        q = t.ik(guess, np.r_[xy, z])
        residual = center - (t.geo.fk(q) @ attachment)[:2, 3]
        xy += residual
        guess = q
        if np.linalg.norm(residual) < .00015:
            break
    return np.r_[xy, z]


def held_hover(t, joints, attachment, square, compact, *, center_xy=None):
    for rise in ((.006,.005,.004) if compact else (.006,)):
        try:
            return held_center_target(t, joints, attachment, square, t.height+rise, center_xy=center_xy)
        except ValueError as exc:
            last_error = exc
    raise IKFailure('placement-hover', last_error)


def deliver(t, square, start, attachment, height, *, local_only=False, via=(), compact_source=None,
            release_pitch=None, compact_entry=None, release_gap=None, face_rank8=False, hover_xy=None):
    route = Route(t, start)
    route.via = via
    xy = t.point(start)[:2]
    if compact_source:
        route.move('lift', np.r_[xy,t.point(start)[2]+.004])
        route.reach('lift-clear', location(compact_source[0]+'3',height))
    else:
        route.move('lift' if not local_only else 'placement-entry', np.r_[xy, height])
    for waypoint in via:
        route.move('carry', location(waypoint, height))
    if compact_entry:
        route.move('carry', location(compact_entry,height))
        route.reach('carry', held_hover(t, route.q, attachment, square, compact=True))
    else:
        above_destination = location(square, height) if hover_xy is None else np.r_[hover_xy, height]
        route.move('carry' if not local_only else 'placement-entry', above_destination)
    if face_rank8:
        # The d4 setup points the knight's local +X (nose) toward board +Y.
        # Rotate while high over b5, then center the base using the new attachment pose.
        def heading_cost(roll):
            joints = route.q.copy()
            joints[4] = roll
            forward = (t.geo.fk(joints) @ attachment)[:2, 0]
            return -forward[1] / max(np.linalg.norm(forward), 1e-12)

        fit = minimize_scalar(heading_cost, method='bounded',
                              bounds=(t.geo.robot.lo[4], t.geo.robot.hi[4]))
        if not fit.success or fit.fun > -np.cos(np.deg2rad(1)):
            raise ValueError('No wrist roll faces rank 8 at carry height')
        route.move('carry', t.point(route.q), roll=fit.x)
    place(route, square, attachment, release_pitch, release_gap, compact=bool(compact_entry), hover_xy=hover_xy)
    return route


def place(route, square, attachment, release_pitch=None, release_gap=None, *, compact=False, hover_xy=None):
    t = route.transfer
    route.move('placement-hover', held_hover(t, route.q, attachment, square, compact, center_xy=hover_xy))
    if release_pitch is not None:
        route.move('placement-hover', t.point(route.q), release_pitch)
    return lower_and_open(route, square, attachment, release_gap)


def lower_and_open(route, square, attachment, release_gap):
    t = route.transfer
    z = getattr(t, 'release_tip_height', t.height + .002)
    try:
        target = held_center_target(t, route.q, attachment, square, z)
        measured_release = hasattr(t, 'release_tip_height')
        adjust_gap = t.kind in REVISED or square == 'h1' or release_gap is not None
        if adjust_gap or measured_release:
            # Use the collision surface at the predicted held pose to limit the drop.
            q = t.ik(route.q, target)
            put_piece(t.world, t.geo.fk(q) @ attachment)
            floor = gap(t.world, t.world.piece, t.world.board)
            target_gap = release_gap if release_gap is not None else (.0004 if square=='h1' else .00065)
            correction = float(np.clip(target_gap-floor,
                                       -.003 if square=='h1' or release_gap is not None else -.002, .001))
            if not adjust_gap:
                # Keep the measured pre-open height when its modeled clearance
                # already suffices. A different attachment can require raising it.
                correction = max(0., correction)
            target = held_center_target(t, q, attachment, square, z+correction)
        if getattr(t, 'release_delta', 0.):
            target = held_center_target(t, route.q, attachment, square, target[2]+t.release_delta)
    except ValueError as exc:
        raise IKFailure('placement-descent', exc) from exc
    descent_start = len(route.edges)
    route.move('placement-descent', target)
    if measured_release and t.kind == 'queen':
        def base_gap(joints):
            put_piece(t.world, t.geo.fk(joints) @ attachment)
            return gap(t.world, t.world.piece, t.world.board)

        # At long reach the IK can meet fingertip XYZ with a different pitch.
        # Stop the actual descent at the planned support gap before it crosses the board.
        if base_gap(route.q) < -MODEL_TOL:
            for i in range(descent_start, len(route.edges)):
                phase, start, end = route.edges[i]
                if base_gap(start) >= target_gap >= base_gap(end):
                    fraction = brentq(lambda f: base_gap(start + f*(end-start)) - target_gap, 0., 1.)
                    route.q = start + fraction*(end-start)
                    route.edges[i:] = [(phase, start, route.q)]
                    break
    route.jaw('release', OPEN_ANGLE)
    return route


def withdraw(t, start, transit=TRANSIT_Z, *, side_exit=0., corridor=None):
    route = Route(t, start)
    route.release_exit = bool(side_exit)
    if t.kind in REVISED or side_exit:
        axis = t.geo.fk(route.q)[:2, 0]
        shift = side_exit or -.004
        route.move('withdraw-separate', t.point(start)+np.r_[shift*axis/np.linalg.norm(axis),0.])
    if corridor:
        route.reach('withdraw', location(corridor, transit))
    else:
        route.move('withdraw', np.r_[t.point(route.q)[:2], transit])
    route.move('return', np.r_[START[:2], transit], TRAVEL_PITCH)
    route.move('return', START, TRAVEL_PITCH, roll=calibration()[1][4] if t.grasp_wrist_delta_deg else None)
    return route


def check(t, route, resting, neighbors, *, attachment=None, lift_floor=-MODEL_TOL, placement_floor=-MODEL_TOL,
          engage_descent=False, stop_at_block=False, record_block_pose=False):
    world = t.world
    params = {'physicsClientId': world.client}
    minima = {}
    first_block = None
    count = 0
    low_joint_margin = float('inf')
    previous_phase = None
    separation_gap = None
    separating_touch = False
    for phase, a, b in route.edges:
        samples = joint_samples(a, b, STEP_DEG)
        for values in samples[int(previous_phase == phase):]:
            q = np.asarray(values)
            for joint, value in zip(world.joints, q, strict=True):
                pb.resetJointState(world.robot, joint, value, **params)
            pose = resting if attachment is None else t.geo.fk(q) @ attachment
            put_piece(world, pose)
            engage = phase=='pickup-descent' and engage_descent
            vals = clearance(world, neighbors, q[0], intentional=attachment is not None or phase=='pickup-close' or engage,
                             held=attachment is not None, whole_board=t.args.bench is not None)
            if t.args.bench is not None:
                outside = bench_limit_violation(t, q)
                if outside is not None and first_block is None:
                    first_block = dict(phase=phase, pair='joint_limits', joint=outside)
            if route.release_exit and phase=='withdraw-separate':
                vals['arm_target_nonjaw'] = target_gap(world, intentional=True)
            if engage:
                vals['open_jaw_target'] = target_gap(world)
            margin = min(np.min(q[:5]-t.geo.robot.lo[:5]), np.min(t.geo.robot.hi[:5]-q[:5]))
            low_joint_margin = min(low_joint_margin, float(np.rad2deg(margin)))
            count += 1
            for name, value in vals.items():
                if name not in minima or value < minima[name]['gap_mm']/1000:
                    minima[name] = dict(gap_mm=1000*value, phase=phase)
                if name=='open_jaw_target':
                    continue
                bound = -MODEL_TOL if name in ('arm_board', 'arm_target', 'arm_target_nonjaw', 'held_board') else NEIGHBOR_MARGIN
                if t.args.bench is not None and name == 'arm_board':
                    bound = 0.
                if name=='arm_target' and route.release_exit:
                    if phase=='withdraw-separate':
                        # A pad may still be touching at the beginning of the exit.
                        # Require increasing clearance without any new penetration.
                        if separation_gap is None:
                            separation_gap = value
                            separating_touch = value < -MODEL_TOL
                        if separating_touch:
                            bound = max(-RELEASE_TOUCH_LIMIT, separation_gap-.00001)
                            separation_gap = max(separation_gap, min(.0002, value))
                    elif phase=='withdraw' and previous_phase=='withdraw-separate' and separating_touch:
                        bound = .0002
                if name=='held_board' and phase=='lift':
                    bound = lift_floor
                if name=='held_board' and phase=='lift-clear':
                    bound = LIFT_CLEAR_GAP_M
                if name == 'held_board' and phase in ('placement-descent', 'release'):
                    bound = placement_floor
                if first_block is None and value < bound:
                    first_block = dict(phase=phase, pair=name, gap_mm=1000*value, required_mm=1000*bound)
            if stop_at_block and first_block is not None:
                if record_block_pose:
                    first_block.update(sample=count, modeled_ticks=t.geo.ticks(q))
                return dict(clear=False, blocker=first_block, minima=minima,
                            joint_margin_deg=low_joint_margin, samples=count)
        previous_phase = phase
    return dict(clear=first_block is None, blocker=first_block, minima=minima,
                joint_margin_deg=low_joint_margin, samples=count)


def result_for(t, mode, square, initial, attachment):
    nominal = TRANSIT_Z if mode=='pickup' else CARRY_Z
    for height in (nominal, *LOCAL_HEIGHTS):
        result = screen_path(t, mode, square, initial, attachment, height)
        if height==nominal or (result['reach'] and not best['reach']):
            best = result
        if result['clear']:
            return result
        # The lower approach addresses reach. Keep the measured blocker when
        # the standard path already reaches the target.
        if height==nominal and result['reach']:
            return result
    return best


def screen_path(t, mode, square, initial, attachment, height):
    pose = piece_pose(square)
    try:
        if mode=='pickup':
            route = pickup(t, square, initial, transit=height)
            local_attachment = np.linalg.solve(t.geo.fk(route.q), pose)
            lifter = Route(t, route.q)
            lifter.move('lift', np.r_[t.point(lifter.q)[:2], min(CARRY_Z,height)])
        else:
            t.pitch = t.pick_pitch
            above = t.ik(initial, location(square, height))
            above[-1] = t.geo.command(t.geo.ticks(above) | {'gripper': t.close_target_ticks})[-1]
            route = deliver(t, square, above, attachment, height, local_only=True)
            retreat = withdraw(t, route.q, TRANSIT_Z if height==CARRY_Z else height)
    except (ValueError, IKFailure) as exc:
        return dict(reach=False, clear=False, failure_phase=getattr(exc, 'phase', 'placement-entry'),
                    reason=str(exc))
    if mode=='pickup':
        checks = [check(t, route, pose, {}), check(t, lifter, pose, {}, attachment=local_attachment)]
    else:
        checks = [check(t, route, pose, {}, attachment=attachment), check(t, retreat, pose, {})]
    keys = set().union(*(r['minima'] for r in checks))
    minima = {k: min((r['minima'][k] for r in checks if k in r['minima']), key=lambda v: v['gap_mm'])
              for k in sorted(keys)}
    return dict(reach=True, clear=all(r['clear'] for r in checks), minima=minima, local_height_mm=1000*height,
                blocker=next((r['blocker'] for r in checks if r['blocker']), None),
                samples=sum(r['samples'] for r in checks), joint_margin_deg=min(r['joint_margin_deg'] for r in checks))


def sweep_piece(job):
    kind, shim, squares, board_away_mm, archived_wrist = job
    t = setup(kind, shim, board_away_mm=board_away_mm, archived_wrist=archived_wrist)
    try:
        initial = t.goal.copy()
        attachment = nominal_attachment(t)
        return [dict(piece=kind, square=square, **{mode: result_for(t, mode, square, initial, attachment)
                                                  for mode in ROLES}) for square in squares]
    finally:
        pb.disconnect(t.world.client)


def map_board(output, shim, workers, squares=SQUARES, board_away_mm=0., archived_wrist=False):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(itertools.chain.from_iterable(
            pool.map(sweep_piece, [(p, shim, squares, board_away_mm, archived_wrist) for p in KINDS])))
    assert len(rows)==len(squares)*len(KINDS)
    assert {(r['square'], r['piece']) for r in rows} == set(itertools.product(squares, KINDS))
    save(output/'reach.json', rows)
    fields = ('square', 'piece', 'role', 'reach', 'clear', 'arm_board_mm', 'arm_target_mm',
              'held_board_mm', 'joint_margin_deg', 'local_height_mm', 'blocker_phase', 'blocker_pair', 'reason')
    with (output/'reach.csv').open('w') as file:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        for row in rows:
            for role in ROLES:
                r = row[role]
                blocker = r.get('blocker') or {}
                writer.writerow(dict(square=row['square'], piece=row['piece'], role=role,
                                     reach=r['reach'], clear=r['clear'], reason=r.get('reason',''),
                                     blocker_phase=blocker.get('phase',r.get('failure_phase','')),
                                     blocker_pair=blocker.get('pair',''), joint_margin_deg=r.get('joint_margin_deg',''),
                                     local_height_mm=r.get('local_height_mm',''),
                                     **{k+'_mm': r.get('minima',{}).get(k,{}).get('gap_mm','')
                                        for k in ('arm_board','arm_target','held_board')}))
    return rows


class Blocked(TrialStop):
    def __init__(self, phase, reason):
        self.phase = phase
        super().__init__(reason)


def choose(report, label, attempts, query, resting, neighbors, attachment=None, lift_floor=-MODEL_TOL,
           engage_descent=False, stop_at_block=False):
    records = report['plans'].setdefault(label, [])
    for height, via, build in attempts:
        row = dict(height_mm=1000*height, via=via)
        try:
            route = build(height, via) if via else build(height)
            row.update(check(query, route, resting, neighbors, attachment=attachment, lift_floor=lift_floor,
                             engage_descent=engage_descent, stop_at_block=stop_at_block))
        except IKFailure as exc:
            row.update(clear=False, blocker=dict(phase=exc.phase, pair='inverse_kinematics', reason=str(exc)))
        records.append(row)
        if row['clear']:
            return height, route
    first = next((r['blocker'] for r in records if r['blocker']['pair']!='inverse_kinematics'), records[0]['blocker'])
    raise Blocked(first['phase'], f"{label}: {first['pair']} blocked all candidates")


def execute(t, route, report, *, closed_goal=None, slow_carry=False, slow_release=False):
    for phase, edges in itertools.groupby(route.edges, key=lambda edge: edge[0]):
        t.phase = phase
        if phase=='lift-clear':
            start = t.world.measure()
            if start['board_gap_m']<.002 or min(start['jaw_force_n'])<.003:
                raise TrialStop('The low test lift did not establish clearance and bilateral grip')
        for _, _, target in edges:
            step_s = .075 if phase in ('lift', 'lift-clear', 'carry', 'placement-descent') else .06
            if ((slow_carry and phase in ('lift', 'lift-clear', 'carry', 'placement-descent'))
                    or (slow_release and phase=='release')):
                step_s = .11
            # The checked jaw envelope uses the loaded angle. The motor keeps
            # the closing setpoint until opening so replanning does not unload it.
            command = np.r_[target[:5], closed_goal] if closed_goal is not None and phase!='release' else target
            t.physics(command, step_s, ramp=True)
        t.physics(t.goal, .18)
        now = t.world.measure()
        report['phases'][phase] = now
        residual = float(1000*np.linalg.norm(t.point(t.goal)-np.asarray(now['tip'])))
        if residual > 1.:
            raise TrialStop(f'{phase} missed its waypoint by {residual:.2f} mm')


RETAINED_LIFT_FAILURE = 'Pickup did not retain an upright bilateral lift'
CARRY_RETENTION_FAILURE = 'Carry did not meet the bilateral retention and upright arrival criterion'
LANDING_FAILURE = 'Piece did not settle upright, detached and supported within 5 mm'
POST_WITHDRAWAL_LANDING_FAILURE = 'Piece did not stay detached and settled within 5 mm after withdrawal'


def available_carry_heights(scene, source, destination):
    if scene == 'clear' and (source.endswith('1') or destination.endswith('1')):
        return CARRY_HEIGHTS + LOCAL_HEIGHTS
    return CARRY_HEIGHTS


def require_retained_lift(raised):
    if (raised['board_gap_m'] < .002 or raised['board_contacts'] or
            min(raised['jaw_force_n']) < .003 or raised['tilt_deg'] >= 14):
        raise TrialStop(RETAINED_LIFT_FAILURE)


def landing_status(t, destination, *, allow_touch=False):
    now = t.world.measure()
    error = float(1000*np.linalg.norm(np.asarray(now['xyz'])[:2]-location(destination)[:2]))
    forces = now['jaw_force_n']
    detached = max(forces)<.01
    light_touch = allow_touch and min(forces)<.003 and max(forces)<.025
    settled = bool(error<=5 and now['tilt_deg']<14 and now['board_contacts']
                   and (detached or light_touch) and now['linear_speed_m_s']<.002)
    return now, error, settled, detached


def wait_for_landing(t, destination, *, allow_touch=False):
    # Check repeatability across exposures at rest. A low-velocity instant
    # during a bounce is insufficient for starting the withdrawal.
    previous = None
    for sample in range(25):
        status = landing_status(t, destination, allow_touch=allow_touch)
        if status[2]:
            xyz = np.asarray(status[0]['xyz'])
            if previous is not None and np.linalg.norm(xyz-previous)<.0001:
                return status
            previous = xyz
        if sample<24:
            t.physics(t.goal, .079)
    return status[0], status[1], False, status[3]


def neighbor_monitor(world, neighbors, t, report):
    params = {'physicsClientId': world.client}
    snapshot = {s: pb.getBasePositionAndOrientation(b, **params) for s, b in neighbors.items()}
    step = world.step

    def checked_step():
        step()
        for square, body in neighbors.items():
            for name, mover in (('arm', world.robot), ('piece', world.piece)):
                contact = pb.getContactPoints(mover, body, **params)
                if contact and any(c[9] > .0001 or c[8] < -MODEL_TOL for c in contact):
                    report['neighbor_contact'] = dict(square=square, mover=name, phase=t.phase,
                                                      tick=world.time, peak_force_n=max(c[9] for c in contact))
                    raise TrialStop(f'Unintended {name} contact with {square}')
                if world.time % 8 == 0:
                    label = f'{name}_{square}'
                    value = 1000*gap(world, mover, body)
                    prior = report['live_neighbor_minima'].get(label)
                    if prior is None or value < prior['gap_mm']:
                        report['live_neighbor_minima'][label] = dict(gap_mm=value, phase=t.phase)
    world.step = checked_step
    return snapshot


def guard_shoulder_surround(t, report):
    """Use the existing geometric shoulder rule instead of the false surround impulse."""
    world = t.world
    pb.setCollisionFilterPair(world.robot, world.board, world.links['shoulder_link'], -1, 0,
                              physicsClientId=world.client)
    step = world.step

    def checked_step():
        step()
        if world.time==1 or world.time % 8==0:
            clearance = shoulder_board_gap(world, world.joints_now()[0])
            prior = report.get('min_guarded_shoulder_gap_mm', np.inf)
            report['min_guarded_shoulder_gap_mm'] = min(prior, 1000*clearance)
            if clearance < -MODEL_TOL:
                raise TrialStop(f'Shoulder violated board clearance ({1000*clearance:.3f} mm)')
    world.step = checked_step


def bench_limit_violation(t, q):
    """Check the reviewed degree and normalized jaw ranges in the sampled path."""
    position = arm_from_model(t.geo.profile, q[:5])
    scale, offset = t.geo.jaw_fit
    position['gripper'] = (q[5] - offset) / scale
    return next((name for name, (lo, hi) in t.args.bench['limits'].items()
                 if not lo <= position[name] <= hi), None)


def execute_shoulder_test_lift(t, query, neighbors, report, closed_goal):
    from manipulation.controller.supervised_transfer_plan import shoulder_rise

    joints = t.world.joints_now()
    resting = t.world.piece_pose()
    attachment = np.linalg.solve(t.geo.fk(joints), resting)

    def lift_only(_):
        route = Route(query, joints)
        shoulder_rise(query, route, 'lift')
        return route

    floor = min(gap(t.world, t.world.piece, t.world.board) - MODEL_TOL, -MODEL_TOL)
    _, lift = choose(report, 'test_lift', [(0.004, (), lift_only)], query, resting, neighbors,
                     attachment, lift_floor=floor)
    execute(t, lift, report, closed_goal=closed_goal)
    require_retained_lift(report['phases']['lift'])


def run_simulation(job, *, variation=None, bench=None, neighbors=None, piece_profile=None, latched_test_lift=False,
                   carry_height=None):
    output, scene, kind, shim, detours, source_square, destination, archived_wrist, shoulder_guard = job
    if bench is not None and shoulder_guard:
        raise ValueError('Bench feasibility requires the entire board collision geometry')
    output.mkdir()
    neighbors = SCENES[scene] if neighbors is None else tuple(neighbors)
    compact_source = source_square if scene=='clear' and source_square in COMPACT_SOURCES else None
    h1_release = scene=='clear' and destination=='h1'
    compact_rook = compact_source and kind=='rook'
    steep_knight = compact_source=='e1' and kind=='knight'
    pair = f'{source_square}-{destination}'
    compact_entry = destination[0]+'3' if scene=='clear' and pair in ('d4-d1','e4-e1') else None
    close_landing = (pair,kind)==('c4-g4','knight') or (
        scene=='clear' and (pair,kind) in (('c4-c1','knight'),('g4-g1','pawn')))
    combined_rook = scene=='combined' and (pair,kind)==('c4-g4','rook')
    a1_knight = scene=='clear' and (pair,kind)==('a1-a4','knight')
    extra_exit = scene=='clear' and (pair,kind) in (('c4-c1','king'),('g1-g4','knight'))
    retreat_corridor = compact_entry or ('c3' if scene=='clear' and (pair,kind)==('c4-c1','king') else None)
    side_release = h1_release or compact_rook or (compact_source and kind=='knight') or (
        compact_entry or close_landing or a1_knight or extra_exit)
    release_gap = .0004 if compact_entry or close_landing else None
    report = dict(scene=scene, piece=kind, pair=f'{source_square}-{destination}', neighbors=neighbors,
                  start_tip_mm=(1000*START).tolist(), sim_base_shim_mm=shim, planner_only=True,
                  plans={}, phases={}, neighbor_contact=None, live_neighbor_minima={},
                  detours=detours, shoulder_surround_guard=shoulder_guard)
    heights = available_carry_heights(scene, source_square, destination)
    if carry_height is not None and carry_height not in heights:
        raise ValueError('Requested carry height is outside the available routes')
    delivery_options = [(z, ()) for z in heights]
    if detours:
        delivery_options += [(z, BYPASS) for z in CARRY_HEIGHTS[:2]]
    if carry_height is not None:
        delivery_options = [option for option in delivery_options if option[0] == carry_height]
    with (output/'trace.jsonl').open('w') as trace:
        t = setup(kind, shim, source_square, destination, trace=trace, output=output,
                  archived_wrist=archived_wrist, variation=variation, bench=bench, piece_profile=piece_profile)
        query = setup(kind, shim, source_square, destination, archived_wrist=archived_wrist,
                      variation=variation, bench=bench, piece_profile=piece_profile)
        if variation is not None:
            report['variation'] = asdict(variation)
        if steep_knight:
            # A deeper seat restores contact with the fixed pad on this approach.
            t.grasp_offset = query.grasp_offset = (-5., -3.)
            if destination=='e4':
                # Keep the steep e1 grasp from twisting out of the pads during lift.
                t.grasp_wrist_delta_deg = query.grasp_wrist_delta_deg = 5.
        if a1_knight:
            t.grasp_wrist_delta_deg = query.grasp_wrist_delta_deg = 5.
        if close_landing and kind=='pawn':
            t.grasp_wrist_delta_deg = query.grasp_wrist_delta_deg = -3.
        if combined_rook:
            t.grasp_wrist_delta_deg = query.grasp_wrist_delta_deg = 3.
        if scene=='clear' and kind=='knight' and pair in ('e4-e1','f4-f1'):
            t.grasp_offset = query.grasp_offset = (-4.5, -2.)
        report['grasp'] = dict(tool_offset_mm=t.grasp_offset, tip_height_mm=1000*t.height,
                               wrist_delta_deg=t.grasp_wrist_delta_deg)
        report['board_from_base'] = t.geo.board_from_base.tolist()
        report['wrist_flex_limits_deg'] = t.world.materials.get('wrist_flex_limits_deg')
        live = spawn_neighbors(t.world, neighbors)
        fixed = spawn_neighbors(query.world, neighbors)
        params = {'physicsClientId': t.world.client}
        try:
            if bench is not None:
                stationary_gap = gap(t.world, t.world.robot, t.world.board)
                report['stationary_board_gap_mm'] = 1000 * stationary_gap
                report['measured_start_tip_mm'] = (1000 * t.point(t.goal)).tolist()
                report['measured_start_raw'] = bench['start_ticks']
                if stationary_gap < 0:
                    raise Blocked('initialize', f'Current arm overlaps the modeled board by {-1000*stationary_gap:.2f} mm')
                for square, body in live.items():
                    if gap(t.world, t.world.robot, body) < NEIGHBOR_MARGIN:
                        raise Blocked('initialize', f'Current arm is within {1000 * NEIGHBOR_MARGIN:g} mm of the neighbour on {square}')
            if shoulder_guard:
                guard_shoulder_surround(t, report)
            t.physics(t.goal, .65)
            neighbor_start = neighbor_monitor(t.world, live, t, report)
            for square, (pos, rot) in neighbor_start.items():
                pb.resetBasePositionAndOrientation(fixed[square], pos, rot, physicsClientId=query.world.client)
            source = t.world.piece_pose()
            if variation is not None:
                query.pickup_center = source[:2, 3] + query.target_error
            report['source_initial_xyz_mm'] = (1000*source[:3, 3]).tolist()
            game_demo = bench is not None and bench.get('game_demo', False)
            approach_heights = pickup_transit_heights(kind, source_square, destination, bench=bench is not None,
                                                      game_demo=game_demo)
            if compact_source:
                pitches = (80.,90.,95.,100.,105.,110.)
                if compact_rook:
                    # e1's radial approach retained the rook upright at 84°.
                    pitches = ((84.,85.) if compact_source=='e1' else (85.,)) + pitches
                if steep_knight:
                    pitches = (100.,80.,90.,95.,105.,110.)
                candidates = ((z, (p, side), lambda h, v: compact_pickup(query, source_square, t.goal, h, *v))
                              for p, z, side in itertools.product(pitches, (.006,.004), (0.,5.)))
                _, grasp = choose(report, 'compact-approach', candidates, query, source, fixed, stop_at_block=True)
                report['compact_pickup'] = grasp.compact
            else:
                reference_approach = bench is not None and (kind, source_square, destination) == ('pawn', 'c4', 'g4')
                taught_roll = query.taught_pickup_roll if latched_test_lift and piece_profile and kind == 'rook' else None

                def approach(height, hover_option=(None, False)):
                    order, raised = hover_option
                    return pickup(query, source_square, t.goal, transit=height, reference_approach=reference_approach,
                                  elbow_order=order, raised_hover=raised, wrist_roll=taught_roll)

                hover_options = (option if game_demo else ()
                                 for option in pickup_hover_options(kind, source_square, destination, game_demo))
                candidates = ((z, options, approach) for z, options in itertools.product(approach_heights, hover_options))
                _, grasp = choose(report, 'approach', candidates, query, source, fixed, engage_descent=kind not in REVISED)

            if bench and bench.get('pickup_only'):
                execute(t, grasp, report)
                execute_shoulder_test_lift(t, query, fixed, report, grasp.q[5])
                report.update(outcome='passed', grip_retained=True)
                return report

            # This steep grasp needs a near-upright release angle and a lower
            # exit corridor to clear the fixed pad within the wrist limits.
            release_pitch = np.deg2rad(109.) if steep_knight else None
            delivery_pose = dict(release_pitch=release_pitch, compact_entry=compact_entry, release_gap=release_gap)
            # Check a nominal carried envelope and empty exit before any pick command.
            ideal = np.linalg.solve(query.geo.fk(grasp.q), source)
            start_z = min(gap(t.world, t.world.piece, t.world.board)-MODEL_TOL, -MODEL_TOL)
            height, nominal = choose(report, 'nominal_delivery',
                ((z, via, lambda h, v=(): deliver(query, destination, grasp.q, ideal, h, via=v,
                                                 compact_source=compact_source, **delivery_pose))
                 for z, via in delivery_options),
                query, source, fixed, ideal, lift_floor=start_z)
            settled_guess = (settled_pose_from_release(destination, query.geo.fk(nominal.q) @ ideal)
                             if bench is not None else piece_pose(destination))
            report['nominal_settled_pose'] = settled_guess.tolist()
            retreat_options = LOCAL_HEIGHTS if steep_knight or (destination.endswith('1') and scene=='clear') else ()
            exits = ((-.004,), (.004,)) if side_release else ((),)
            retreat_heights = sorted({TRANSIT_Z, height, .075, .092, *retreat_options})
            choose(report, 'nominal_withdrawal',
                   ((z, side, lambda h, v=(0.,): withdraw(query, nominal.q, h, side_exit=v[0], corridor=retreat_corridor))
                    for z, side in itertools.product(retreat_heights, exits)), query, settled_guess, fixed)
            execute(t, grasp, report)
            bench_carry = bench is not None and (kind, pair) in (('queen', 'c4-g4'), ('rook', 'c3-f6'))
            keep_close_goal = latched_test_lift or kind in REVISED or compact_source or combined_rook or bench_carry or (
                h1_release and kind=='queen')
            closed_goal = grasp.q[5] if keep_close_goal else None
            report['latched_close_goal_ticks'] = query.geo.ticks(grasp.q)['gripper'] if keep_close_goal else None
            slow_carry = bool(compact_source or compact_entry or a1_knight) or (h1_release and (kind in REVISED or kind=='queen'))
            preclose = report['phases']['pickup-descent']
            report['preclose_target_shift_mm'] = float(1000*np.linalg.norm(
                np.asarray(preclose['xyz'])[:2]-source[:2, 3]))

            if latched_test_lift:
                execute_shoulder_test_lift(t, query, fixed, report, closed_goal)
                report['phases']['test-lift'] = report['phases'].pop('lift')

            # Rebuild after closing from measured encoder-equivalent joints and the
            # simulated held transform. The simulator never constrains the piece.
            joints = t.world.joints_now()
            measured = t.world.piece_pose()
            attached = np.linalg.solve(t.geo.fk(joints), measured)
            start_z = min(gap(t.world, t.world.piece, t.world.board)-MODEL_TOL, -MODEL_TOL)
            height, delivery = choose(report, 'after_close',
                ((z, via, lambda h, v=(): deliver(query, destination, joints, attached, h, via=v,
                                                 compact_source=compact_source, **delivery_pose))
                 for z, via in delivery_options),
                query, measured, fixed, attached, lift_floor=start_z)
            report['carry_height_mm'] = height * 1000

            lift = Route(t, joints)
            lift.edges = [edge for edge in delivery.edges if edge[0] in ('lift','lift-clear')]
            execute(t, lift, report, closed_goal=closed_goal, slow_carry=slow_carry)
            raised = report['phases'].get('lift-clear',report['phases']['lift'])
            require_retained_lift(raised)

            joints = t.world.joints_now()
            measured = t.world.piece_pose()
            attached = np.linalg.solve(t.geo.fk(joints), measured)
            height, delivery = choose(report, 'after_lift',
                ((z, via, lambda h, v=(): deliver(query, destination, joints, attached, h, via=v,
                                                 **delivery_pose))
                 for z, via in delivery_options if z>=height),
                query, measured, fixed, attached)
            report['carry_height_mm'] = height*1000
            report['carry_via'] = delivery.via
            if h1_release or compact_rook or steep_knight or compact_entry or close_landing or a1_knight:
                delivery.edges = [edge for edge in delivery.edges if edge[0] in ('lift','carry')]
                execute(t, delivery, report, closed_goal=closed_goal, slow_carry=slow_carry)
                # The piece can shift under load during the carry. Use the
                # current held pose for release clearance and XY centering.
                joints = t.world.joints_now()
                measured = t.world.piece_pose()
                attached = np.linalg.solve(t.geo.fk(joints), measured)
                _, delivery = choose(report, 'after_carry', ((height, (), lambda _: place(
                    Route(query, joints), destination, attached, release_pitch, release_gap,
                    compact=bool(compact_entry))),), query, measured, fixed, attached)
            if close_landing:
                delivery.edges = [edge for edge in delivery.edges if edge[0]=='placement-hover']
                execute(t, delivery, report, closed_goal=closed_goal, slow_carry=slow_carry)
                joints = t.world.joints_now()
                measured = t.world.piece_pose()
                attached = np.linalg.solve(t.geo.fk(joints), measured)
                _, delivery = choose(report, 'after_hover', ((height, (), lambda _: lower_and_open(
                    Route(query, joints), destination, attached, release_gap)),), query, measured, fixed, attached)
            execute(t, delivery, report, closed_goal=closed_goal, slow_carry=slow_carry,
                    slow_release=h1_release or bool(compact_source or compact_entry or close_landing))
            t.phase = 'settle'
            t.physics(t.goal, .65)
            if side_release:
                now,error,rested,detached = wait_for_landing(t, destination, allow_touch=True)
            else:
                now,error,rested,detached = landing_status(t,destination)
            report['phases']['settle'] = now
            report['landing_error_mm'] = error
            report['landing_5mm'] = rested and detached
            if not rested:
                raise TrialStop(LANDING_FAILURE)

            retreat_heights = sorted({TRANSIT_Z, height, .075, .092, *retreat_options})
            _, retreat = choose(report, 'after_release',
                ((z, side, lambda h, v=(0.,): withdraw(query, t.world.joints_now(), h, side_exit=v[0], corridor=retreat_corridor))
                 for z, side in itertools.product(retreat_heights, exits)), query, t.world.piece_pose(), fixed)
            execute(t, retreat, report)
            if side_release:
                t.phase = 'after-return-settle'
                now,error,rested,detached = wait_for_landing(t, destination)
                report['phases'][t.phase] = now
                report['landing_5mm'] = rested and detached
                if not report['landing_5mm']:
                    raise TrialStop(POST_WITHDRAWAL_LANDING_FAILURE)
            report['outcome'] = 'passed'
        except Blocked as exc:
            report.update(outcome='blocked', failure_phase=exc.phase, reason=str(exc))
        except (TrialStop, ValueError) as exc:
            report.update(outcome='failed', failure_phase=t.phase, reason=str(exc))
        finally:
            if bench and bench.get('pickup_only'):
                report['scope'] = 'pickup_only'
                report.setdefault('grip_retained', False)
            else:
                report['grip_retained'] = bool('carry' in report['phases'] and t.carry and all(
                    min(x['jaw_force_n'])>=.003 and x['board_gap_m']>.001 for x in t.carry)
                    and t.carry[-1]['tilt_deg']<14)
            if report.get('outcome')=='passed' and not report['grip_retained']:
                report.update(outcome='failed', failure_phase='carry',
                              reason=CARRY_RETENTION_FAILURE)
            report['physics_ticks'] = t.world.time
            report['final'] = t.world.measure()
            if 'neighbor_start' in locals():
                report['neighbor_shift_mm'] = {s: float(1000*np.linalg.norm(np.subtract(
                    pb.getBasePositionAndOrientation(b, **params)[0], neighbor_start[s][0]))) for s,b in live.items()}
            pb.disconnect(query.world.client)
            pb.disconnect(t.world.client)
            save(output/'summary.json', report)
    return report


def transfers(output, shim, workers, scenes, detours, pieces=KINDS,
              pairs=((SOURCE, DESTINATION),), archived_wrist=False, shoulder_guard=False):
    directory = output/'transfers'
    directory.mkdir()
    jobs = []
    for (source, destination), scene, kind in itertools.product(pairs, scenes, pieces):
        name = f'{scene}-{kind}' if pairs==((SOURCE, DESTINATION),) else f'{source}-{destination}-{scene}-{kind}'
        jobs.append((directory/name, scene, kind, shim, detours, source, destination, archived_wrist, shoulder_guard))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run_simulation, jobs))
    assert len(results)==len(scenes)*len(pieces)*len(pairs)
    save(output/'transfers.json', results)
    return results


def plot(output, rows, filename='board-map.png'):
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    fig, axes = plt.subplots(2, 2, figsize=(9.8, 9.4), layout='constrained')
    cmap = ListedColormap(['#f4eeee', '#f3c5b0', '#edb872', '#f2db85', '#d7e3a2', '#a6d5cb', '#417d83'])
    indexed = {(r['square'], r['piece']): r for r in rows}
    panels = itertools.product(('reach', 'clear'), ROLES)
    for ax, (metric, mode) in zip(axes.flat, panels, strict=True):
        counts = np.array([sum(indexed[s,p][mode][metric] for p in KINDS) for s in SQUARES]).reshape(8,8)
        ax.imshow(counts, origin='lower', cmap=cmap, norm=BoundaryNorm(np.arange(-.5, 7.5), cmap.N))
        for y,x in np.ndindex(counts.shape):
            ax.text(x,y,str(counts[y,x]),va='center',ha='center',fontsize=11,
                    color='white' if counts[y,x]==6 else '#1f2937')
        ax.set_title(f'{mode.title()} · {"IK reach" if metric=="reach" else "clearance pass"}', fontsize=13, weight='bold')
        ax.set_xticks(range(8), list('abcdefgh'))
        ax.set_yticks(range(8), list('12345678'))
        ax.set_xticks(np.arange(-.5, 8), minor=True)
        ax.set_yticks(np.arange(-.5, 8), minor=True)
        ax.grid(which='minor', color='white')
        ax.tick_params(which='both', length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle('Board reach and clearance by square (out of six piece types)', fontsize=15, weight='bold')
    fig.savefig(output/filename, dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--base-shim-mm', type=float, default=1.5)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--only', choices=('map', 'transfers'))
    parser.add_argument('--scene', action='append', choices=tuple(SCENES))
    parser.add_argument('--piece', action='append', choices=KINDS)
    parser.add_argument('--pair', action='append', help='clear-board source-destination square pair')
    parser.add_argument('--archived-wrist', action='store_true',
                        help='derive wrist-flex limits from the archived encoder calibration')
    parser.add_argument('--shoulder-surround-guard', action='store_true',
                        help='check the shoulder geometrically, excluding the documented shallow surround overlap')
    parser.add_argument('--rank', choices=tuple('12345678'), help='limit the static map to one rank')
    parser.add_argument('--board-away-mm', type=float, default=0., help='static map sensitivity along board +Y')
    parser.add_argument('--detours', action='store_true', help='also try the c3–g3 bypass on carry')
    args = parser.parse_args()
    if args.workers < 1 or not np.isfinite(args.base_shim_mm):
        parser.error('Use a positive worker count and a finite simulation base shim')
    if (args.rank or args.board_away_mm) and args.only != 'map':
        parser.error('Use --only map for rank and board offsets')
    if not np.isfinite(args.board_away_mm) or not 0<=args.board_away_mm<=50:
        parser.error('The simulated board shift must be from 0 to 50 mm')
    pairs = tuple(tuple(p.split('-')) for p in dict.fromkeys(args.pair or [f'{SOURCE}-{DESTINATION}']))
    if args.pair and (args.only!='transfers' or args.scene!=['clear'] or args.detours
                     or any(len(pair)!=2 or pair[0]==pair[1] or any(s not in SQUARES for s in pair) for pair in pairs)):
        parser.error('Custom square pairs require --only transfers --scene clear and two distinct valid squares')
    args.output.mkdir(parents=True)
    scenes = tuple(dict.fromkeys(args.scene or SCENES))
    geo, seed = calibration()
    save(args.output/'manifest.json', dict(base_shim_mm=args.base_shim_mm, board_away_mm=args.board_away_mm,
                                            rank=args.rank, registration=calibration()[0].registration,
                                            contact_profile_sha256=hashlib.sha256(PROFILES.read_bytes()).hexdigest(),
                                            profiles=str(PROFILES), pairs=pairs,
                                            wrist_flex_deg=(np.rad2deg(archived_wrist_limits(geo, seed)).tolist()
                                                            if args.archived_wrist else None),
                                            shoulder_surround_guard=args.shoulder_surround_guard,
                                            grasp_revisions=GRASP_REVISIONS,
                                            local_heights_mm=[1000*h for h in LOCAL_HEIGHTS],
                                            scenes={name: SCENES[name] for name in scenes},
                                            bypass=BYPASS if args.detours else (),
                                            carry_heights_mm=[1000*h for h in CARRY_HEIGHTS],
                                            neighbor_margin_mm=1000*NEIGHBOR_MARGIN, joint_step_deg=STEP_DEG,
                                            query_radius_mm=1000*QUERY_RADIUS))
    if args.only in (None, 'map'):
        squares = tuple(s for s in SQUARES if not args.rank or s[1]==args.rank)
        rows = map_board(args.output, args.base_shim_mm, args.workers, squares, args.board_away_mm, args.archived_wrist)
        if not args.rank:
            plot(args.output, rows)
    if args.only in (None, 'transfers'):
        transfers(args.output, args.base_shim_mm, args.workers, scenes, args.detours,
                  tuple(dict.fromkeys(args.piece or KINDS)), pairs, args.archived_wrist, args.shoulder_surround_guard)


if __name__ == '__main__':
    main()
