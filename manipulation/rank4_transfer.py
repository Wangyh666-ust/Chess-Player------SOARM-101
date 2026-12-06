"""Sim-only measured rank-4 references and closed-loop ACT transfer."""
import argparse
import hashlib
import json
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
import pybullet as pb
from PIL import Image
from scipy.optimize import least_squares
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation

from manipulation.calibration import arm_from_model, encoder_act_state
from robot_calibration.collection.start_registration import BENCH_CELL_PITCH_M, Registration, level_pose, median_fit
from robot_calibration.kinematics import Robot, URDF, board_landmark, fixed_tip_point, gripper_link_pose
from robot_calibration.records import ARM, JOINTS

REAL = Path('runs/robot-calibration')
REMOTE = Path('runs/remote')
ASSETS = Path('simulation/runtime/calibration/manipulation_20261109_v1/assets')
DRAG = 'planner-f4-placement-1795569624777647533'
MANUAL = ('manual-f4-low-hover-1795504358131418895', 'manual-f4-low-hover-1795504562589870885')
PILOT = REMOTE / 'f4-sim-blender-descent-r1'
BLENDER = Path('.local-blender/blender-4.5.15-linux-x64/blender')
DT = 1 / 240
CONTACT_INSET_M = .00095
JAW_LINKS = ('fixed_jaw_collision', 'moving_jaw_so101_v1_link')
TAPE_LINKS = ('fixed_tape_collision', 'moving_tape_collision')
GRASP = REMOTE / 'e4-act-stages-r1/grasp.pt'
PLACE = REMOTE / 'f4-placement-wrist-alignment-r1/place.pt'


def read(path):
    return json.loads(path.read_text())


def events(run):
    return [json.loads(line) for line in (REAL / run / 'samples.jsonl').read_text().splitlines()]


def first(rows, event):
    return next(row for row in rows if row['event'] == event)


def payload(row):
    return row.get('values', row)


def arm_frame(pos, quaternion):
    frame = np.eye(4)
    frame[:3, :3] = Rotation.from_quat(quaternion).as_matrix()
    frame[:3, 3] = pos
    return frame


def calibration(rows):
    first_row = first(rows, 'preflight')
    return (first_row['values'] if 'values' in first_row else first_row['session']['hardware'])['calibration']


def location(square, z=0):
    return board_landmark(square, BENCH_CELL_PITCH_M, z)[:3]


def recorded_frame(run, view, when, rows):
    import cv2

    path = REAL / run / view
    origin = payload(first(rows, 'camera_setup'))['origin_monotonic']
    with (path / 'frames.jsonl').open() as index:
        sample = min(map(json.loads, index), key=lambda r: abs(
            (r['read_end_s'] + r['read_start_s']) / 2 + origin - when))
    video = cv2.VideoCapture(str(path / 'video.avi'))
    try:
        video.set(cv2.CAP_PROP_POS_FRAMES, sample['frame'])
        ok, frame = video.read()
        if not ok:
            raise RuntimeError(f"Could not decode {path} frame {sample['frame']}")
        return sample['frame'], frame
    finally:
        video.release()


@lru_cache
def manual_registration(run):
    rows = events(run)
    when = first(rows, 'manual_f4_low_hover')['feedback_monotonic']
    registrar = Registration()
    obs = []
    for offset in (-2, -1, 0, 1, 2):
        index, frame = recorded_frame(run, 'fixed', when + offset, rows)
        fit = registrar.measure(frame, manual=True)
        if 'board' in fit:
            obs.append(fit | {'frame': index})
    if not obs:
        raise ValueError(f'No usable board registration in {run}')
    best = min(obs, key=lambda r: r['board']['fit_rms_px'])
    return best, [r for r in obs if 'q' in r]


class Geometry:
    def __init__(self, run, rows):
        registered = run if (REAL / run / 'registration.json').exists() else DRAG
        obs = read(REAL / registered / 'registration.json')['observations']
        self.base_from_board = level_pose(median_fit(obs)['q'])
        self.board_from_base = np.linalg.inv(self.base_from_board)
        self.fixed = np.linalg.inv(obs[len(obs) // 2]['board']['T_camera_from_board'])
        self.registration = registered
        if run in MANUAL:
            fixed, fits = manual_registration(run)
            base_source = run
            if not fits:
                # Marker 20 is hidden in the first recording. The two fixed
                # camera board fits are close, so use the companion base fit.
                base_source = MANUAL[1]
                _, fits = manual_registration(base_source)
            self.base_from_board = level_pose(median_fit(fits)['q'])
            self.board_from_base = np.linalg.inv(self.base_from_board)
            self.fixed = np.linalg.inv(fixed['board']['T_camera_from_board'])
            self.registration = dict(base_source=base_source, base_frames=[r['frame'] for r in fits],
                                     fixed_source=run, fixed_frame=fixed['frame'])
        self.profile = read(REAL / 'calibration-delivery-20261119/profile.json')
        self.cal = calibration(rows)
        self.robot = Robot(str(URDF))
        self.tip = fixed_tip_point(read(REAL / 'board23-tip-analysis/filtered/results.json'))
        prior = read(REMOTE / 'e4-blender-pretrain-r1/scene.json')
        self.mount = np.linalg.solve(prior[0]['board_from_gripper'], prior[0]['pose'][1])
        self.jaw_fit = np.polyfit([r['state'][5] for r in prior], [r['angle'] for r in prior], 1)

    def command(self, ticks):
        state = encoder_act_state(self.profile, self.cal, ticks)
        return np.r_[state[:5], np.polyval(self.jaw_fit, state[5])]

    def ticks(self, joints):
        degrees = arm_from_model(self.profile, joints[:5])
        result = {j: round(degrees[j] * 4095 / 360 + (self.cal[j]['range_min'] +
                    self.cal[j]['range_max']) / 2) for j in ARM}
        jaw = self.cal['gripper']
        scale, offset = self.jaw_fit
        raw = round((joints[5] - offset) / scale * (jaw['range_max'] - jaw['range_min']) / 100 + jaw['range_min'])
        result['gripper'] = int(np.clip(raw, jaw['range_min'], jaw['range_max']))
        return result

    def fk(self, joints):
        return self.board_from_base @ gripper_link_pose(self.robot, joints[:5])


class World:
    def __init__(self, geometry, initial, piece, yaw, board_mu, jaw_mu, grip_force,
                 piece_mu=.6, mass_g=3., asset_dir=None, collision_parts=('board', 'piece', 'jaws'),
                 tape_urdf=None, tape_stiffness=None, tape_damping=1., contact_knight_urdf=None,
                 piece_kind='knight'):
        self.geometry = geometry
        self.client = pb.connect(pb.DIRECT)
        params = {'physicsClientId': self.client}
        pb.setPhysicsEngineParameter(fixedTimeStep=DT, numSolverIterations=100,
                                     deterministicOverlappingPairs=1, **params)
        pb.setGravity(0, 0, -9.81, **params)
        flags = pb.URDF_USE_INERTIA_FROM_FILE | pb.URDF_IGNORE_VISUAL_SHAPES
        mesh_board = asset_dir is not None and 'board' in collision_parts
        self.board_gap_limit = .008 if mesh_board else .12
        if mesh_board:
            self.board = pb.loadURDF(str(asset_dir / 'board.urdf'), useFixedBase=True, flags=flags, **params)
        else:
            self.board = pb.createMultiBody(0, pb.createCollisionShape(
                pb.GEOM_BOX, halfExtents=[.101, .099, .00865], **params),
                basePosition=[.101, .099, -.00865], **params)
        pose = geometry.board_from_base
        robot_urdf = asset_dir / 'robot.urdf' if asset_dir and 'jaws' in collision_parts else ASSETS / 'robot_windows.urdf'
        self.robot = pb.loadURDF(str(tape_urdf or robot_urdf), pose[:3, 3],
                                 Rotation.from_matrix(pose[:3, :3]).as_quat(),
                                 useFixedBase=True, flags=flags, **params)
        mapping = [pb.getJointInfo(self.robot, j, **params)
                   for j in range(pb.getNumJoints(self.robot, **params))]
        self.joints = [next(info[0] for info in mapping if info[1].decode() == j)
                       for j in JOINTS]
        self.links = {info[12].decode(): info[0] for info in mapping}
        piece_dir = asset_dir if asset_dir and 'piece' in collision_parts else ASSETS
        self.piece = pb.loadURDF(str(contact_knight_urdf or piece_dir / f'{piece_kind}.urdf'), piece,
                                 pb.getQuaternionFromEuler([0, 0, yaw]), flags=flags, **params)
        self.com = np.asarray(pb.getDynamicsInfo(self.piece, -1, **params)[3])
        prior_mass, _, inertia = pb.getDynamicsInfo(self.piece, -1, **params)[:3]
        if mass_g / 1000 != prior_mass:
            pb.changeDynamics(self.piece, -1, mass=mass_g / 1000,
                              localInertiaDiagonal=np.asarray(inertia) * (mass_g / 1000 / prior_mass), **params)
        self.force = [5.] * 5 + [grip_force]
        for body, link, mu in [(self.board, -1, board_mu), (self.piece, -1, piece_mu)] + [
            (self.robot, self.links[name], jaw_mu) for name in JAW_LINKS
        ]:
            pb.changeDynamics(body, link, collisionMargin=.00005, restitution=0.,
                              spinningFriction=.001, rollingFriction=.001, **params)
            # Bullet can ignore lateralFriction when combined with collisionMargin.
            pb.changeDynamics(body, link, lateralFriction=mu, **params)
        self.materials = dict(board_mu=board_mu, jaw_mu=jaw_mu, grip_force_nm=grip_force,
                              piece_mu=piece_mu, piece_mass_kg=pb.getDynamicsInfo(self.piece, -1, **params)[0])
        if asset_dir:
            self.materials['collision_assets'] = dict(
                directory=str(asset_dir), parts=list(collision_parts), board_gap_limit_m=self.board_gap_limit,
                manifest_sha256=hashlib.sha256((asset_dir / 'collision-manifest.json').read_bytes()).hexdigest())
        self.tape_links = [self.links[name] for name in TAPE_LINKS] if tape_urdf else []
        self.deform_tape = contact_knight_urdf is not None
        self.jaw_links = [[self.links[name]] for name in JAW_LINKS]
        if tape_urdf:
            compliance = {} if tape_stiffness is None else dict(
                contactStiffness=tape_stiffness, contactDamping=tape_damping)
            for side, pad in zip(self.jaw_links, self.tape_links, strict=True):
                if self.deform_tape:
                    # The taped faces own knight contact. Keep the rigid hulls for board contact.
                    pb.setCollisionFilterPair(self.robot, self.piece, side[0], -1, 0, **params)
                side.append(pad)
                pb.changeDynamics(self.robot, pad, restitution=0., **compliance, **params)
                pb.changeDynamics(self.robot, pad, lateralFriction=jaw_mu, **params)
            self.materials['tape_contact'] = dict(
                stiffness_n_m=tape_stiffness, damping_ns_m=tape_damping if compliance else None,
                lateral_friction=jaw_mu,
                plastic_knight_contact=not self.deform_tape, render_deformation=self.deform_tape,
                urdf_sha256=hashlib.sha256(tape_urdf.read_bytes()).hexdigest(),
                collision_shapes=[len(pb.getCollisionShapeData(self.robot, link, **params))
                                  for link in self.tape_links],
            )
            if self.deform_tape:
                self.materials['tape_contact'].update(
                    hull_inset_m=CONTACT_INSET_M,
                    knight_urdf_sha256=hashlib.sha256(contact_knight_urdf.read_bytes()).hexdigest())
        for j, q in zip(self.joints, initial, strict=True):
            pb.resetJointState(self.robot, j, q, **params)
        self.time = 0
        self.command(initial)
        np.testing.assert_allclose(self.link(), geometry.fk(initial), atol=1e-5)

    def command(self, target):
        pb.setJointMotorControlArray(self.robot, self.joints, pb.POSITION_CONTROL,
                                     targetPositions=target, forces=self.force,
                                     positionGains=[.3] * 5 + [.15], velocityGains=[1.] * 6,
                                     physicsClientId=self.client)

    def joints_now(self):
        return np.asarray([s[0] for s in pb.getJointStates(self.robot, self.joints, physicsClientId=self.client)])

    def link(self):
        state = pb.getLinkState(self.robot, self.links['gripper_link'], computeForwardKinematics=True,
                                physicsClientId=self.client)
        return arm_frame(*state[4:6])

    def step(self):
        pb.stepSimulation(physicsClientId=self.client)
        self.time += 1

    def piece_pose(self):
        pose = arm_frame(*pb.getBasePositionAndOrientation(self.piece, physicsClientId=self.client))
        pose[:3, 3] -= pose[:3, :3] @ self.com
        return pose

    def measure(self):
        params = {'physicsClientId': self.client}
        pose = self.piece_pose()
        supported = pb.getContactPoints(self.piece, self.board, **params)
        distance = pb.getClosestPoints(self.piece, self.board, self.board_gap_limit, **params)
        grip = pb.getContactPoints(self.robot, self.piece, **params)
        arm_board = pb.getContactPoints(self.robot, self.board, **params)
        v, w = pb.getBaseVelocity(self.piece, **params)
        return dict(t=self.time * DT, xyz=pose[:3, 3].tolist(),
                    orientation_xyzw=Rotation.from_matrix(pose[:3, :3]).as_quat().tolist(),
                    tilt_deg=float(np.degrees(np.arccos(np.clip(pose[2, 2], -1., 1.)))),
                    board_gap_m=min((c[8] for c in distance), default=self.board_gap_limit),
                    board_force_n=sum(c[9] for c in supported), board_contacts=len(supported),
                    arm_board_force_n=sum(c[9] for c in arm_board),
                    jaw_force_n=[sum(c[9] for c in grip if c[3] in side) for side in self.jaw_links],
                    tape_force_n=[sum(c[9] for c in grip if c[3] == pad) for pad in self.tape_links],
                    linear_speed_m_s=np.linalg.norm(v), angular_speed_rad_s=np.linalg.norm(w),
                    joints=self.joints_now().tolist(), tip=(self.link() @ self.geometry.tip)[:3].tolist())

    def snapshot(self):
        state = dict(joints=self.joints_now().tolist(), board_from_base=self.geometry.board_from_base.tolist(),
                     board_from_piece=self.piece_pose().tolist(), fixed=self.geometry.fixed.tolist(),
                     wrist=(self.link() @ self.geometry.mount).tolist())
        if self.deform_tape:
            contacts = pb.getContactPoints(self.robot, self.piece, physicsClientId=self.client)
            state['pad_contacts'] = {
                side: [dict(pad=c[5], knight=c[6], normal=c[7], distance_m=c[8], force_n=c[9])
                       for c in contacts if c[3] == pad and c[9] > .001]
                for side, pad in zip(('fixed', 'moving'), self.tape_links, strict=True)
            }
        return state


class Renderer:
    def __init__(self, output):
        self.output = output.resolve()
        self.frames = self.output / 'frames'
        self.frames.mkdir()
        self.log = (self.output / 'blender.log').open('w')
        self.worker = subprocess.Popen([str(BLENDER.resolve()), '-b', '-t', '4',
                                        '--python-exit-code', '1', '--python', 'manipulation/rank4_blender.py'],
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True)
        self.index = 0
        self.audit = (self.output / 'render-states.jsonl').open('w', buffering=1)
        self.maps = {}
        for view in ('fixed', 'wrist'):
            xy = np.load(PILOT / f'{view}-lens.npz')['xy']
            self.maps[view] = xy[..., ::-1].transpose(2, 0, 1)

    def pair(self, world, label, *, piece_mask=False, raw_rgb=False, empty_reference=False):
        prefix = self.frames / f'{self.index:04}-{label}'
        self.index += 1
        request = world.snapshot() | {'prefix': str(prefix), 'piece_mask': piece_mask}
        if raw_rgb:
            request['resolution_percentage'] = 100
        if empty_reference:
            request['empty_reference'] = True
            request.pop('pad_contacts', None)
            # The reference depends on the board and current arm pose only.
            request['board_from_piece'] = np.eye(4).tolist()
        self.audit.write(json.dumps(request | {'physics_t': world.time*DT, 'label': label}) + '\n')
        self.worker.stdin.write(json.dumps(request) + '\n')
        self.worker.stdin.flush()
        for line in self.worker.stdout:
            self.log.write(line)
            if line.strip() == 'RANK4_FRAME_DONE':
                break
        else:
            raise RuntimeError(f'Blender exited before completing {prefix}')
        if piece_mask or empty_reference:
            masks = {view: np.asarray(Image.open(f'{prefix}-{view}-mask-0001.png').convert('L')) > 127
                     for view in self.maps}
            if empty_reference:
                return {view: np.asarray(Image.open(f'{prefix}-{view}.png').convert('RGB'))
                        for view in self.maps}, masks
            return masks, {view: request[view] for view in self.maps}
        if raw_rgb:
            return {view: np.asarray(Image.open(f'{prefix}-{view}.png').convert('RGB'))
                    for view in self.maps}, {view: request[view] for view in self.maps}
        result = []
        for view, coordinates in self.maps.items():
            image = np.asarray(Image.open(f'{prefix}-{view}.png').convert('RGB'))
            scale = image.shape[0] / 360
            warped = np.stack([map_coordinates(channel, (coordinates + .5) * scale - .5, order=1)
                               for channel in image.transpose(2, 0, 1)])
            Image.fromarray(warped.transpose(1, 2, 0)).save(f'{prefix}-{view}-policy.png')
            result.append(warped)
        return result

    def close(self):
        self.worker.stdin.close()
        for line in self.worker.stdout:
            self.log.write(line)
        self.worker.wait(timeout=20)
        self.log.close()
        self.audit.close()


def feedback_trace(rows):
    return [(r['time_monotonic'], payload(r)['registers']['Present_Position'])
            for r in rows if r['event'] == 'feedback']


def replay(args, run, output, variant, render):
    rows = events(run)
    geo = Geometry(run, rows)
    geo.board_from_base[2, 3] += args.base_height_offset_mm / 1000
    geo.base_from_board = np.linalg.inv(geo.board_from_base)
    geo.jaw_fit[1] += variant.get('jaw_offset_rad', 0.)
    drag = run == DRAG
    feedback = feedback_trace(rows)
    if drag:
        if variant.get('full_close'):
            start = first(rows, 'policy_decision')['time_monotonic'] - .2
        else:
            start = first(rows, 'close_result')['time_monotonic'] - 3.
        end = first(rows, 'pickup_check')['time_monotonic'] + .5
    else:
        hover, landing = [r for r in rows if r['event'] == 'manual_f4_low_hover']
        start, end = hover['feedback_monotonic'], landing['feedback_monotonic']
    timeline = np.asarray([t for t, _ in feedback])
    lower, upper = np.searchsorted(timeline, (start, end))
    samples = feedback[max(0, lower - 1):upper + 1]
    times = np.asarray([t - start for t, _ in samples])
    goals = np.asarray([geo.command(q) for _, q in samples])
    z = 0 if drag else variant['hover_mm'] / 1000
    x, y = variant['offset_mm']
    world = World(geo, goals[0], location('e4' if drag else 'f4', z) + [x / 1000, y / 1000, 0],
                  np.deg2rad(variant['yaw_deg']), variant['board_mu'], variant['jaw_mu'], args.grip_force, mass_g=variant.get('mass_g', args.mass_g),
                  asset_dir=args.collision_assets, collision_parts=args.collision_parts,
                  tape_urdf=args.tape_urdf, tape_stiffness=args.tape_stiffness, tape_damping=args.tape_damping,
                  contact_knight_urdf=args.contact_knight_urdf)
    n = round((end - start + .7) / DT)
    frames = set(np.rint(np.linspace(0, n - 1, 9)).astype(int))
    trace = []
    try:
        for i in range(n):
            goal = [np.interp(i * DT, times, joint) for joint in goals.T]
            world.command(goal)
            world.step()
            if i % 4 == 0 or i == n - 1:
                trace.append(world.measure() | {'command': goal, 'recorded_time': start + i * DT})
            if render and i in frames:
                render.pair(world, 'replay')
        with (output / 'trace.jsonl').open('w') as audit:
            for row in trace:
                audit.write(json.dumps(row) + '\n')
        clearance = [r['board_gap_m'] for r in trace]
        return dict(run=run, start_monotonic=start, end_monotonic=end,
                    registration=geo.registration, parameters=world.materials | variant |
                    {'base_height_offset_mm': args.base_height_offset_mm},
                    max_gap_mm=max(clearance) * 1000, min_gap_mm=min(clearance) * 1000,
                    max_tilt_deg=max(r['tilt_deg'] for r in trace),
                    peak_board_force_n=max(r['board_force_n'] for r in trace),
                    first=trace[0], final=trace[-1], xy_travel_mm=float(1000 * np.linalg.norm(
                        np.subtract(trace[-1]['xyz'][:2], trace[0]['xyz'][:2]))))
    finally:
        pb.disconnect(world.client)


def videos(output):
    for view in ('fixed', 'wrist'):
        pattern = str((output / 'frames').resolve() / f'*-{view}-policy.png')
        subprocess.run(['ffmpeg', '-loglevel', 'error', '-filter_threads', '1', '-framerate', '6',
                        '-pattern_type', 'glob', '-i', pattern, '-threads', '2', '-pix_fmt', 'yuv420p',
                        str(output / f'{view}.mp4')], check=True)


def references(args):
    baseline = dict(board_mu=.6, jaw_mu=.6, yaw_deg=0, hover_mm=2., offset_mm=[0., 0.])
    sweep = [{}, {'board_mu': .25}, {'board_mu': .9}, {'jaw_mu': .25}, {'jaw_mu': .9},
             {'yaw_deg': -45}, {'yaw_deg': 45}, {'yaw_deg': 180}, {'offset_mm': [-2., 0.]},
             {'offset_mm': [2., 0.]}, {'hover_mm': .5}, {'hover_mm': 4.}, {'mass_g': 2.}]
    if args.variant:
        variants = json.loads(args.variant)
        sweep = [variants]
    results = []
    for run in (DRAG, *MANUAL):
        directory = args.output / run
        directory.mkdir()
        for i, values in enumerate(sweep):
            if run in values:
                values = values[run]
            if run == DRAG and 'hover_mm' in values:
                continue
            output = directory / f'{i:02}'
            output.mkdir()
            renderer = Renderer(output) if args.render and i == 0 else None
            try:
                result = replay(args, run, output, baseline | values, renderer)
                results.append(result)
                print(run, i, {k: round(result[k], 3) for k in
                      ('max_gap_mm', 'max_tilt_deg', 'xy_travel_mm')}, flush=True)
            finally:
                if renderer:
                    renderer.close()
                    videos(output)
    (args.output / 'summary.json').write_text(json.dumps(results, indent=2) + '\n')


class TrialStop(RuntimeError):
    pass


def placement_shoulder_step(requested_step, current_ticks, handoff_ticks):
    """Allow a small upward correction per decision, preserving the descent bound."""
    if requested_step < -2:
        raise TrialStop('ACT requested more than two upward shoulder ticks')
    if requested_step < 0:
        return requested_step
    descent_limit = handoff_ticks + 13
    if current_ticks >= descent_limit:
        raise TrialStop('ACT did not open within the local descent limit')
    return min(requested_step, descent_limit - current_ticks)


def placement_demo_poses(geo):
    f4_data = PLACE.parent
    rows = read(f4_data / 'training-rows.json')
    first_hold = [next(row for row in rows if row.get('trial') == trial and row['kind'] == 'hold')
                  for trial in read(f4_data / 'data/manifest.json')['trials']]
    f4 = np.median([geo.command(row['ticks']) for row in first_hold], axis=0)
    e4_data = REMOTE / 'e4-act-stages-r1/recovery-local'
    with np.load(e4_data / 'data.npz') as data:
        state = data['state'][0]
    e4 = np.r_[state[:5], np.polyval(geo.jaw_fit, state[5])]
    return {'f4': f4, 'e4': e4}


def transfer(args):
    import torch

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    setup = 'act-e4-f4-e4-1795529927973052817'
    rows = events(setup)
    geo = Geometry(setup, rows)
    demos = placement_demo_poses(geo) if args.demo_placement_handoff else {}
    demo_heights = {square: float((geo.fk(q) @ geo.tip)[2]) for square, q in demos.items()}
    geo.board_from_base[2, 3] += args.base_height_offset_mm / 1000
    geo.base_from_board = np.linalg.inv(geo.board_from_base)
    initial_e4 = min(feedback_trace(rows), key=lambda x: abs(
        x[0] - first(rows, 'operator_confirmed_start_ticks')['time_monotonic']))[1]
    approach_poses = {'e4': initial_e4}
    approach_poses['f4'] = next(r['values']['measured'] for r in rows if
                               r['event'] == 'carry_phase_reached' and r['values']['phase'] == 'lower_to_hover')
    approach_poses['f4']['gripper'] = initial_e4['gripper']
    initial = geo.command(initial_e4)
    arm_lo, arm_hi = geo.robot.lo.copy(), geo.robot.hi.copy()

    def point(q):
        return (geo.fk(q) @ geo.tip)[:3]

    def plan_points(q, target_xyz, phase, *, attitude=None):
        current = q.copy()
        pitch = sum(q[1:4])
        start = point(q)
        count = max(1, int(np.ceil(np.linalg.norm(target_xyz - start) / .001)))
        if attitude is not None:
            count = max(count, int(np.ceil(max(abs(np.asarray(attitude) - [pitch, q[4]])) / np.deg2rad(1))))
        for i, waypoint in enumerate(np.linspace(start, target_xyz, count + 1)[1:], 1):
            target_pitch, wrist_roll = [pitch, q[4]] if attitude is None else (
                np.array([pitch, q[4]]) + (np.asarray(attitude) - [pitch, q[4]]) * i / count)
            wrist = [wrist_roll, q[5]]
            pitch_weight = .25 if attitude is None else 100.

            def residual(x):
                return np.r_[1000 * (point(np.r_[x, wrist]) - waypoint),
                             pitch_weight * (sum(x[1:4]) - target_pitch), .1 * (x - current[:4])]
            fit = least_squares(residual, current[:4],
                                bounds=(arm_lo[:4] + np.deg2rad(5), arm_hi[:4] - np.deg2rad(5)))
            current = np.r_[fit.x, wrist]
            if not fit.success or np.linalg.norm(point(current) - waypoint) > .0003:
                raise TrialStop(f'{phase} IK residual at waypoint {waypoint.tolist()}')
            yield current

    approach_above = list(plan_points(initial, point(initial) + [0, 0, .012], 'approach'))[-1]
    out = args.output
    world = World(geo, approach_above, location('e4') + np.r_[np.asarray(args.source_offset_mm) / 1000, 0],
                  np.deg2rad(args.yaw_deg), args.board_mu, args.jaw_mu, args.grip_force, mass_g=args.mass_g,
                  asset_dir=args.collision_assets, collision_parts=args.collision_parts,
                  tape_urdf=args.tape_urdf, tape_stiffness=args.tape_stiffness, tape_damping=args.tape_damping,
                  contact_knight_urdf=args.contact_knight_urdf)
    renderer = Renderer(out)
    if args.camera_return:
        from manipulation.rank4_vision import KnightLocalizer

        with np.load(args.collision_assets / 'knight.npz') as mesh:
            localizer = KnightLocalizer(mesh['v'], tuple(renderer.maps), {
                view: float(np.load(PILOT / f'{view}-lens.npz')['fov']) for view in renderer.maps})
        # Calibrate the tip-to-piece XY offset and height once at the prior
        # successful e4 handoff. This uses the fixed fixture coordinates.
        reference_offset = point(initial)[:2] - location('e4')[:2] - np.array([-.001, .001])
        reference_offset += np.asarray(args.camera_pickup_offset_mm) / 1000
        checkpoints = [args.grasp, args.place]
    if args.return_place:
        checkpoints.append(args.return_place)
    hashes = {}
    for path in checkpoints:
        with path.open('rb') as model_file:
            hashes[str(path)] = hashlib.file_digest(model_file, 'sha256').hexdigest()
    report = dict(seed=args.seed, registration=setup, base_height_offset_mm=args.base_height_offset_mm,
                  materials=world.materials,
                  checkpoints=hashes, legs=[])
    grasp, place, *special_return = [torch.jit.load(str(path), map_location='cpu').eval()
                                     for path in checkpoints]
    return_place = special_return[0] if special_return else place
    trace = (out / 'trace.jsonl').open('w', buffering=1)
    decisions = (out / 'decisions.jsonl').open('w', buffering=1)
    goal = approach_above.copy()
    phase = 'initialize'
    leg_name = 'e4-f4'

    def physics(target, duration):
        nonlocal goal
        goal = np.asarray(target)
        world.command(goal)
        for i in range(max(1, round(duration / DT))):
            world.step()
            if i % 4 == 0:
                trace.write(json.dumps(world.measure() | dict(leg=leg_name, phase=phase,
                                                              command=goal.tolist())) + '\n')

    def move_joints(target, pause=.12):
        start = world.joints_now()
        n = max(1, int(np.ceil(max(abs(target[:5] - start[:5])) / np.deg2rad(.5))))
        for command in np.linspace(start, target, n + 1)[1:]:
            physics(command, .025)
        physics(target, pause)

    def apply_plan(target_xyz, *, attitude=None):
        for target in plan_points(goal, target_xyz, phase, attitude=attitude):
            move_joints(target, pause=.016)

    def observe_knight(square, label, *, held_z_m=None):
        masks, cameras = renderer.pair(world, label, piece_mask=True)
        try:
            return localizer.estimate(masks, cameras, location(square)[:2], held_z_m=held_z_m)
        except ValueError as exc:
            raise TrialStop(str(exc)) from exc

    def visually_center_placement(square, estimate, threshold_m):
        delta = location(square)[:2] - estimate['xy_m']
        if np.linalg.norm(delta) <= threshold_m:
            return np.zeros(2)
        if np.linalg.norm(delta) > .012:
            raise TrialStop('Visual placement correction exceeds 12 mm')
        return delta

    def query(model, current, history, previous_ticks):
        fixed, wrist = current
        ticks = geo.ticks(world.joints_now())
        state = encoder_act_state(geo.profile, geo.cal, ticks)
        if model is place:
            state += [ticks[j] - previous_ticks[j] for j in JOINTS]
            images = [fixed, history[0], wrist]
        elif model is grasp:
            images = [fixed, wrist, *history][:args.grasp_views]
        else:
            images = [fixed, wrist]
        with torch.inference_mode():
            arm, logits = model(torch.tensor([state], dtype=torch.float32),
                                torch.from_numpy(np.stack(images)[None]))
        arm = arm[0].numpy()
        logits = logits[0].numpy()
        if not np.isfinite(arm).all() or not np.isfinite(logits).all():
            raise TrialStop('nonfinite ACT prediction')
        intent = int(np.argmax(logits))
        decisions.write(json.dumps(dict(t=world.time*DT, leg=leg_name, phase=phase,
                                       fixed_wrist_pair=renderer.index - 1, ticks=ticks,
                                       state=state, arm=arm.tolist(), logits=logits.tolist(),
                                       intent=intent)) + '\n')
        return arm, intent, ticks

    try:
        physics(goal, .55)
        renderer.pair(world, 'start')
        for source, dest in [('e4', 'f4'), ('f4', 'e4')]:
            leg_name = f'{source}-{dest}'
            align_placement = args.camera_align_all if dest == 'f4' else args.camera_align_return_placement
            leg = dict(leg=leg_name, start=world.measure())
            report['legs'].append(leg)
            try:
                phase = 'approach'
                target = geo.command(approach_poses[source])
                approach_point = point(target) + [0, 0, args.approach_z_offset_mm / 1000]
                if args.camera_align_all or (source == 'f4' and args.camera_return):
                    phase = 'return_localization' if source == 'f4' else 'initial_localization'
                    estimate = observe_knight(source, f'{source}-localization')
                    estimated_xy = np.asarray(estimate['xy_m'])
                    target_xy = estimated_xy + reference_offset
                    if source == 'f4' or np.linalg.norm(target_xy - approach_point[:2]) > .00025:
                        approach_point[:2] = target_xy
                    approach_point[2] = point(initial)[2] + args.approach_z_offset_mm / 1000
                    leg['localization'] = estimate | {'pickup_tip_target_m': approach_point.tolist()}
                    phase = 'approach'
                elif source == 'f4':
                    approach_point += np.asarray(args.return_pickup_offset_mm) / 1000
                pickup_attitude = None
                if args.demo_pickup_alignment:
                    demo = demos[dest]
                    pickup_attitude = (sum(demo[1:4]), demo[4])
                    leg['demo_pickup'] = dict(tip_target_m=approach_point.tolist(),
                                              pitch_rad=pickup_attitude[0], wrist_roll_rad=pickup_attitude[1])
                above = list(plan_points(target, approach_point + [0, 0, .012], phase,
                                         attitude=pickup_attitude))[-1]
                move_joints(above)
                apply_plan(approach_point, attitude=pickup_attitude)
                physics(goal, .2)
                phase = 'pickup_close'
                previous_wrist = None
                previous_jaw = None
                blocked_repeats = 0
                jaw_cal = geo.cal['gripper']
                for i in range(36):
                    current = renderer.pair(world, f'{leg_name}-close')
                    arm, intent, ticks = query(grasp, current,
                                               [previous_wrist if previous_wrist is not None else current[1],
                                                current[1]], None)
                    if intent == 2:
                        if i == 0:
                            raise TrialStop('ACT predicted hold on the first pickup observation')
                        if ticks['gripper'] == previous_jaw:
                            break
                    elif intent not in (1, 3):
                        raise TrialStop(f'unexpected pickup intent {intent}')
                    target_ticks = geo.ticks(goal)
                    if args.confirm_loaded_close:
                        blocked = (ticks['gripper'] == previous_jaw
                                   and ticks['gripper'] - target_ticks['gripper'] >= 4)
                        blocked_repeats = blocked_repeats + 1 if blocked else 0
                        if blocked_repeats == 2:
                            decisions.write(json.dumps(dict(t=world.time*DT, leg=leg_name, phase=phase,
                                                           event='confirmed_encoder_stall', ticks=ticks)) + '\n')
                            break
                    increment = .5 if intent == 3 else .25
                    target_ticks['gripper'] -= max(1, round(increment * (
                        jaw_cal['range_max'] - jaw_cal['range_min']) / 100))
                    if target_ticks['gripper'] <= jaw_cal['range_min']:
                        raise TrialStop('ACT did not confirm a loaded close before jaw travel limit')
                    goal[5] = geo.command(target_ticks)[5]
                    previous_wrist, previous_jaw = current[1], ticks['gripper']
                    physics(goal, .3)
                else:
                    raise TrialStop('ACT did not confirm a loaded close in 36 decisions')

                phase = 'pickup_lift'
                lift_deg = arm_from_model(geo.profile, arm)['shoulder_lift']
                measured_deg = arm_from_model(geo.profile, world.joints_now()[:5])['shoulder_lift']
                up_ticks = min(16, round((measured_deg - lift_deg) * 4095 / 360))
                if up_ticks < 1:
                    raise TrialStop('ACT hold supplied no upward shoulder tick')
                ticks['shoulder_lift'] -= up_ticks
                target = geo.command(ticks)
                target[5] = goal[5]
                if pickup_attitude is None:
                    move_joints(target)
                else:
                    # Keep the approach attitude through the lift while using
                    # the ACT's shoulder command to set the vertical travel.
                    start_tip = point(world.joints_now())
                    raised_tip = start_tip.copy()
                    raised_tip[2] = point(target)[2]
                    if raised_tip[2] <= start_tip[2]:
                        raise TrialStop('ACT pickup command supplied no vertical lift')
                    apply_plan(raised_tip, attitude=pickup_attitude)
                leg['after_pickup_lift'] = world.measure()
                renderer.pair(world, f'{leg_name}-lift')

                phase = 'carry_raise'
                start = point(world.joints_now())
                above = start + [0, 0, .003]
                apply_plan(above)
                phase = 'carry_translate'
                delta = location(dest) - location(source)
                if source == 'f4' and args.camera_return:
                    delta[:2] = location(dest)[:2] - estimated_xy
                apply_plan(above + delta)
                lower = start + delta
                hover = above + delta
                held_z = .0042
                if dest in demos:
                    phase = 'placement_handoff'
                    demo = demos[dest]
                    lower[2] = demo_heights[dest]
                    hover[2] = max(hover[2], lower[2] + .003)
                    held_z += hover[2] - (above + delta)[2]
                    attitude = (sum(demo[1:4]), demo[4])
                    apply_plan(hover, attitude=attitude)
                    leg['demo_handoff'] = dict(reference_ticks=geo.ticks(demo), tip_z_m=lower[2],
                                               pitch_rad=attitude[0], wrist_roll_rad=attitude[1])
                if align_placement:
                    phase = 'placement_alignment'
                    estimate = observe_knight(dest, f'{dest}-held-alignment', held_z_m=held_z)
                    correction = visually_center_placement(dest, estimate, .0005)
                    leg['placement_alignment'] = estimate | {'correction_mm': (correction * 1000).tolist()}
                    if correction.any():
                        hover[:2] += correction
                        lower[:2] += correction
                        apply_plan(hover)
                phase = 'carry_lower'
                apply_plan(lower)
                leg['after_carry'] = world.measure()
                if dest in demos:
                    leg['demo_handoff']['measured_ticks'] = geo.ticks(world.joints_now())

                phase = 'placement'
                placement_actor = place if dest == 'f4' else return_place
                previous = renderer.pair(world, f'{leg_name}-placement-prior')
                previous_ticks = geo.ticks(world.joints_now())
                handoff_ticks = previous_ticks['shoulder_lift']
                leg['placement_upward_corrections'] = []
                open_ticks = initial_e4['gripper']
                for i in range(24):
                    physics(goal, .1)
                    current = renderer.pair(world, f'{leg_name}-place')
                    arm, intent, ticks = query(placement_actor, current, [previous[1]], previous_ticks)
                    previous, previous_ticks = current, ticks.copy()
                    if intent == 0:
                        if align_placement:
                            phase = 'release_alignment'
                            estimate = observe_knight(dest, f'{dest}-pre-open-alignment', held_z_m=.0017)
                            correction = visually_center_placement(dest, estimate, .0025)
                            leg['release_alignment'] = estimate | {'correction_mm': (correction * 1000).tolist()}
                            if correction.any():
                                before = point(world.joints_now())
                                hover = before + [0, 0, .003]
                                shift = np.r_[correction, 0.]
                                apply_plan(hover)
                                apply_plan(hover + shift)
                                apply_plan(before + shift)
                                ticks = geo.ticks(world.joints_now())
                            phase = 'placement'
                        ticks['gripper'] = open_ticks
                        physics(geo.command(ticks), .8)
                        break
                    if intent != 2:
                        raise TrialStop(f'unexpected placement intent {intent}')
                    requested = geo.ticks(np.r_[arm, goal[5]])
                    axes = ('shoulder_lift', 'wrist_flex') if placement_actor is place else ('shoulder_lift',)
                    joint = max(axes, key=lambda j: abs(requested[j] - ticks[j]))
                    step = int(np.clip(requested[joint] - ticks[joint], -6, 6))
                    if joint == 'shoulder_lift':
                        step = placement_shoulder_step(step, ticks[joint], handoff_ticks)
                        if step < 0:
                            leg['placement_upward_corrections'].append(dict(
                                time_s=world.time * DT, from_ticks=ticks[joint],
                                target_ticks=ticks[joint] + step))
                    ticks[joint] += step
                    target = geo.command(ticks)
                    target[5] = goal[5]
                    physics(target, .1)
                else:
                    raise TrialStop('ACT timed out before open intent')

                phase = 'settling'
                physics(goal, .8)
                renderer.pair(world, f'{leg_name}-settled')
                final = world.measure()
                error = np.linalg.norm(np.subtract(final['xyz'][:2], location(dest)[:2]))
                leg['destination_error_mm'] = 1000 * error
                if (error < .005 and final['tilt_deg'] < 14 and final['board_contacts']
                        and max(final['jaw_force_n']) < .01 and final['linear_speed_m_s'] < .002):
                    leg['outcome'] = 'upright_settled'
                else:
                    leg.update(outcome='failed', failure_phase='settling',
                               reason='destination outcome criteria failed')
            except TrialStop as exc:
                leg.update(outcome='failed', failure_phase=phase, reason=str(exc))
                renderer.pair(world, f'{leg_name}-failure')
                break
            finally:
                leg['final'] = world.measure()
            phase = 'retreat'
            apply_plan(point(world.joints_now()) + [0, 0, .012])
    finally:
        if len(report['legs']) < 2:
            report['legs'].append(dict(leg='f4-e4', outcome='unattempted', reason='outbound control stopped before completing placement'))
        trace.close()
        decisions.close()
        renderer.close()
        pb.disconnect(world.client)
        (out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
        if renderer.index:
            videos(out)
        print([(leg['leg'], leg.get('outcome'), leg.get('reason')) for leg in report['legs']], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('references', 'transfer'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--render', action='store_true', help='render both views of each baseline replay')
    parser.add_argument('--seed', type=int, default=31)
    parser.add_argument('--grip-force', type=float, default=.05)
    parser.add_argument('--mass-g', type=float, default=3.)
    parser.add_argument('--base-height-offset-mm', type=float, default=0.,
                        help='simulated arm mounting height adjustment for a matched clearance trial')
    parser.add_argument('--collision-assets', type=Path, help='directory from manipulation.blender_collision')
    parser.add_argument('--collision-parts', nargs='+', choices=('board', 'piece', 'jaws'),
                        default=('board', 'piece', 'jaws'), help='geometry to replace for a controlled ablation')
    parser.add_argument('--approach-z-offset-mm', type=float, default=0.,
                        help='shift both pickup handoff targets in board Z')
    parser.add_argument('--camera-return', action='store_true',
                        help='fit the settled knight from the calibrated Blender silhouettes')
    parser.add_argument('--camera-align-all', action='store_true',
                        help='also align the initial pickup and f4 placement from both cameras')
    parser.add_argument('--camera-align-return-placement', action='store_true',
                        help='also align the final e4 placement from both cameras')
    parser.add_argument('--camera-pickup-offset-mm', type=float, nargs=2, default=(0., 0.),
                        help='add board-frame XY to the visually estimated pickup waypoint')
    parser.add_argument('--demo-placement-handoff', action='store_true',
                        help='match the real placement reference tip height and jaw attitude')
    parser.add_argument('--demo-pickup-alignment', action='store_true',
                        help='match the destination demo jaw attitude before closing and lifting')
    parser.add_argument('--return-pickup-offset-mm', type=float, nargs=3, default=(0., 0., 0.),
                        help='fixed board-frame XYZ adjustment for the f4 return pickup waypoint')
    parser.add_argument('--variant', help='JSON parameter overrides for one reference run per recording')
    parser.add_argument('--place', type=Path, default=PLACE)
    parser.add_argument('--return-place', type=Path, help='two-view e4 recovery checkpoint for return placement')
    parser.add_argument('--grasp', type=Path, default=GRASP)
    parser.add_argument('--grasp-views', type=int, choices=(2, 4), default=4)
    parser.add_argument('--confirm-loaded-close', action='store_true')
    parser.add_argument('--source-offset-mm', type=float, nargs=2, default=[0., 0.])
    parser.add_argument('--board-mu', type=float, default=.6)
    parser.add_argument('--tape-stiffness', type=float,
                        help='enable legacy jaws with separate compliant tape contact in N/m')
    parser.add_argument('--tape-damping', type=float, default=1., help='tape contact damping in N s/m')
    parser.add_argument('--deform-tape', action='store_true',
                        help='use compliant tape for knight contact and deform its visible surface')
    parser.add_argument('--jaw-mu', type=float, default=.6)
    parser.add_argument('--yaw-deg', type=float, default=0.)
    args = parser.parse_args()
    if args.demo_pickup_alignment and not args.demo_placement_handoff:
        parser.error('Demo pickup alignment requires a demo placement handoff')
    if args.deform_tape and (args.tape_stiffness is None or 'piece' not in args.collision_parts):
        parser.error('Tape deformation requires compliant tape and Blender knight collision')
    if args.tape_stiffness is not None and (
        args.collision_assets is None or 'jaws' in args.collision_parts
        or not np.isfinite([args.tape_stiffness, args.tape_damping]).all()
        or args.tape_stiffness <= 0 or args.tape_damping < 0
    ):
        parser.error('Compliant tape needs collision assets, legacy jaws, positive stiffness and nonnegative damping')
    args.camera_return |= args.camera_align_all or args.camera_align_return_placement
    if any(args.camera_pickup_offset_mm) and not args.camera_return:
        parser.error('A camera pickup offset requires camera-guided pickup')
    if args.camera_return and (args.mode != 'transfer' or not args.collision_assets
                               or any(args.return_pickup_offset_mm)):
        parser.error('Camera return requires transfer and collision assets, with no fixed return offset')
    args.output.mkdir(parents=True, exist_ok=False)
    args.tape_urdf = None
    args.contact_knight_urdf = None
    if args.tape_stiffness is not None:
        from manipulation.blender_collision import legacy_robot_with_tape
        args.tape_urdf = legacy_robot_with_tape(args.collision_assets, args.output / 'legacy-taped.urdf',
                                               inset=CONTACT_INSET_M if args.deform_tape else 0.)
    if args.deform_tape:
        from manipulation.blender_collision import knight_with_contact_hulls
        args.contact_knight_urdf = knight_with_contact_hulls(
            args.collision_assets, args.output / 'knight-contact.urdf', CONTACT_INSET_M)
    (args.output / 'args.json').write_text(json.dumps(vars(args), default=str, indent=2) + '\n')
    if args.mode == 'references':
        references(args)
    else:
        transfer(args)


if __name__ == '__main__':
    main()
