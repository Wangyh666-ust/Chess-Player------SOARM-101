"""Generate and score contact-free, board-frame chess alignment trajectories."""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from tempfile import mkdtemp

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from manipulation.rank4_transfer import Geometry, Renderer, World, events, feedback_trace, first, location, pb

SETUP = 'act-e4-f4-e4-1795529927973052817'
ASSETS = Path('runs/manipulation/blender-collision-thin-wrap')
TAPE = Path('runs/manipulation/rank4-teacher-contact-nominal-shim/legacy-taped.urdf')
LENS = Path('runs/remote/f4-sim-blender-descent-r1/fixed-lens.npz')
SPLITS = {
    'train': ('e4-f4', 'f4-e3', 'e3-f5', 'f5-e4'),
    'validation': ('d3-g4',),
    'test': ('d4-g3',),
}
STEPS = 5
STEP_MM = 2.
TOLERANCE_MM = 1.5
SIZE = 96


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')


def bounded(delta):
    return np.asarray(delta) * min(1., STEP_MM / max(np.linalg.norm(delta), 1e-6))


def cases(per_pair, seed):
    if per_pair < 2 or per_pair % 2:
        raise ValueError('Use an even number of episodes per pair for piece balance')
    groups = [set('-'.join(pairs).split('-')) for pairs in SPLITS.values()]
    assert not any(a & b for i, a in enumerate(groups) for b in groups[i+1:])
    rng = np.random.default_rng(seed)
    for split, pairs in SPLITS.items():
        for pair in pairs:
            for trial in range(per_pair):
                piece = ('knight', 'pawn')[trial % 2]
                yaw = int(rng.choice((0, 90, 180, 270)))
                variants = rng.uniform(-4., 4., size=(2, 2, 2))
                yield dict(id=f'{pair}-{trial:02d}', split=split, pair=pair, piece=piece,
                           yaw_deg=yaw, variants=variants.tolist())


class Scene:
    def __init__(self, case, phase):
        self.case, self.phase = case, phase
        self.kind = case['piece']
        self.square = case['pair'].split('-')[phase]
        self.center = location(self.square)[:2]
        self.geo, self.seed = calibration()
        self.seed = self.seed.copy()
        self.seed[5] = case.get('jaw_rad', .42 if phase == 0 else -.025)
        self.pitch = self.seed[1:4].sum()
        self.height = case.get('tool_height_mm',36.) / 1000
        tool_offset, piece_offset = np.asarray(case['variants'][phase]) / 1000
        self.q = self.ik(self.seed, np.r_[self.center + tool_offset, self.height])
        rotation = Rotation.from_euler('z', case['yaw_deg'], degrees=True)
        xyz = np.r_[self.center + piece_offset, .0011]
        if phase:
            vertices = mesh_vertices(self.kind)
            base_z = self.height + .002 - vertices[:, 2].max()
            xyz = np.r_[self.point(self.q)[:2] + piece_offset, case.get('held_base_mm',1000*base_z)/1000]
        self.piece = np.eye(4)
        self.piece[:3, :3] = rotation.as_matrix()
        self.piece[:3, 3] = xyz
        # ponytail: the local placement stage assumes the planner delivered a held piece.
        # A rigid transform supplies geometry for alignment only.
        self.attachment = np.linalg.solve(self.geo.fk(self.q), self.piece) if phase else None
        self.world = World(self.geo, self.q, xyz, rotation.as_euler('xyz')[2],
                           .6, .6, .05, asset_dir=ASSETS, collision_parts=('board', 'piece'),
                           tape_urdf=TAPE, piece_kind=self.kind)
        self.clearances = []
        # The held-object collider uses the original Blender export. Its built-in
        # mesh margin is accounted for in the geometric clearance envelope.
        plane_z = case.get('crop_z_m',xyz[2] if phase else .004)
        try:
            self.patch = fixed_patch(self.geo, self.square, plane_z)
            self.check(self.q)
        except ValueError:
            self.close()
            raise

    def close(self):
        pb.disconnect(self.world.client)

    def point(self, q):
        return (self.geo.fk(q) @ self.geo.tip)[:3]

    def ik(self, current, xyz, *, fixed_elbow=False, fixed_pan=False):
        axes = [0, 1, 3] if fixed_elbow else [0, 1, 2, 3]
        if fixed_pan:
            axes.remove(0)
        current = np.asarray(current, dtype=float)

        def joints(values):
            q = current.copy()
            q[axes] = values
            return q

        def residual(values):
            q = joints(values)
            position_error = 1000 * (self.point(q) - xyz)
            if fixed_elbow:
                return position_error
            return np.r_[position_error, 25 * (q[1:4].sum() - self.pitch)]
        margin = np.deg2rad(5)
        lo = self.geo.robot.lo[axes] + margin
        hi = self.geo.robot.hi[axes] - margin
        # The measured motor pose can overshoot the planner's inward margin.
        fit = least_squares(residual, np.clip(current[axes], lo, hi), bounds=(lo, hi))
        if not fit.success or np.linalg.norm(fit.fun[:3]) > .3:
            raise ValueError('IK target outside the calibrated approach envelope')
        return joints(fit.x)

    def piece_at(self, q):
        return self.geo.fk(q) @ self.attachment if self.phase else self.piece

    def check(self, q):
        w = self.world
        client = {'physicsClientId': w.client}
        for index, value in zip(w.joints, q, strict=True):
            pb.resetJointState(w.robot, index, value, **client)
        pose = self.piece_at(q)
        pb.resetBasePositionAndOrientation(w.piece, pose[:3, 3]+pose[:3, :3] @ w.com,
                                          Rotation.from_matrix(pose[:3, :3]).as_quat(), **client)
        pairs = [(w.robot, w.board)]
        pairs.append((w.piece, w.board) if self.phase else (w.robot, w.piece))
        clearance = .012
        for a, b in pairs:
            for c in pb.getClosestPoints(a, b, .012, **client):
                # Baseline shoulder overlap is on the board surround behind
                # rank 1. Reject deeper overlap and any overlap on the grid.
                surround = (a == w.robot and b == w.board and c[3] == w.links['shoulder_link']
                            and c[6][1] < -.014 and c[8] >= -.0012)
                if not surround:
                    clearance = min(clearance, c[8])
        if clearance < .001:
            raise ValueError(f'Clearance {1000*clearance:.2f} mm at {self.square}')
        self.clearances.append(1000 * clearance)

    def error(self):
        piece = self.piece_at(self.q)[:2, 3]
        if self.phase:
            return (self.center - piece) * 1000
        return (piece - self.point(self.q)[:2]) * 1000

    def move(self, action):
        action = bounded(action)
        old = self.q.copy()
        xyz = self.point(old) + np.r_[action / 1000, 0.]
        target = self.ik(old, xyz)
        for next_q in np.linspace(old, target, 5)[1:]:
            self.check(next_q)
        self.q = target

    def snapshot(self):
        result = self.world.snapshot() | dict(piece_kind=self.kind, resolution_percentage=50)
        if 'piece_color' in self.case:
            result['piece_color'] = self.case['piece_color']
        return result

    @property
    def time(self):
        return self.world.time

    def state(self):
        # Task state is available to the planner and contains no true piece XY.
        return np.r_[self.q, (self.point(self.q)[:2]-self.center)*100,
                     self.phase, self.kind=='pawn'].astype(np.float32)

    def observe(self, render_pair, label):
        fixed, wrist = render_pair(self, label)
        return paired_rgb(fixed, wrist, self.patch), self.state()


@lru_cache
def calibration():
    rows = events(SETUP)
    geo = Geometry(SETUP, rows)
    when = first(rows, 'operator_confirmed_start_ticks')['time_monotonic']
    ticks = min(feedback_trace(rows), key=lambda item: abs(item[0]-when))[1]
    return geo, geo.command(ticks)


@lru_cache
def mesh_vertices(piece):
    with np.load(ASSETS/f'{piece}.npz') as mesh:
        return mesh['v']


@lru_cache
def fixed_lens():
    from scipy.spatial import cKDTree
    with np.load(LENS) as lens:
        return float(lens['fov']), cKDTree(lens['xy'].reshape(-1,2))


def fixed_patch(geo, square, plane_z):
    """Return calibrated sampling indices for the square-centred RGB crop."""
    center = location(square)[:2]
    camera = np.linalg.inv(geo.fixed)
    fov, pixels = fixed_lens()
    focal = 360 / (2*np.tan(np.deg2rad(fov)/2))
    extent = np.linspace(-.027, .027, SIZE)
    x, y = np.meshgrid(extent, -extent)
    board = np.stack((center[0] + x, center[1] + y, np.full_like(x, plane_z)), axis=-1)
    rays = board @ camera[:3, :3].T + camera[:3, 3]
    uv = rays[..., :2] / rays[..., 2, None] * focal + [319.5, 179.5]
    distance, indices = pixels.query(uv.reshape(-1, 2))
    if rays[..., 2].min() <= 0 or distance.max() > 5:
        raise ValueError(f'Fixed camera patch outside calibration on {square}')
    return indices.reshape(SIZE, SIZE)


def paired_rgb(fixed, wrist, patch):
    cropped = fixed.reshape(3, -1)[:, patch]
    reduced = cv2.resize(wrist.transpose(1,2,0), (SIZE,SIZE),
                         interpolation=cv2.INTER_AREA).transpose(2,0,1)
    return np.stack([cropped, reduced])


def trajectory(case, phase, render_pair, policy=None):
    images, states, actions = [], [], []
    record = dict(case_id=case['id'], piece=case['piece'], phase=('pickup','placement')[phase],
                  square=case['pair'].split('-')[phase], trace=[])
    scene = None
    try:
        scene = Scene(case, phase)
        record['initial_mm'] = float(np.linalg.norm(scene.error()))
        for step in range(STEPS):
            teacher = bounded(scene.error())
            image, state = None, scene.state()
            if render_pair is not None:
                image, state = scene.observe(render_pair, f'{case["id"]}-{phase}-{step}')
                images.append(image)
                states.append(state)
            action = teacher if policy is None else bounded(policy(image, state))
            if not np.isfinite(action).all():
                raise ValueError('Nonfinite policy request')
            record['trace'].append(dict(error_mm=scene.error().tolist(), action_mm=action.tolist()))
            actions.append(teacher)
            scene.move(action)
            scene.world.time += 1
        record['final_mm'] = float(np.linalg.norm(scene.error()))
        record['clearance_mm'] = min(scene.clearances)
        record['pass'] = record['final_mm'] <= TOLERANCE_MM
    except ValueError as error:
        record.update({'pass': False, 'failure': str(error)})
    finally:
        if scene is not None:
            scene.close()
    return record, dict(images=images, state=states, action=actions)


def generate(output, per_pair, seed, resume=False):
    if (output/'manifest.json').exists():
        raise FileExistsError('Dataset already has a final manifest')
    output.mkdir(parents=True, exist_ok=resume)
    cache = {}
    if resume:
        for log in [output/'render-states.jsonl',*output.glob('resume-*/render-states.jsonl')]:
            if not log.exists():
                continue
            with log.open() as stream:
                for line in stream:
                    if line.endswith('\n'):
                        s = json.loads(line)
                        cache[s['label']] = s
    renderer = Renderer(Path(mkdtemp(prefix='resume-',dir=output)) if resume else output)

    def render_pair(scene, label):
        existing = cache.get(label)
        if existing:
            files = [Path(f'{existing["prefix"]}-{view}-policy.png') for view in ('fixed','wrist')]
            if all(f.exists() for f in files):
                for key, value in scene.snapshot().items():
                    if key in ('piece_kind','piece_color','resolution_percentage'):
                        assert existing[key]==value
                    else:
                        np.testing.assert_allclose(existing[key],value,atol=1e-9,rtol=0)
                pair = []
                for f in files:
                    with Image.open(f) as image:
                        pair.append(np.asarray(image.convert('RGB')).transpose(2,0,1))
                return pair
        return renderer.pair(scene,label)

    manifest = dict(seed=seed, per_pair=per_pair, pairs=SPLITS, steps=STEPS,
                    tolerance_mm=TOLERANCE_MM, max_step_mm=STEP_MM, registration=SETUP,
                    action='board XY in mm', cases=list(cases(per_pair, seed)), results=[], arrays={})
    buffers = {split:{key:[] for key in ('images','state','action')} for split in SPLITS}
    try:
        for case in manifest['cases']:
            for phase in range(2):
                record, data = trajectory(case, phase, render_pair)
                record['split'] = case['split']
                manifest['results'].append(record)
                print(case['id'], phase, record.get('final_mm', record.get('failure')), flush=True)
                if record['pass']:
                    for key, values in data.items():
                        buffers[case['split']][key].append(values)
    finally:
        renderer.close()
    for split, columns in buffers.items():
        path = output/f'{split}.npz'
        np.savez_compressed(path, images=np.array(columns['images'], dtype=np.uint8),
                            state=np.array(columns['state'], dtype=np.float32),
                            action=np.array(columns['action'], dtype=np.float32))
        with path.open('rb') as stream:
            manifest['arrays'][split] = hashlib.file_digest(stream,'sha256').hexdigest()
    save(output/'manifest.json',manifest)
    coverage = {(row['case_id'].rsplit('-',1)[0],row['piece'],row['phase'])
                for row in manifest['results'] if row['pass']}
    if len(coverage) != 4*sum(map(len,SPLITS.values())):
        raise RuntimeError('Missing a piece or phase on one of the square pairs')


def evaluate(dataset, policy_path, output, split='test'):
    import torch

    torch.set_num_threads(2)
    model = torch.jit.load(str(policy_path), map_location='cpu').eval()

    def policy(images, state):
        with torch.inference_mode():
            return model(torch.from_numpy(images)[None],torch.from_numpy(state)[None])[0].numpy()

    manifest = json.loads((dataset/'manifest.json').read_text())
    output.mkdir(parents=True, exist_ok=False)
    renderer = Renderer(output)
    records = []
    board_center = []
    try:
        for case in manifest['cases']:
            if case['split'] != split:
                continue
            for phase in range(2):
                baseline, _ = trajectory(case,phase,None,lambda _, state: -10*state[6:8])
                board_center.append(baseline)
                record, _ = trajectory(case,phase,renderer.pair,policy)
                records.append(record)
                print(record, flush=True)
    finally:
        renderer.close()

    def summarize(rows):
        counts = {}
        for piece in ('knight','pawn'):
            for phase in ('pickup','placement'):
                group = [r for r in rows if r['piece']==piece and r['phase']==phase]
                errors = [r['final_mm'] for r in group if 'final_mm' in r]
                counts[f'{piece}_{phase}'] = dict(passes=sum(r['pass'] for r in group), count=len(group),
                                                 mean_final_mm=float(np.mean(errors)) if errors else None)
        cases = {r['case_id'] for r in rows}
        return dict(stages=counts, both_stages_pass=sum(
            all(r['pass'] for r in rows if r['case_id']==case) for case in cases), cases=len(cases))

    save(output/'result.json',dict(policy=str(policy_path), split=split,pair=manifest['pairs'][split][0],
                                 act=summarize(records), center=summarize(board_center),
                                 results=records, board_center_baseline=board_center))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    gen = sub.add_parser('generate')
    gen.add_argument('output',type=Path)
    gen.add_argument('--per-pair',type=int,default=8)
    gen.add_argument('--seed',type=int,default=53)
    gen.add_argument('--resume',action='store_true')
    ev = sub.add_parser('evaluate')
    ev.add_argument('dataset',type=Path)
    ev.add_argument('policy',type=Path)
    ev.add_argument('output',type=Path)
    ev.add_argument('--split',choices=('validation','test'),default='test')
    args = parser.parse_args()
    if args.mode=='generate':
        generate(args.output,args.per_pair,args.seed,args.resume)
    else:
        evaluate(args.dataset,args.policy,args.output,args.split)
