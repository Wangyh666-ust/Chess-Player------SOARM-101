"""Estimate a held piece's base from calibrated rim views and align it in simulation."""
import argparse
from functools import lru_cache
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from manipulation.alignment_sim import Scene, bounded, mesh_vertices, save
from manipulation.rank4_transfer import PILOT, Renderer, location

TOL_MM = 5.
KINDS = ('pawn','knight','rook','bishop','queen','king')
PAIRS = ('d4-g3','c4-f3')
ACT = Path('runs/remote/chess-alignment-residual-53-20261126-r1/output/inference-300.pt')


def propose(estimates, center, uncertainty_mm=.75):
    """Return a bounded step that improves every supplied position hypothesis."""
    if not len(estimates):
        return np.zeros(2), 'pose_unresolved'
    offsets = center - np.asarray(estimates)
    if not np.isfinite(offsets).all():
        return np.zeros(2), 'pose_unresolved'
    error = np.linalg.norm(offsets,axis=1)
    if error.max() <= TOL_MM:
        return np.zeros(2), 'within_tolerance'
    choice = np.median(offsets,axis=0)
    length = np.linalg.norm(choice)
    if length <= 1e-6:
        return np.zeros(2), 'direction_unresolved'
    direction = choice / length
    # Leave 0.75 mm to cover residual projection and rim-band uncertainty.
    safe = (offsets @ direction).min() - uncertainty_mm
    if safe < .35:
        return np.zeros(2), 'direction_unresolved'
    return direction * min(2.,safe), 'correct'


@lru_cache
def rim(piece):
    xyz = mesh_vertices(piece)
    z = .0035
    width = np.linalg.norm(xyz[abs(xyz[:,2]-z)<.00036,:2],axis=1).max()
    a = np.linspace(0,2*np.pi,180,endpoint=False)
    return np.c_[np.cos(a)*width,np.sin(a)*width,np.full_like(a,z)]*1000


def fit_rim(piece, center, heights, observations):
    """Profile over unknown base height using image residuals in each usable view."""
    if not observations:
        return np.empty((0,2)), []
    circle = rim(piece)
    models = []
    for z in heights:
        def residual(xy):
            points = (circle + np.r_[xy,z])/1000
            return np.concatenate([cKDTree(project(points)).query(pixels)[0] / tolerance
                                   for project,pixels,tolerance in observations])

        # Closest-sample distance is smooth only between adjacent points.
        fit = least_squares(residual,center,diff_step=1e-4,
                            bounds=(center-22,center+22),max_nfev=42,loss='soft_l1')
        rms = float(np.sqrt(np.mean(fit.fun**2)))
        if rms<=1.8 and np.max(np.abs(fit.x-center))<21.9:
            models.append(dict(xy_mm=fit.x.tolist(),z_mm=float(z),normalized_rms=rms))
    if not models:
        return np.empty((0,2)), []
    best = min(m['normalized_rms'] for m in models)
    hypotheses = [m for m in models if m['normalized_rms']<=best+.45]
    return np.array([m['xy_mm'] for m in hypotheses]),hypotheses


def camera_projection(board_from_cam, shape, fov):
    camera = np.linalg.inv(board_from_cam)
    h,w = shape
    focal = h/(2*np.tan(np.deg2rad(fov)/2))

    def project(points):
        relative = points @ camera[:3,:3].T+camera[:3,3]
        return focal*relative[:,:2]/relative[:,2,None]+[(w-1)/2,(h-1)/2]
    return project


@lru_cache
def fov(view):
    with np.load(PILOT/f'{view}-lens.npz') as lens:
        return float(lens['fov'])


def estimated_action(scene, renderer, label):
    scene.measure_rim = True
    try:
        masks, cameras = renderer.pair(scene,label,piece_mask=True)
    finally:
        scene.measure_rim = False
    observations, counts = [], {}
    for view,mask in masks.items():
        y,x = np.nonzero(mask)
        counts[view] = len(x)
        if len(x) < 8 or np.max(np.ptp(np.c_[x,y],axis=0)) < 5:
            continue
        project = camera_projection(cameras[view],mask.shape,fov(view))
        pixels = np.c_[x,y]
        pixels = pixels[::max(1,len(pixels)//100)]
        observations.append((project,pixels,1.2 if view=='fixed' else 2.2))
    center = scene.center*1000
    centers, fits = fit_rim(scene.kind,center,np.arange(1.,15.1,1.),observations)
    action, why = propose(centers,center)
    return action, dict(reason=why,pixels=counts,usable_views=len(observations),fits=fits)


class HeldScene(Scene):
    measure_rim = False

    def snapshot(self):
        snapshot = super().snapshot()
        if self.measure_rim:
            snapshot.update(rim_mask=True,resolution_percentage=100)
        return snapshot


def make_cases(seed, pairs):
    rng = np.random.default_rng(seed)
    for pair in pairs:
        for i,piece in enumerate(KINDS):
            for direction in range(2):
                swap = '-'.join(pair.split('-')[::-1]) if direction else pair
                yaw = float(rng.uniform(-math.pi,math.pi))
                magnitude = rng.uniform(2,4.7) if (i+direction)%2 else rng.uniform(5.5,10.5)
                held_xy = magnitude*np.array([np.cos(yaw),np.sin(yaw)])
                # Observed real fingertip is predominantly toward -X of the base.
                offset = np.array([rng.uniform(2,7),rng.uniform(-2,2)])
                fingertip = held_xy-offset
                yield dict(id=f'{swap}-{piece}',pair=swap,piece=piece,yaw_deg=(i%2)*90,
                           variants=[[[0,0],[0,0]],[fingertip.tolist(),offset.tolist()]],
                           tool_height_mm=float(rng.uniform(9,22)),held_base_mm=float(rng.uniform(2.4,9)),
                           crop_z_m=(38- (23. if piece=='pawn' else 27.4954))/1000)


def roll(case, mode, renderer, net=None, steps=4, collection=None):
    scene = None
    result = dict(case=case['id'],piece=case['piece'],pair=case['pair'],mode=mode,trace=[])
    observations = []
    images = []
    try:
        scene = HeldScene(case,1)
        result['initial_mm'] = float(np.linalg.norm(scene.error()))
        for i in range(steps):
            label = f'{case["id"]}-{mode}-{i}'
            estimate = {}
            rgb = state = None
            if mode=='geometric':
                action,estimate = estimated_action(scene,renderer,label)
            elif mode=='act':
                import torch
                rgb,state = scene.observe(renderer.pair,label)
                with torch.inference_mode():
                    action = net(torch.from_numpy(rgb)[None],torch.from_numpy(state)[None])[0].numpy()
            elif mode=='center':
                action = -10*scene.state()[6:8]
            else:
                action = np.zeros(2)
            action = bounded(action)
            if collection is not None:
                rgb,state = scene.observe(renderer.pair,label+'-rgb')
                observations.append(dict(frame=label+'-rgb',state=state.tolist(),
                                         action_mm=action.tolist(),board_from_piece=scene.piece_at(scene.q).tolist()))
                images.append(rgb)
            result['trace'].append(dict(action_mm=action.tolist(),error_mm=scene.error().tolist(),**estimate))
            if np.linalg.norm(action)<.001:
                break
            try:
                scene.move(action)
            except ValueError as error:
                scene.check(scene.q)
                result['veto'] = str(error)
                break
            scene.world.time += 1
        result['final_mm'] = float(np.linalg.norm(scene.error()))
        result['success'] = result['final_mm']<=TOL_MM
        result['worsened_good'] = result['initial_mm']<=TOL_MM and result['final_mm']>result['initial_mm']+.5
        result['lost_good'] = result['initial_mm']<=TOL_MM and result['final_mm']>TOL_MM
        result['min_clearance_mm'] = min(scene.clearances)
    except ValueError as error:
        result.update(error=str(error),success=False,worsened_good=False,lost_good=False)
    finally:
        if scene is not None:
            scene.close()
    if observations:
        result['demonstration'] = observations
        # Keep the raw benchmark, but admit only pairs in which the
        # controller could see the rim and preserved or reached tolerance.
        if (result['success'] and not result['worsened_good'] and not result.get('veto')
                and all(t['reason'] in ('correct','within_tolerance') for t in result['trace'])):
            collection.append((case,observations,images))
    return result


def benchmark(output, seed, steps, collect=False, limit=None):
    import torch
    torch.set_num_threads(2)
    output.mkdir(parents=True,exist_ok=False)
    renderer = Renderer(output)
    net = None if collect else torch.jit.load(str(ACT),map_location='cpu').eval()
    cases = list(make_cases(seed,('e4-f4','e3-f5') if collect else PAIRS))[:limit]
    modes = ('geometric',) if collect else ('hold','center','geometric','act')
    rows = []
    collection = [] if collect else None
    try:
        for case in cases:
            for mode in modes:
                r = roll(case,mode,renderer,net,steps,collection)
                rows.append(r)
                print(case['id'],mode,r.get('final_mm'),r.get('veto',r.get('error','')),flush=True)
    finally:
        renderer.close()
    summary = {}
    for mode in modes:
        group = [r for r in rows if r['mode']==mode]
        scored = [r for r in group if 'final_mm' in r]
        summary[mode] = dict(cases=len(group),scored=len(scored),within_5mm=sum(r['success'] for r in group),
                mean_final_mm=float(np.mean([r['final_mm'] for r in scored])) if scored else None,
                initially_good=sum(r['initial_mm']<=TOL_MM for r in scored),
                worsened_good=sum(r['worsened_good'] for r in group),lost_good=sum(r['lost_good'] for r in group),
                corrected_bad=sum(r['initial_mm']>TOL_MM and r['success'] for r in scored))
    save(output/'result.json',dict(seed=seed,steps=steps,cases=cases,summary=summary,rows=rows))
    if collection:
        stages = np.cumsum([len(obs) for _,obs,_ in collection])
        np.savez_compressed(output/'alignment.npz',
            images=np.concatenate([rgb for _,_,rgb in collection]),
            state=np.asarray([r['state'] for _,obs,_ in collection for r in obs],dtype=np.float32),
            action=np.asarray([r['action_mm'] for _,obs,_ in collection for r in obs],dtype=np.float32),
            episode_ends=stages,case_ids=[case['id'] for case,_,_ in collection])
        save(output/'dataset.json',dict(episodes=len(collection),observations=int(stages[-1]),
                    action_units='bounded board-frame XY millimetres',stage='held placement alignment',
                    teacher='calibrated geometry with rendered rim masks',simulated_attachment=True))
    print(summary,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--seed',type=int,default=71)
    parser.add_argument('--steps',type=int,default=4)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--collect',action='store_true')
    args=parser.parse_args()
    benchmark(args.output,args.seed,args.steps,args.collect,args.limit)
