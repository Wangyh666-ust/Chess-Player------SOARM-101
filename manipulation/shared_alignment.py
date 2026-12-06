"""Build and score a six-piece, two-color XY alignment ACT dataset."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from manipulation.alignment_sim import Renderer, Scene, bounded, mesh_vertices, save
from manipulation.rank4_transfer import read

KINDS = ('pawn','knight','rook','bishop','queen','king')
PAIRS = {'train': ('e3-f5','f3-e5'), 'validation': ('d4-g3',), 'test': ('b4-g4','c3-f6')}
STEPS = 4
TOL_MM = 5.
GRASP_MM = dict(zip(KINDS,(8.,10.,13.3,11.,14.,14.),strict=True))


def state(tip, center, phase, kind):
    piece = np.eye(len(KINDS),dtype=np.float32)[KINDS.index(kind)]
    return np.r_[piece,(tip[:2]-center)*100,phase,tip[2]*100].astype(np.float32)


def cases(seed, pairs_by_split=PAIRS):
    squares = [{x for pair in pairs for x in pair.split('-')} for pairs in pairs_by_split.values()]
    assert all(a.isdisjoint(b) for i,a in enumerate(squares) for b in squares[i+1:])
    rng = np.random.default_rng(seed)
    for split,pairs in pairs_by_split.items():
        for group in pairs:
            for n,kind in enumerate(KINDS):
                for variant in range(2 if split=='train' else 1):
                    direction = (n+variant)%2
                    pair = '-'.join(group.split('-')[::-1]) if direction else group
                    angle = rng.uniform(-np.pi,np.pi,2)
                    mag = [rng.uniform(5.8,9.1) if (n+variant+p)%2 else rng.uniform(1.5,4.4) for p in (0,1)]
                    xy = np.asarray(mag)[:,None] * np.c_[np.cos(angle),np.sin(angle)]
                    pickup = rng.uniform(-2.2,2.2,2)
                    held = rng.uniform(-3.8,3.8,2)
                    height = max(24.,1000*mesh_vertices(kind)[:,2].max()) + rng.uniform(0.,6.)
                    for color in ('white','black'):
                        yield dict(id=f'{group}-{kind}-{variant}-{color}',group=group,pair=pair,split=split,
                                   piece=kind,piece_color=color,yaw_deg=90*((n+variant)%4),
                                   variants=[[ (pickup-xy[0]).tolist(),pickup.tolist()],
                                             [(-xy[1]-held).tolist(),held.tolist()]],
                                   heights_mm=[float(height),GRASP_MM[kind]+6.+2.*variant],
                                   held_base_mm=4., crop_z_m=.004)


def play(case, phase, renderer=None, *, actor=None, center_only=False):
    label = f"{case['id']}-{phase}"
    cfg = case | dict(tool_height_mm=case['heights_mm'][phase],jaw_rad=.19 if phase==0 else .01)
    result = dict(id=case['id'], group=case['group'], pair=case['pair'], piece=case['piece'],
                  color=case['piece_color'], phase=phase, trace=[])
    episode = {k:[] for k in ('images','state','action','error')}
    scene = None
    try:
        scene = Scene(cfg,phase)
        for i in range(STEPS):
            error = scene.error()
            teacher = bounded(error) if np.linalg.norm(error)>TOL_MM else np.zeros(2)
            q = state(scene.point(scene.q),scene.center,phase,scene.kind)
            rgb = None
            if renderer is not None:
                if actor is None and episode['images'] and not np.any(episode['action'][-1]):
                    rgb = episode['images'][-1]
                else:
                    rgb,_ = scene.observe(renderer.pair,f'{label}-{i}')
            action = bounded(actor(rgb,q)) if actor is not None else (bounded(-10*q[6:8]) if center_only else teacher)
            result['trace'].append(dict(error_mm=error.tolist(),action_mm=action.tolist()))
            for key,value in zip(episode,(rgb,q,teacher,error),strict=True):
                episode[key].append(value)
            if np.linalg.norm(action)>1e-6:
                scene.move(action)
        result['initial_mm'] = float(np.linalg.norm(episode['error'][0]))
        result['final_mm'] = float(np.linalg.norm(scene.error()))
        result['min_clearance_mm'] = min(scene.clearances)
    except ValueError as exc:
        result['failure'] = str(exc)
    finally:
        if scene is not None:
            scene.close()
    return result,episode


def generate(output, seed, group, check):
    entries = [c for c in cases(seed) if c['group']==group]
    assert entries
    output.mkdir(parents=True)
    renderer = None if check else Renderer(output)
    records, arrays = [], []
    try:
        for case in entries:
            for phase in (0,1):
                result,data = play(case,phase,renderer)
                records.append(result)
                print(case['id'],phase,result.get('failure',result.get('final_mm')),flush=True)
                if 'failure' not in result and not check:
                    arrays.append(data)
    finally:
        if renderer is not None:
            renderer.close()
    save(output/'records.json',dict(seed=seed,cases=entries,records=records))
    if not check:
        np.savez_compressed(output/'rows.npz',**{key:np.array([a[key] for a in arrays],dtype=np.uint8 if key=='images' else np.float32)
                                               for key in ('images','state','action','error')})


def merge(output, root):
    output.mkdir(parents=True)
    hashes, records = {}, {}
    for split in ('train','validation'):
        groups = [root/g for g in PAIRS[split]]
        details = [read(p/'records.json') for p in groups]
        rows = [r for d in details for r in d['records'] if 'failure' not in r]
        assert {(r['piece'],r['color'],r['phase']) for r in rows}=={(k,c,p) for k in KINDS for c in ('white','black') for p in (0,1)}
        snapshots = [np.load(p/'rows.npz') for p in groups]
        try:
            arrays = {key:np.concatenate([a[key] for a in snapshots]) for key in snapshots[0].files}
        finally:
            for a in snapshots:
                a.close()
        assert len(rows)==len(arrays['state'])
        path = output/f'{split}.npz'
        np.savez_compressed(path,**arrays)
        with path.open('rb') as f:
            hashes[split]=hashlib.file_digest(f,'sha256').hexdigest()
        records[split]=[r for detail in details for r in detail['records']]
    save(output/'manifest.json',dict(pairs=PAIRS,steps=STEPS,state_schema='six_piece_v1',max_step_mm=2.,arrays=hashes))
    save(output/'records.json',records)


def evaluate(output, seed, group, checkpoint, color=None, actor=None):
    if actor is None:
        import torch

        torch.set_num_threads(2)
        policy = torch.jit.load(str(checkpoint),map_location='cpu').eval()

        @torch.inference_mode()
        def actor(rgb,q):
            return policy(torch.from_numpy(rgb)[None],torch.from_numpy(q)[None])[0].numpy()
    output.mkdir(parents=True)
    renderer = Renderer(output)
    rows = []
    try:
        for case in cases(seed):
            if case['group']!=group or case['split']!='test':
                continue
            if color is not None and case['piece_color']!=color:
                continue
            for phase in (0,1):
                score,_ = play(case,phase,renderer,actor=actor)
                center,_ = play(case,phase,center_only=True)
                rows.append(score | dict(square_center=center))
                print(case['id'],phase,score.get('failure',score.get('final_mm')),flush=True)
    finally:
        renderer.close()
    save(output/'results.json',rows)
    if checkpoint is not None:
        with checkpoint.open('rb') as f:
            save(output/'checkpoint.json',dict(sha256=hashlib.file_digest(f,'sha256').hexdigest()))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('generate','screen','merge','evaluate'))
    p.add_argument('output',type=Path)
    p.add_argument('--group')
    p.add_argument('--seed',type=int,default=121)
    p.add_argument('--shards',type=Path)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--color',choices=('white','black'))
    args = p.parse_args()
    if args.mode=='merge':
        merge(args.output,args.shards)
    elif args.mode=='evaluate':
        evaluate(args.output,args.seed,args.group,args.checkpoint,args.color)
    else:
        generate(args.output,args.seed,args.group,args.mode=='screen')
