"""Multi-episode ACT training with train-only normalization and held-out selection.

Run after visual_campaign collection. Validation imitation errors select the
checkpoint; they do not certify closed-loop transfer success. Test stays sealed.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from manipulation.train_visual_act import digest


def chunk_indices(starts, ends, horizon):
    indices = np.asarray(starts)[:, None] + np.arange(horizon)
    pad = indices >= np.asarray(ends)[:, None]
    return np.minimum(indices, np.asarray(ends)[:, None] - 1), pad


def initialize_vision_stem(policy, checkpoint):
    """Initialize a LeRobot ACT image backbone from an auxiliary vision task."""
    import torch

    weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
    expected = policy.state_dict()
    if not isinstance(weights, dict) or not weights:
        raise ValueError('Expected a nonempty vision stem state dictionary')
    for key, value in weights.items():
        if (not key.startswith('model.backbone.') or key not in expected
                or not isinstance(value, torch.Tensor) or value.shape != expected[key].shape
                or value.dtype != expected[key].dtype or not torch.isfinite(value).all()):
            raise ValueError(f'Incompatible vision stem tensor: {key}')
    policy.load_state_dict(weights, strict=False)


def load_split(campaign, scope, split, pilot=False):
    manifest = json.loads((campaign / 'campaign.json').read_text())
    status = json.loads((campaign / 'collection-status.json').read_text())
    if not pilot and (status['status'] != 'collection_complete' or not status.get('ready_for_training')):
        raise ValueError('Need completed collection with >=50 train and >=5 validation demonstrations')
    if split not in ('train', 'validation'):
        raise ValueError('Test is sealed from training')
    cases = {c['id']: c for c in manifest['cases']}
    records, arrays, identities = [], [], set()
    for attempt in sorted(status['attempts'], key=lambda r: r['id']):
        if not attempt['admitted'] or attempt['split'] != split:
            continue
        case = cases[attempt['id']]
        if case['split'] != split or case['arrangement'] in identities:
            raise ValueError('Split mismatch or duplicate arrangement')
        identities.add(case['arrangement'])
        root = campaign / 'prepared' / scope / case['id']
        meta = json.loads((root / 'manifest.json').read_text())
        if meta['scope'] != scope or digest(root / 'data.npz') != meta['data_sha256']:
            raise ValueError('Scope/hash mismatch')
        if meta['physical_report']['complete_transfer_success'] is not True:
            raise ValueError('Unsuccessful demonstration')
        if meta['control_hz'] != 30:
            raise ValueError('Expected 30Hz data')
        if records:
            for key in ('joint_order', 'units', 'gripper_controller', 'task', 'images'):
                if meta[key] != records[0]['metadata'][key]:
                    raise ValueError('Incompatible demonstration contract: ' + key)
        with np.load(root / 'data.npz') as data:
            episode = {k: data[k].copy() for k in ('images', 'state', 'arm', 'grip')}
        n = len(episode['state'])
        if n < 30 or any(len(v) != n for v in episode.values()):
            raise ValueError('Invalid episode dimensions')
        arrays.append(episode)
        records.append(dict(id=case['id'], length=n, metadata=meta))
    minimum = 2 if pilot else (50 if split == 'train' else 5)
    if len(arrays) < minimum:
        raise ValueError(f'Need at least {minimum} admitted {split} episodes')
    merged = {k: np.concatenate([a[k] for a in arrays]) for k in arrays[0]}
    bounds = np.cumsum([r['length'] for r in records])
    return merged, np.r_[0, bounds[:-1]], bounds, records, identities


def train(campaign, scope, output, steps=5000, batch_size=8, horizon=30, seed=7, interval=200, pilot=False,
          vision_stem=None):
    import torch
    import torch.nn.functional as F
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    if not torch.cuda.is_available() or not torch.version.hip:
        raise RuntimeError('Expected desktop ROCm GPU')
    if min(steps, batch_size, horizon, interval) < 1:
        raise ValueError('Training sizes must be positive')
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    splits = {s: load_split(campaign, scope, s, pilot=pilot) for s in ('train', 'validation')}
    if splits['train'][4] & splits['validation'][4]:
        raise ValueError('Arrangement leakage')
    for key in ('joint_order', 'units', 'gripper_controller', 'task', 'images'):
        if splits['train'][3][0]['metadata'][key] != splits['validation'][3][0]['metadata'][key]:
            raise ValueError('Train/validation contract mismatch: ' + key)
    output.mkdir(parents=True, exist_ok=False)
    training = splits['train'][0]
    stats = {}
    for key in ('state', 'arm'):
        values = torch.from_numpy(training[key])
        stats[key + '_mean'] = values.mean(0)
        stats[key + '_std'] = values.std(0).clamp_min(.01)
    torch.save(stats, output / 'normalization.pt')
    stats = {k: v.cuda() for k, v in stats.items()}
    height, width = training['images'].shape[-2:]
    cfg = ACTConfig(input_features={
        'observation.state': PolicyFeature(type=FeatureType.STATE, shape=(6,)),
        **{f'observation.images.{v}': PolicyFeature(type=FeatureType.VISUAL, shape=(3, height, width))
           for v in ('fixed', 'wrist')}},
        output_features={'action': PolicyFeature(type=FeatureType.ACTION, shape=(8,))},
        chunk_size=horizon, n_action_steps=min(3, horizon), device='cuda', push_to_hub=False)
    policy = ACTPolicy(cfg).cuda()
    if vision_stem is not None:
        initialize_vision_stem(policy, vision_stem)
    optimizer = torch.optim.AdamW(policy.get_optim_params(), lr=cfg.optimizer_lr,
                                  weight_decay=cfg.optimizer_weight_decay)
    mean = torch.tensor([.485, .456, .406], device='cuda')[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device='cuda')[None, :, None, None]

    def batch(split, starts, ends):
        arrays = splits[split][0]
        idx, pad = chunk_indices(starts, ends, horizon)
        g = torch.from_numpy(arrays['grip'][idx]).long().cuda()
        arm = (torch.from_numpy(arrays['arm'][idx]).cuda() - stats['arm_mean']) / stats['arm_std']
        images = torch.from_numpy(arrays['images'][starts]).cuda().float() / 255
        return dict(**{'observation.state': (torch.from_numpy(arrays['state'][starts]).cuda()
                    - stats['state_mean']) / stats['state_std'],
                    'observation.images': [(images[:, v] - mean) / std for v in range(2)]},
                    action=torch.cat([arm, F.one_hot(g, 3).float()], -1),
                    action_is_pad=torch.from_numpy(pad).cuda()), g

    @torch.no_grad()
    def evaluate():
        policy.eval()
        episode_metrics = []
        for lo, hi in zip(splits['validation'][1], splits['validation'][2]):
            # Fixed evenly spaced starts, equal episode weighting; no test frames.
            starts = np.unique(np.linspace(lo, hi - 1, min(32, hi - lo)).astype(int))
            total = np.zeros(4)
            for begin in range(0, len(starts), batch_size):
                chunk = starts[begin:begin + batch_size]
                b, g = batch('validation', chunk, np.full(len(chunk), hi))
                pred = policy.model({k: v for k, v in b.items() if k not in ('action', 'action_is_pad')})[0]
                valid = ~b['action_is_pad']
                l1 = (pred[..., :5] - b['action'][..., :5]).abs()[valid].mean()
                ce = F.cross_entropy(pred[..., 5:][valid], g[valid])
                mae = ((pred[..., :5] - b['action'][..., :5]).abs() * stats['arm_std'])[valid].mean()
                accuracy = (pred[..., 5:].argmax(-1)[valid] == g[valid]).float().mean()
                total += np.array([float(l1 + ce), float(mae), float(accuracy), 1])
            episode_metrics.append(total[:3] / total[3])
        scores = np.mean(episode_metrics, axis=0)
        return dict(selection_loss=float(scores[0]), arm_mae_rad=float(scores[1]), intent_accuracy=float(scores[2]))

    provenance = dict(purpose='small_data_pipeline_preflight' if pilot else '50_demo_baseline',
        seed=seed, steps=steps, batch_size=batch_size, horizon=horizon, scope=scope,
        campaign_sha256=digest(campaign / 'campaign.json'), trainer_sha256=digest(__file__),
        episodes={s: [{'id': r['id'], 'sha256': r['metadata']['data_sha256']} for r in splits[s][3]] for s in splits},
        normalization='training frames only', validation='fixed starts, equal episode weighting, successful expert subset',
        test_accessed=False, closed_loop_success_established=False)
    if vision_stem is not None:
        provenance['vision_stem'] = {'path': str(vision_stem), 'sha256': digest(vision_stem)}
    (output / 'manifest.json').write_text(json.dumps(provenance, indent=2) + '\n')
    best, best_step = float('inf'), None
    began = time.monotonic()
    with (output / 'metrics.jsonl').open('w') as log:
        for step in range(1, steps + 1):
            policy.train()
            # Sample episodes uniformly, then starts; chunks cannot cross episodes.
            which = rng.integers(len(splits['train'][1]), size=batch_size)
            lo, hi = splits['train'][1][which], splits['train'][2][which]
            starts = rng.integers(lo, hi)
            b, g = batch('train', starts, hi)
            pred, (mu, logvar) = policy.model(b)
            valid = ~b['action_is_pad']
            l1 = (pred[..., :5] - b['action'][..., :5]).abs()[valid].mean()
            ce = F.cross_entropy(pred[..., 5:][valid], g[valid])
            kl = -.5 * (1 + logvar - mu.square() - logvar.exp()).sum(-1).mean()
            loss = l1 + ce + cfg.kl_weight * kl
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 10, error_if_nonfinite=True)
            optimizer.step()
            if step % interval == 0 or step == steps:
                metrics = evaluate()
                if not np.isfinite(list(metrics.values())).all():
                    raise RuntimeError('Nonfinite validation metrics')
                if metrics['selection_loss'] < best:
                    best, best_step = metrics['selection_loss'], step
                    policy.save_pretrained(output / 'policy')
                    torch.save(dict(step=step, optimizer=optimizer.state_dict(),
                                    torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                                    numpy_rng=rng.bit_generator.state), output / 'training-state.pt')
                row = dict(step=step, training_loss=float(loss.detach()), validation=metrics,
                           best_step=best_step, elapsed_s=time.monotonic() - began)
                log.write(json.dumps(row) + '\n'); log.flush()
                print(json.dumps(row), flush=True)
    (output / 'result.json').write_text(json.dumps(dict(status='completed', best_step=best_step,
        best_validation_loss=best, policy_sha256=digest(output / 'policy/model.safetensors'),
        **provenance), indent=2) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign', type=Path, required=True)
    p.add_argument('--scope', choices=('grasp', 'place'), required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=5000)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--horizon', type=int, default=30)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--interval', type=int, default=200)
    p.add_argument('--pilot', action='store_true', help='Explicit small-data preflight; not the 50-demo baseline')
    p.add_argument('--initialize-vision-stem', type=Path, help='Auxiliary ACT backbone weights')
    a = p.parse_args()
    train(a.campaign, a.scope, a.output, a.steps, a.batch_size, a.horizon, a.seed, a.interval, a.pilot,
          a.initialize_vision_stem)
