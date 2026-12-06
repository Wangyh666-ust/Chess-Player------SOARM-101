"""Train one LeRobot ACT on chess alignment trajectories and export sim inference."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy


class Inference(nn.Module):
    def __init__(self, actor, state_mean, state_std, max_step, residual=False, mask_arm=True):
        super().__init__()
        self.actor = actor
        self.register_buffer('state_mean', state_mean)
        self.register_buffer('state_std', state_std)
        self.register_buffer('rgb_mean', torch.tensor([.485,.456,.406])[None,None,:,None,None])
        self.register_buffer('rgb_std', torch.tensor([.229,.224,.225])[None,None,:,None,None])
        self.max_step = max_step
        self.residual = residual
        self.mask_arm = mask_arm

    def observations(self, images, state):
        normalized = (state-self.state_mean)/self.state_std
        if self.residual and self.mask_arm:
            normalized = torch.cat((torch.zeros_like(normalized[:,:6]), normalized[:,6:]),dim=-1)
        return {'observation.state': normalized,
                'observation.images': list(((images.float()/255-self.rgb_mean)/self.rgb_std).unbind(1))}

    def limit(self, action):
        return action * (self.max_step / action.norm(dim=-1,keepdim=True).clamp_min(self.max_step))

    def forward(self, images, state):
        action = self.actor(self.observations(images,state))[0][:,0] * self.max_step
        if self.residual:
            action = self.limit(-10*state[:,6:8]) + action.clamp(-1.5,1.5)
        return self.limit(action)


def read_split(dataset, name, manifest, device):
    path = dataset/f'{name}.npz'
    with path.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest() != manifest['arrays'][name]:
            raise ValueError(f'{name} arrays changed after generation')
    with np.load(path) as arrays:
        data = {k:torch.from_numpy(arrays[k]).to(device) for k in ('images','state','action')}
    ep, steps, views, channels, _, _ = data['images'].shape
    if (ep == 0 or steps != manifest['steps'] or (views,channels) != (2,3)
            or data['state'].shape != (ep,steps,10) or data['action'].shape != (ep,steps,2)):
        raise ValueError(f'Invalid {name} trajectory shapes')
    if not all(torch.isfinite(data[k]).all() for k in ('state','action')):
        raise ValueError(f'Nonfinite {name} supervision')
    return data


def train(dataset, output, steps, batch_size, seed, device, pretrained, rollout_steps=()):
    if device == 'cuda' and (not torch.cuda.is_available() or not torch.version.hip):
        raise RuntimeError('Expected the desktop ROCm GPU')
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    manifest = json.loads((dataset/'manifest.json').read_text())
    six_piece = manifest.get('state_schema')=='six_piece_v1'
    if six_piece and (not rollout_steps or (dataset/'test.npz').exists()):
        raise ValueError('Six-piece training exports frozen candidates with test data held locally')
    cells = [set('-'.join(groups).split('-')) for groups in manifest['pairs'].values()]
    if any(a & b for i,a in enumerate(cells) for b in cells[i+1:]):
        raise ValueError('Square leakage across alignment splits')
    train_data = read_split(dataset, 'train', manifest, device)
    validation = read_split(dataset, 'validation', manifest, device)
    horizon = 3
    frames = manifest['steps']
    scale = manifest['max_step_mm']
    feature = train_data['images'].shape[-3:]
    cfg = ACTConfig(input_features={
        'observation.state': PolicyFeature(type=FeatureType.STATE, shape=(10,)),
        **{f'observation.images.{v}':PolicyFeature(type=FeatureType.VISUAL,shape=feature)
           for v in ('fixed','wrist')}},
        output_features={'action':PolicyFeature(type=FeatureType.ACTION,shape=(2,))},
        chunk_size=horizon,n_action_steps=1,device=device,push_to_hub=False,
        use_vae=False,dim_model=192,dim_feedforward=768,n_encoder_layers=2,
        pretrained_backbone_weights='ResNet18_Weights.IMAGENET1K_V1' if pretrained else None,
        optimizer_lr=3e-4,optimizer_lr_backbone=5e-5)
    policy = ACTPolicy(cfg).to(device)
    states = train_data['state'].flatten(0,1)
    net = Inference(policy.model, states.mean(0).cpu(), states.std(0).clamp_min(.05).cpu(), scale,
                    residual=bool(rollout_steps),mask_arm=not six_piece).to(device)
    optimizer = torch.optim.AdamW(policy.get_optim_params(), lr=cfg.optimizer_lr,
                                  weight_decay=cfg.optimizer_weight_decay)
    output.mkdir(parents=True,exist_ok=False)
    action_norm = train_data['action'].norm(dim=-1).cpu().numpy()
    active = np.argwhere(action_norm >= .5)
    hold = np.argwhere(action_norm < .5)
    if rollout_steps and (not len(active) or not len(hold) or batch_size<4):
        raise ValueError('Residual training needs moving samples, holds, and a batch of at least four')
    n_hold = batch_size//2 if six_piece else batch_size//4
    # For every future chunk token, subtract that token's own planner proposal.
    targets = train_data['action']
    if rollout_steps:
        targets = targets - net.limit(-10*train_data['state'][...,6:8])

    def export(model, path):
        model.cpu().eval()
        torch.backends.mha.set_fastpath_enabled(False)
        example = (validation['images'][0,:2].cpu(), validation['state'][0,:2].cpu())
        with torch.inference_mode():
            traced = torch.jit.freeze(torch.jit.trace(model,example,strict=True))
            torch.testing.assert_close(traced(example[0][:1],example[1][:1]),
                                       model(example[0][:1],example[1][:1]))
            traced.save(str(path))

    @torch.no_grad()
    def assess(data):
        net.eval()
        ims = data['images'].flatten(0,1)
        q = data['state'].flatten(0,1)
        pred = torch.cat([net(x,s) for x,s in zip(ims.split(32),q.split(32),strict=True)])
        delta = (pred - data['action'].flatten(0,1)).norm(dim=-1)
        baseline = data['action'].flatten(0,1).norm(dim=-1)
        return dict(samples=len(delta),action_error_mm=float(delta.mean()),zero_action_error_mm=float(baseline.mean()))

    best, selected = float('inf'), None
    with (output/'metrics.jsonl').open('w') as log:
        for step in range(1, steps+1):
            net.train()
            if rollout_steps:
                picks = np.concatenate((active[rng.integers(len(active),size=batch_size-n_hold)],
                                        hold[rng.integers(len(hold),size=n_hold)]))
                episodes, starts = picks.T
            else:
                episodes = rng.integers(len(train_data['state']),size=batch_size)
                starts = rng.integers(frames,size=batch_size)
            future = starts[:,None]+np.arange(horizon)
            chunks = targets[episodes[:,None],np.minimum(future,frames-1)]/scale
            valid = torch.from_numpy(future<frames).to(device)
            images = train_data['images'][episodes,starts]
            states = train_data['state'][episodes,starts]
            obs = net.observations(images,states)
            predicted = policy.model(obs)[0]
            if rollout_steps:
                weights = valid * predicted.new_tensor([1., .5, .5])
                loss = ((predicted-chunks).abs().mean(-1)*weights).sum()/weights.sum()
            else:
                loss = F.l1_loss(predicted[valid],chunks[valid])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(),10.,error_if_nonfinite=True)
            optimizer.step()
            if step==1 or step%50==0 or step==steps:
                result = assess(validation)
                if not rollout_steps and result['action_error_mm'] < best:
                    best, selected = result['action_error_mm'], step
                    torch.save(net.state_dict(),output/'best.pt')
                row = dict(step=step,loss=float(loss.detach()),validation=result,best_step=selected)
                line = json.dumps(row)
                log.write(line+'\n')
                log.flush()
                print(line,flush=True)
            if step in rollout_steps:
                # Export a copy so optimizer state and CUDA parameters stay paired.
                export(copy.deepcopy(net),output/f'inference-{step}.pt')

    if rollout_steps:
        (output/'result.json').write_text(json.dumps(dict(
            seed=seed,steps=steps,candidates=list(rollout_steps),active_rows=len(active),hold_rows=len(hold),
            active_batch_fraction=(batch_size-n_hold)/batch_size,
            dataset_sha256={k:manifest['arrays'][k] for k in ('train','validation')},
            action='square-centering plus ACT residual',selection='fixed update' if len(rollout_steps)==1 else 'external closed-loop validation',
            test_accessed=False),indent=2)+'\n')
        return
    net.load_state_dict(torch.load(output/'best.pt',map_location=device,weights_only=True))
    heldout = assess(read_split(dataset,'test',manifest,device))
    policy.save_pretrained(output/'policy')
    export(net,output/'inference.pt')
    score = dict(seed=seed,steps=steps,selected_step=selected,validation_action_error_mm=best,
                 dataset_sha256=manifest['arrays'],pretrained=pretrained,heldout_pair=manifest['pairs']['test'],
                 heldout_teacher_frames=heldout)
    (output/'result.json').write_text(json.dumps(score,indent=2)+'\n')
    print(json.dumps(score),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--steps',type=int,default=600)
    parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--seed',type=int,default=53)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--no-pretrained',action='store_true')
    parser.add_argument('--rollout-steps',nargs='+',type=int,default=(),
                        help='Train a balanced planner residual and export these validation candidates')
    args=parser.parse_args()
    if min(args.steps,args.batch_size) <= 0:
        parser.error('Steps and batch size must be positive')
    if any(step<1 or step>args.steps for step in args.rollout_steps):
        parser.error('Candidate step must be within the training run')
    train(args.dataset,args.output,args.steps,args.batch_size,args.seed,args.device,not args.no_pretrained,
          args.rollout_steps)
