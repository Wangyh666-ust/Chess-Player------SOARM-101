"""Offline placement-hover PPO on a planar response model. Distances are board mm."""
import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

STEP = 2.
TOL = 5.
HORIZON = 5
MARGIN = 1.5
# Hold or travel toward the estimated target, optionally compensating cross-axis drift.
ACTIONS = [(0., 0.)] + [(mm, angle) for mm in (1., 2.) for angle in (-30., 0., 30.)]
CORNERS = np.array([[-1,-1],[-1,1],[1,-1],[1,1]])
SEEDS = (31, 53, 79)


def features(errors, previous, remaining):
    """Use only the estimated held-base minus target offsets and command history."""
    if len(errors) == 0 or not np.isfinite(errors).all():
        return np.zeros(7, dtype=np.float32)
    center = np.median(errors, axis=0)
    spread = np.ptp(errors, axis=0) / 2
    return np.clip(np.r_[center / 16, spread / 8, previous / STEP, remaining / HORIZON],
                   -2, 2).astype(np.float32)


def displacement(action, errors):
    """Filter each proposed step against all supplied wrist position hypotheses."""
    if not len(errors) or not np.isfinite(errors).all() or np.linalg.norm(errors,axis=1).max() <= TOL:
        return np.zeros(2)
    mm, angle = ACTIONS[action]
    offset = -np.median(errors, axis=0)
    norm = np.linalg.norm(offset)
    if not mm or norm < 1e-6:
        return np.zeros(2)
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    direction = np.array([c*offset[0]-s*offset[1],s*offset[0]+c*offset[1]]) / norm
    available = float((-errors @ direction).min()) - MARGIN
    if available < .35:
        return np.zeros(2)
    return min(mm, available) * direction


class LocalHover(gym.Env):
    """Five fresh observations around a stationary nominal waypoint; no release transition."""
    def __init__(self, stress=False):
        super().__init__()
        self.stress = stress
        self.action_space = gym.spaces.Discrete(len(ACTIONS))
        self.observation_space = gym.spaces.Box(-2., 2., (7,), np.float32)

    def observe(self):
        z = self.truth + self.bias + self.rng.normal(0, .35 if not self.stress else .8, 2)
        self.errors = z + CORNERS * self.spread
        return features(self.errors, self.previous, HORIZON-self.steps)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.rng = self.np_random
        angle = self.rng.uniform(-np.pi, np.pi)
        self.truth = self.rng.uniform(0, 15)*np.array([np.cos(angle), np.sin(angle)])
        self.spread = self.rng.uniform(.25, 4 if not self.stress else 6, 2)
        self.bias = self.rng.uniform(-1, 1, 2)*self.spread
        angle = np.deg2rad(self.rng.uniform(-35,35) if self.stress else self.rng.uniform(-20,20))
        c,s = np.cos(angle),np.sin(angle)
        self.response = np.array([[c,-s],[s,c]]) @ np.diag(self.rng.uniform(.45 if self.stress else .65,1.15,2))
        self.deadband = self.rng.uniform(.1,.8 if self.stress else .5)
        self.previous = np.zeros(2)
        self.steps = 0
        return self.observe(), {}

    def step(self, action):
        if self.steps >= HORIZON:
            raise RuntimeError("Reset the completed hover episode before requesting another correction")
        if not self.action_space.contains(action):
            raise ValueError("Invalid local correction action")
        delta = displacement(int(action), self.errors)
        before = np.linalg.norm(self.truth)
        realized = np.sign(delta)*np.maximum(0, np.abs(delta)-self.deadband)
        self.truth = self.truth + self.response @ realized
        after = np.linalg.norm(self.truth)
        reward = before-after-.10*np.linalg.norm(delta)-float(before<=TOL and after>TOL)
        self.previous = delta
        self.steps += 1
        return self.observe(), float(reward), False, self.steps==HORIZON, {'step_mm':float(np.linalg.norm(delta))}


def train(out):
    out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    for seed in SEEDS:
        env = DummyVecEnv([LocalHover for _ in range(8)])
        model = PPO('MlpPolicy', env, seed=seed, n_steps=128, batch_size=128, n_epochs=5,
                    gamma=.9, learning_rate=.0005, ent_coef=.01,
                    policy_kwargs={'net_arch':dict(pi=[32,32], vf=[32,32])}, device='cpu')
        model.learn(total_timesteps=32768)
        model.save(out/f'ppo-{seed}.zip')
        env.close()
        print(f'Completed {model.num_timesteps} steps, seed {seed}',flush=True)


def evaluate(out, archive):
    models = {f'ppo-{s}':PPO.load(out/f'ppo-{s}.zip',device='cpu') for s in SEEDS}
    def action(name, obs):
        if name=='hold':return 0
        if name=='geometric':return ACTIONS.index((2.,0.))
        return int(models[name].predict(obs,deterministic=True)[0])
    sim={}; replay={}
    for name in ['hold','geometric',*models]:
        sim[name]={}
        for stress in (False,True):
            env=LocalHover(stress);rows=[]
            for seed in range(100000,100256):
                obs,_=env.reset(seed=seed); initial=float(np.linalg.norm(env.truth)); path=0.
                for _ in range(HORIZON):
                    obs,_,_,_,info=env.step(action(name,obs));path+=info['step_mm']
                    assert info['step_mm']<=STEP+1e-8
                final=float(np.linalg.norm(env.truth))
                rows.append(dict(seed=seed,initial_mm=initial,final_mm=final,travel_mm=path))
            sim[name]['stress' if stress else 'nominal']=rows
        replay[name]=[]
        for r in archive:
            err=np.asarray(r['wrist_offsets_mm']).reshape(-1,2)
            move=displacement(action(name,features(err,np.zeros(2),HORIZON)),err)
            true=np.asarray(r['fixed_offsets_mm'])
            score=float(np.median(np.linalg.norm(true+move,axis=1)))
            if name=='geometric' and 'archive_geometric_action' in r:
                np.testing.assert_allclose(move,r['archive_geometric_action'],atol=1e-6)
            replay[name].append(dict(id=r['id'],session=r['session'],trial=r['trial'],action_mm=move.tolist(),one_step_mm=score))
    (out/'sim-evaluation.json').write_text(json.dumps(sim,indent=2))
    (out/'archive-replay.json').write_text(json.dumps(replay,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['train','evaluate'])
    parser.add_argument('output',type=Path)
    parser.add_argument('--archive',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.stage=='train':train(args.output)
    else:evaluate(args.output,json.loads(args.archive.read_text()))
