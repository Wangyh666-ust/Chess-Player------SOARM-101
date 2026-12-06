"""Train a small PPO residual around frozen ACT; never train on held-out games.

Substantial training requires a separately scored ACT validation baseline.
--smoke-test is capped at 256 RL steps and produces a diagnostic-only model.
It tests plumbing; it never establishes a useful IL or RL controller.
"""

import argparse
from pathlib import Path

import torch
from stable_baselines3 import PPO

from manipulation.act_policy import PolicyRunner
from manipulation.episodes import read_episode
from manipulation.experiment import load_batch, rescore_rollout
from manipulation.residual import ResidualEnv
from manipulation.rollout import RolloutEnv
from robot_calibration.records import read_json, sha256, write_json

DEFAULT_CONFIG = Path(__file__).with_name('configs') / 'residual.json'
DEFAULT_WRIST = Path(__file__).with_name('configs') / 'wrist_feedback.json'


def verify_baseline(path, checkpoint):
    """Require 45/50+ independent validation wins from this exact frozen ACT.

    Re-read raw physical evidence and reject expert replays/assisted rollouts.
    This implements the roadmap's IL prerequisite, not a deployment approval.
    """
    report = read_json(path)
    checkpoint_hash = sha256(checkpoint)
    cases = report['cases']
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    training_groups = set(payload['training_provenance']['split_groups']['train'])
    if (report.get('status') != 'completed' or report.get('split') != 'validation'
            or report.get('checkpoint_sha256') != checkpoint_hash
            or report.get('residual_sha256') is not None or len(cases) < 50
            or len({row['id'] for row in cases}) != len(cases)
            or any(row['id'] in training_groups for row in cases)):
        raise ValueError('RL requires an unassisted 50+ case validation baseline for this ACT checkpoint')

    successes = 0
    for row in cases:
        if row.get('status') != 'executed' or row.get('returncode') != 0:
            continue
        manifest, physical = rescore_rollout(row)
        criteria = read_json(Path(__file__).parents[1] / 'simulation/evaluation/criteria.json')
        if (manifest['mode'] != 'learned_policy' or manifest['checkpoint_sha256'] != checkpoint_hash
                or manifest.get('residual_sha256') is not None or manifest['criteria'] != criteria):
            raise ValueError('Baseline contains assisted or mismatched policy execution')
        successes += physical.get('complete_transfer_success') is True

    if successes / len(cases) < .9:
        raise ValueError(f'ACT baseline is not ready for RL: {successes}/{len(cases)} successes')
    return dict(cases=len(cases), successes=successes, sha256=sha256(path))


def train(batch, checkpoint, output, timesteps=100000, baseline=None,
          config_path=DEFAULT_CONFIG, wrist_path=DEFAULT_WRIST, smoke_test=False, seed=7):
    """Reuse the existing rollout/checker and SB3 PPO; ACT weights remain frozen."""
    if type(timesteps) is not int or timesteps < 1 or (smoke_test and timesteps > 256):
        raise ValueError('Positive timesteps required; smoke tests are limited to 256')
    if not smoke_test and baseline is None:
        raise ValueError('Supply --baseline-results after ACT meets the IL gate')
    gate = verify_baseline(baseline, checkpoint) if not smoke_test else None
    plan, batch_report = load_batch(batch)
    training_cases = []
    for row in sorted(batch_report['attempted'], key=lambda row: row['id']):
        if row['split'] != 'train' or 'output' not in row:
            continue
        root = Path(row['output'])
        queries = list((root / 'expert').glob('step*/query.json'))
        if (root / 'episode_000.json').exists() and len(queries) == 1:
            training_cases.append((queries[0], read_episode(root / 'episode_000.json')))
    if not training_cases:
        raise ValueError('No recorded training-case initializations')

    torch.set_num_threads(2)
    base = PolicyRunner(checkpoint, device='cpu')
    base_weights = {key: value.clone() for key, value in base.model.state_dict().items()}
    for parameter in base.model.parameters():
        parameter.requires_grad_(False)
    config, wrist = read_json(config_path), read_json(wrist_path)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(status='running', smoke_only=smoke_test, baseline=gate,
                    base_checkpoint_sha256=sha256(checkpoint), config=config, wrist_config=wrist,
                    batch_sha256=sha256(Path(batch) / 'results.json'), timesteps=timesteps, seed=seed,
                    source_sha256={name: sha256(Path(__file__).with_name(name)) for name in
                                   ('train_residual.py', 'residual.py', 'rollout.py', 'act_policy.py', 'wrist_feedback.py')})
    write_json(output / 'manifest.json', manifest)

    def factory(case_seed):
        query, episode = training_cases[case_seed % len(training_cases)]
        return RolloutEnv(Path(plan['workspace']), query, episode['gripper_controller'],
                          episode['samples'][0]['state'], max_steps=18000,
                          wrist_feedback_config=dict(wrist, seed=case_seed))

    env = ResidualEnv(factory, base, config, output / 'episodes')
    try:
        model = PPO('MlpPolicy', env, n_steps=32 if smoke_test else 256, batch_size=32,
                    n_epochs=1 if smoke_test else 10, policy_kwargs=dict(net_arch=[64, 64]),
                    seed=seed, device='cpu', verbose=1)
        model.learn(total_timesteps=timesteps)
        model.save(output / 'residual.zip')
        manifest.update(status='completed', actual_timesteps=model.num_timesteps,
                        residual_sha256=sha256(output / 'residual.zip'))
    except BaseException as error:
        manifest.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        env.close()
        manifest['act_weights_unchanged'] = (
            sha256(checkpoint) == manifest['base_checkpoint_sha256']
            and all(torch.equal(value, base.model.state_dict()[key]) for key, value in base_weights.items()))
        write_json(output / 'manifest.json', manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--timesteps', type=int, default=100000)
    parser.add_argument('--baseline-results', type=Path)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--wrist-feedback', type=Path, default=DEFAULT_WRIST)
    parser.add_argument('--smoke-test', action='store_true')
    parser.add_argument('--seed', type=int, default=7)
    args = parser.parse_args()
    train(args.batch, args.checkpoint, args.output, args.timesteps, args.baseline_results,
          args.config, args.wrist_feedback, args.smoke_test, args.seed)


if __name__ == '__main__':
    main()
