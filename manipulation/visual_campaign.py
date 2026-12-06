"""Freeze a fixed-task visual curriculum and collect physically scored RGB demos.

These are manipulation layouts, not legal chess games. Test cases are frozen but
never collected here. Each expert runs in a separate process (runtime globals).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import fcntl
import json
from itertools import zip_longest
from pathlib import Path
import random
import subprocess
import sys

from manipulation.train_visual_act import digest, prepare


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def freeze(template_path, output, workspace, cameras, seed=20261120):
    template = json.loads(template_path.read_text())
    step = template['steps'][0]
    target = next(p for p in template['pieces'] if p['key'] == step['key'])
    others = [p for p in template['pieces'] if p['key'] != step['key']]
    squares = [f'{f}{r}' for f in 'abcdefgh' for r in '12345678'
               if f'{f}{r}' not in (step['source'], step['dest'])]
    output.mkdir(parents=True, exist_ok=False)
    (output / 'sessions').mkdir()
    cases, seen = [], set()
    for split, count in [('train', 100), ('validation', 20), ('test', 50)]:
        for index in range(count):
            case_seed = seed + len(cases)
            rng = random.Random(case_seed)
            session = copy.deepcopy(template)
            # Balanced sparse-to-cluttered layouts; all attempts remain recorded.
            chosen = rng.sample(others, (3, 5, 8, 11)[index % 4])
            placed = rng.sample(squares, len(chosen))
            pieces = [copy.deepcopy(target)]
            pieces.extend(dict(p, square=square) for p, square in zip(chosen, placed))
            identity = json.dumps(sorted((p['key'], p['square']) for p in pieces))
            if identity in seen:
                raise ValueError('Duplicate board arrangement')
            seen.add(identity)
            name = f'{split}-{index:03d}'
            session.update(id=name, pieces=pieces, steps=[copy.deepcopy(step)], expected_steps=1,
                           deadline_s=7500, wall_per_action_s=7200)
            path = output / 'sessions' / (name + '.json')
            write(path, session)
            cases.append(dict(id=name, split=split, seed=case_seed, session=str(path.resolve()),
                              sha256=digest(path), neighbours=len(chosen), arrangement=identity))
    manifest = dict(scope='Fixed-task manipulation layouts; not legal-game distribution',
                    task={k: step[k] for k in ('key', 'type', 'source', 'dest')},
                    workspace=str(workspace.resolve()), cameras=str(cameras.resolve()),
                    camera_sha256=digest(cameras), template_sha256=digest(template_path),
                    collection_source_sha256=digest(Path(__file__)), cases=cases,
                    train_success_target=50, validation_attempts=20, test_attempts=50,
                    limitations=['No target pose jitter yet', 'No cross-piece or cross-move claim',
                                 'Successful-only validation labels are not an unbiased rollout score'])
    write(output / 'campaign.json', manifest)
    return manifest


def collect(output, workers=4, resume=False):
    if not 1 <= workers <= 4:
        raise ValueError('Use one to four simulation workers')
    manifest = json.loads((output / 'campaign.json').read_text())
    if digest(manifest['cameras']) != manifest['camera_sha256']:
        raise ValueError('Camera configuration changed')
    status_path = output / 'collection-status.json'
    if status_path.exists() and not resume:
        raise ValueError('Existing run: inspect status rather than overwriting attempts')
    if resume:
        status = json.loads(status_path.read_text())
        if status['status'] != 'collecting':
            raise ValueError('Only an interrupted collection can resume')
    else:
        status = dict(status='collecting', train_success_target=50, attempts=[],
                      training_started=False, test_executed=False)
    write(status_path, status)
    # Validation is interleaved so its pipeline is exercised early, not used to
    # select which arrangements to retain. Every validation attempt stays counted.
    train = [c for c in manifest['cases'] if c['split'] == 'train']
    val = [c for c in manifest['cases'] if c['split'] == 'validation']
    pending = [c for pair in zip_longest(train[:20], val) for c in pair if c is not None] + train[20:]
    finished = {r['id'] for r in status['attempts']}
    pending = [c for c in pending if c['id'] not in finished]
    for case in pending:
        dest = output / 'demos' / case['id']
        if dest.exists():
            archive = output / 'interrupted' / f"{case['id']}-{len(status.get('interruptions', []))}"
            archive.mkdir(parents=True, exist_ok=False)
            dest.rename(archive / 'demo')
            for scope in ('grasp', 'place'):
                prepared = output / 'prepared' / scope / case['id']
                if prepared.exists():
                    prepared.rename(archive / scope)
            log = output / (case['id'] + '.log')
            if log.exists():
                log.rename(archive / 'collection.log')
            status.setdefault('interruptions', []).append(dict(id=case['id'], archive=str(archive),
                reason='Previous process interrupted; preserved partial output and retrying same frozen case'))
    write(status_path, status)

    def attempt(case):
        if digest(case['session']) != case['sha256']:
            raise ValueError('Frozen session changed')
        dest = output / 'demos' / case['id']
        dest.parent.mkdir(exist_ok=True)
        with (output / (case['id'] + '.log')).open('w') as log:
            process = subprocess.run([sys.executable, '-m', 'manipulation.collect_demos',
                '--workspace', manifest['workspace'], '--session', case['session'],
                '--cameras', manifest['cameras'], '--record-images', '--output', str(dest)],
                stdout=log, stderr=subprocess.STDOUT)
        row = dict(id=case['id'], split=case['split'], exit_code=process.returncode,
                   admitted=False, demo=str(dest.resolve()))
        report = dest / 'recording/physical-report.json'
        if report.exists():
            row['physical_report'] = json.loads(report.read_text())
        if process.returncode == 0 and row.get('physical_report', {}).get('complete_transfer_success') is True:
            try:
                for scope in ('grasp', 'place'):
                    prepare(dest, output / 'prepared' / scope / case['id'], scope)
                row['admitted'] = True
            except Exception as exc:
                row['preparation_error'] = f'{type(exc).__name__}: {exc}'
        return row

    # Batches bound in-flight work; stop train attempts after 50 admissions.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while pending:
            successes = sum(r['admitted'] and r['split'] == 'train' for r in status['attempts'])
            if successes >= 50:
                pending = [c for c in pending if c['split'] == 'validation']
            batch, pending = pending[:workers], pending[workers:]
            futures = {pool.submit(attempt, c): c for c in batch}
            for future in as_completed(futures):
                case = futures[future]
                try:
                    row = future.result()
                except Exception as exc:
                    row = dict(id=case['id'], split=case['split'], admitted=False, error=str(exc))
                status['attempts'].append(row)
                write(status_path, status)
    counts = {s: sum(r['admitted'] and r['split'] == s for r in status['attempts'])
              for s in ('train', 'validation')}
    status.update(status='collection_complete', admitted=counts,
                  ready_for_training=counts['train'] >= 50 and counts['validation'] >= 5)
    write(status_path, status)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--template', type=Path)
    p.add_argument('--workspace', type=Path)
    p.add_argument('--cameras', type=Path)
    p.add_argument('--collect', action='store_true')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    if a.template:
        if not a.workspace or not a.cameras:
            p.error('--template requires --workspace and --cameras')
        freeze(a.template, a.output, a.workspace, a.cameras)
    if a.collect:
        with (a.output / 'collection.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            collect(a.output, a.workers, a.resume)
