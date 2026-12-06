"""Collect, assemble and evaluate a frozen manipulation experiment.

Each simulator job runs in a fresh process. All attempted cases stay in the
report; only independently verified successes enter imitation training. Test
cases are reserved unless explicitly selected. No hardware connection is used.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import gzip
import math
from pathlib import Path
import subprocess
import sys
import time

from manipulation.create_cases import validate_session
from manipulation.dataset import build_index
from manipulation.episodes import merge_collections
from robot_calibration.records import read_json, sha256, write_json
from simulation.evaluation.check_episode import check_collection
from simulation.evaluation.physical import score_transfer

DEFAULT_APPROACH = Path(__file__).with_name('configs') / 'grasp_planning.json'


def rescore_rollout(row):
    """Bind a completed rollout to unchanged raw evidence before comparing it."""
    manifest_path = Path(row['rollout_manifest'])
    if sha256(manifest_path) != row['rollout_manifest_sha256']:
        raise ValueError('Rollout manifest changed')
    manifest = read_json(manifest_path)
    evidence = manifest_path.parent / 'physical.json.gz'
    if sha256(evidence) != row['physical_sha256']:
        raise ValueError('Physical evidence changed')
    with gzip.open(evidence, 'rt') as stream:
        score = score_transfer(json.load(stream), manifest['criteria'])
    return manifest, score


def compare(baseline_path, candidate_path, output):
    """Compare ACT and ACT+residual under identical recorded initial conditions.

    Report paired gains/losses and contacts, including unevaluable cases in the
    denominator. This is an experiment summary, never a deployment approval.
    """
    baseline, candidate = read_json(baseline_path), read_json(candidate_path)
    if (baseline['status'] != 'completed' or candidate['status'] != 'completed'
            or baseline['split'] != candidate['split']
            or baseline['checkpoint_sha256'] != candidate['checkpoint_sha256']
            or baseline.get('residual_sha256') is not None or not candidate.get('residual_sha256')):
        raise ValueError('Need completed ACT and ACT+residual results for the same checkpoint/split')
    first = {row['id']: row for row in baseline['cases']}
    second = {row['id']: row for row in candidate['cases']}
    if not first or first.keys() != second.keys() or len(first) != len(baseline['cases']) or len(second) != len(candidate['cases']):
        raise ValueError('Paired comparison requires the same unique cases')

    rows = []
    for key in sorted(first):
        a, b = first[key], second[key]
        row = dict(id=key, baseline_success=False, candidate_success=False, comparable=False)
        if all(r.get('status') == 'executed' and 'rollout_manifest' in r for r in (a, b)):
            am, ap = rescore_rollout(a)
            bm, bp = rescore_rollout(b)
            for field in ('checkpoint_sha256', 'episode_sha256', 'query_sha256',
                          'materialization_sha256', 'criteria', 'max_steps', 'wrist_feedback_config'):
                if am[field] != bm[field]:
                    raise ValueError(f'Unpaired {field}: {key}')
            if am['mode'] != 'learned_policy' or bm['mode'] != 'learned_policy':
                raise ValueError('Replays are not autonomous policy comparisons')
            row.update(comparable=ap['physical_result'] == bp['physical_result'] == 'evaluated',
                       baseline_physical_result=ap['physical_result'],
                       candidate_physical_result=bp['physical_result'],
                       baseline_success=a.get('returncode') == 0 and ap.get('complete_transfer_success') is True,
                       candidate_success=b.get('returncode') == 0 and bp.get('complete_transfer_success') is True,
                       baseline_contact=ap.get('checks', {}).get('no_prohibited_contact') is False,
                       candidate_contact=bp.get('checks', {}).get('no_prohibited_contact') is False)
        rows.append(row)

    before = sum(row['baseline_success'] for row in rows)
    after = sum(row['candidate_success'] for row in rows)
    failures = len(rows) - before
    report = dict(baseline_sha256=sha256(baseline_path), candidate_sha256=sha256(candidate_path),
                  cases=rows, total_cases=len(rows), comparable_cases=sum(r['comparable'] for r in rows),
                  baseline_successes=before, candidate_successes=after,
                  gained=sum(not r['baseline_success'] and r['candidate_success'] for r in rows),
                  lost=sum(r['baseline_success'] and not r['candidate_success'] for r in rows),
                  relative_failure_reduction=(after - before) / failures if failures else None,
                  baseline_contacts=sum(r.get('baseline_contact', False) for r in rows),
                  candidate_contacts=sum(r.get('candidate_contact', False) for r in rows),
                  inconclusive_pairs=sum(not r['comparable'] for r in rows),
                  scope='Paired simulation comparison only. Require broad cases/multiple seeds and calibrated hardware checks separately.')
    if Path(output).exists():
        raise FileExistsError(output)
    write_json(output, report)
    return report


def load_cases(path):
    """Reject modified inputs, duplicate groups and incorrect legal histories."""
    plan = read_json(path)
    seen, positions = set(), set()

    for filename, expected in plan['inputs_sha256'].items():
        if sha256(Path(filename)) != expected:
            raise ValueError(f'Case input changed: {filename}')

    for case in plan['cases']:
        key = case['id']
        if (key in seen or Path(key).name != key or key in ('', '.', '..')
                or case['split'] not in ('train', 'validation', 'test')):
            raise ValueError('Case IDs must be unique safe names with explicit splits')
        seen.add(key)

        session = Path(case['session'])
        if sha256(session) != case['session_sha256']:
            raise ValueError(f'Session changed: {key}')
        data = read_json(session)
        validate_session(data)
        history = data['chess_generation']
        expected_id = f'legal_game_{history["seed"]}_{history["game_index"]}'
        if (data['id'] != key or key != expected_id or history['fen'] != case['fen']
                or case['fen'].split()[0] in positions):
            raise ValueError('Case identity differs from saved session')
        positions.add(case['fen'].split()[0])

    return plan


def run_job(command, log, timeout):
    """Bound one subprocess; retain its output and timing even on failure."""
    start = time.monotonic()
    with log.open('x') as stream:
        try:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout)
            record = dict(returncode=result.returncode)
        except subprocess.TimeoutExpired:
            record = dict(returncode=None, error='timeout')

    return dict(record, elapsed_s=time.monotonic() - start, command=command)


def verified_collection(path):
    """Rescore hashed physical evidence; an empty collection is never success."""
    manifest_path = path / 'manifest.json'
    if not manifest_path.exists():
        return dict(success=False, reason='No recorded episode')
    manifest = read_json(manifest_path)
    if manifest.get('status') != 'completed' or not manifest.get('episodes'):
        return dict(success=False, reason='No completed recording')

    report = check_collection(path)
    success = (report['data_status'] == 'valid' and bool(report['episodes'])
               and all(row.get('complete_transfer_success') is True for row in report['episodes']))
    return dict(success=success, integrity=report)


def collect(cases_path, output, splits, config_path=DEFAULT_APPROACH, workers=2, timeout=600):
    """Execute exactly the selected preassigned cases, never replace failures."""
    cases_path, output = Path(cases_path).resolve(), Path(output).resolve()
    plan = load_cases(cases_path)
    selected = [case for case in plan['cases'] if case['split'] in splits]
    if not selected or not set(splits) <= {'train', 'validation', 'test'}:
        raise ValueError('Select existing explicit splits')
    if type(workers) is not int or workers < 1 or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('Workers and timeout must be positive')

    output.mkdir(parents=True, exist_ok=False)
    (output / 'logs').mkdir()
    config = read_json(config_path)
    from manipulation.grasp_planning import validate_config
    validate_config(config)
    write_json(output / 'approach.json', config)
    report = dict(status='running', cases=str(cases_path), cases_sha256=sha256(cases_path),
                  selected_ids=[case['id'] for case in selected], attempted=[],
                  approach_sha256=sha256(output / 'approach.json'),
                  source_sha256=sha256(Path(__file__)))
    write_json(output / 'results.json', report)

    def run(case):
        destination = output / 'collections' / case['id']
        command = [sys.executable, '-m', 'manipulation.collect_demos',
                   '--workspace', plan['workspace'], '--session', case['session'],
                   '--approach-config', str(output / 'approach.json'), '--output', str(destination)]
        record = dict(case, output=str(destination))
        record.update(run_job(command, output / 'logs' / f'{case["id"]}.log', timeout))
        try:
            record.update(verified_collection(destination))
            record['success'] = record['success'] and record['returncode'] == 0
        except (ValueError, OSError, KeyError) as error:
            record.update(success=False, integrity_error=str(error))
        return record

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(run, case): case for case in selected}
        for future in as_completed(pending):
            case = pending[future]
            try:
                result = future.result()
            except Exception as error:
                result = dict(case, success=False, error=f'{type(error).__name__}: {error}')
            report['attempted'].append(result)
            write_json(output / 'results.json', report)
            print(json.dumps({key: result.get(key) for key in ('id', 'split', 'success', 'elapsed_s')}), flush=True)

    report.update(status='completed', success_count=sum(row['success'] for row in report['attempted']))
    write_json(output / 'results.json', report)
    return report


def load_batch(batch):
    """Bind all attempts to the complete frozen selection before consuming data."""
    report = read_json(Path(batch) / 'results.json')
    if sha256(Path(report['cases'])) != report['cases_sha256']:
        raise ValueError('Frozen cases changed')
    plan = load_cases(Path(report['cases']))
    cases = {case['id']: case for case in plan['cases']}
    attempted = report['attempted']
    ids = [row['id'] for row in attempted]

    if (report['status'] != 'completed' or len(ids) != len(set(ids))
            or set(ids) != set(report['selected_ids']) or not set(ids) <= cases.keys()):
        raise ValueError('Batch is incomplete or has duplicate/unplanned attempts')

    for row in attempted:
        if any(row[key] != cases[row['id']][key] for key in ('split', 'session_sha256', 'session')):
            raise ValueError('Attempt differs from its frozen case')
        manifest = Path(row['output']) / 'manifest.json' if 'output' in row else None
        if manifest is not None and manifest.exists():
            if read_json(manifest)['session_sha256'] != row['session_sha256']:
                raise ValueError('Collected episode belongs to a different case')
    return plan, report


def assemble(batch, output, horizon=24):
    """Build the training index from rescored successes, retaining game splits."""
    _, report = load_batch(batch)
    output = Path(output).resolve()
    accepted, splits, outcomes = [], {}, []

    for row in sorted(report['attempted'], key=lambda row: row['id']):
        if row['split'] == 'test':
            continue  # Test demonstrations never enter this training collection.
        verdict = (verified_collection(Path(row['output']))
                   if 'output' in row and row.get('returncode') == 0 else dict(success=False))
        outcomes.append(dict(id=row['id'], split=row['split'], **verdict))
        if verdict['success']:
            accepted.append(Path(row['output']))
            splits[row['id']] = row['split']

    if not accepted:
        raise ValueError('No independently verified demonstrations; inspect batch results')

    merge_collections(accepted, output)
    index = build_index(output, output / 'goals.json', assignments=splits, horizon=horizon, max_gap_s=.01)
    write_json(output / 'index.json', index)
    write_json(output / 'splits.json', splits)
    summary = dict(batch=str(Path(batch).resolve()), batch_sha256=sha256(Path(batch) / 'results.json'),
                   source_sha256=sha256(Path(__file__)),
                   outcomes=outcomes, games_by_split=dict(Counter(splits.values())),
                   windows_by_split=dict(Counter(row['split'] for row in index['windows'])))
    summary['ready_for_validation_selected_training'] = all(summary['windows_by_split'].get(s) for s in ('train', 'validation'))
    write_json(output / 'assembly.json', summary)
    return summary


def evaluate(batch, checkpoint, output, split='validation', max_steps=18000, timeout=600,
             residual=None, wrist_feedback=None):
    """Run ACT without expert commands; report every selected case in the denominator.

    The saved expert episode supplies initialization/controller settings only.
    Cases lacking that initialization remain explicitly unevaluable, not removed
    from the benchmark. This is a simulation experiment, not a hardware gate.
    """
    plan, batch_report = load_batch(batch)
    if type(max_steps) is not int or max_steps < 1 or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('Positive step limit and finite positive timeout required')
    checkpoint, output = Path(checkpoint).resolve(), Path(output).resolve()
    checkpoint_hash = sha256(checkpoint)
    selected = [row for row in batch_report['attempted'] if row['split'] == split]
    if not selected:
        raise ValueError('No collected cases in requested evaluation split')

    # Reject direct game leakage using the checkpoint's training/selection index.
    import torch
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    training_hash = payload['training_provenance']['collection_sha256']
    selection_hash = payload['training_provenance']['index_sha256']
    # Group exclusion is checked against a caller-independent record saved by train.
    groups = payload['training_provenance'].get('split_groups')
    if groups is None or not payload['training_provenance'].get('split_lineage_complete'):
        raise ValueError('Retrain with recorded split_groups before batch evaluation')
    forbidden = set(groups.get('train', []))
    if split == 'test':
        forbidden.update(groups.get('validation', []))
    if any(row['id'] in forbidden for row in selected):
        raise ValueError('Evaluation games overlap training/checkpoint selection')

    output.mkdir(parents=True, exist_ok=False)
    report = dict(status='running', split=split, checkpoint_sha256=checkpoint_hash,
                  source_sha256=sha256(Path(__file__)),
                  residual_sha256=sha256(Path(residual) / 'residual.zip') if residual else None,
                  training_collection_sha256=training_hash, selection_index_sha256=selection_hash,
                  batch_sha256=sha256(Path(batch) / 'results.json'), cases=[])
    write_json(output / 'results.json', report)

    for row in selected:
        result = dict(id=row['id'], success=False)
        collection = Path(row.get('output', ''))
        episode = collection / 'episode_000.json'
        queries = list((collection / 'expert').glob('step*/query.json'))
        if not episode.is_file() or len(queries) != 1:
            result.update(status='unevaluable', reason='No unique recorded initialization/query')
        else:
            destination = output / row['id']
            command = [sys.executable, '-m', 'manipulation.rollout', '--workspace', plan['workspace'],
                       '--query', str(queries[0]), '--episode', str(episode),
                       '--checkpoint', str(checkpoint), '--output', str(destination),
                       '--max-steps', str(max_steps)]
            if residual:
                command.extend(['--residual', str(Path(residual).resolve())])
            if wrist_feedback:
                command.extend(['--wrist-feedback', str(Path(wrist_feedback).resolve())])
            result.update(run_job(command, output / f'{row["id"]}.log', timeout))
            result['status'] = 'executed'
            if (destination / 'report.json').exists():
                physical = read_json(destination / 'report.json')
                result.update(physical=physical, success=(result['returncode'] == 0
                              and physical.get('complete_transfer_success') is True))
            if (destination / 'manifest.json').exists() and (destination / 'physical.json.gz').exists():
                result.update(rollout_manifest=str(destination / 'manifest.json'),
                              rollout_manifest_sha256=sha256(destination / 'manifest.json'),
                              physical_sha256=sha256(destination / 'physical.json.gz'))
        report['cases'].append(result)
        write_json(output / 'results.json', report)
        print(json.dumps(dict(id=row['id'], status=result['status'], success=result['success'])), flush=True)

    report.update(status='completed', successes=sum(row['success'] for row in report['cases']),
                  total_cases=len(selected), unevaluable=sum(row['status'] == 'unevaluable' for row in report['cases']))
    write_json(output / 'results.json', report)
    return report


def select_checkpoint(batch, checkpoints, output, max_steps=18000, timeout=600, wrist_feedback=None):
    """Select a development checkpoint by complete autonomous validation transfers.

    Test games are never selection data. Every planned validation case remains
    in the denominator, including missing initializations. A zero-success search
    selects nothing. This is not the independent residual or hardware gate.
    """

    checkpoints = [Path(path).resolve() for path in checkpoints]
    hashes = [sha256(path) for path in checkpoints]

    if not checkpoints or len(set(hashes)) != len(hashes):
        raise ValueError('Provide distinct candidate checkpoints')

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(status='running', split='validation', candidates=[], selected_checkpoint=None,
                  ranking='complete successes descending, contacts ascending, inconclusive ascending',
                  scope='Development selection only; no hardware or residual-training approval')
    conditions = {}
    case_ids = None

    try:
        for number, (checkpoint, checkpoint_hash) in enumerate(zip(checkpoints, hashes)):
            destination = output / f'candidate_{number:02d}'
            result = evaluate(batch, checkpoint, destination, split='validation',
                              max_steps=max_steps, timeout=timeout, wrist_feedback=wrist_feedback)
            ids = [row['id'] for row in result['cases']]

            if result['status'] != 'completed' or not ids or len(set(ids)) != len(ids):
                raise ValueError('Selection requires complete results with unique cases')

            if case_ids is not None and set(ids) != case_ids:
                raise ValueError('Candidate validation cases differ')

            case_ids = set(ids)
            candidate = dict(checkpoint=str(checkpoint), checkpoint_sha256=checkpoint_hash,
                             results=str(destination / 'results.json'),
                             results_sha256=sha256(destination / 'results.json'),
                             successes=0, contacts=0, inconclusive=0, total=len(ids))

            for row in result['cases']:
                if row.get('status') != 'executed' or 'rollout_manifest' not in row:
                    candidate['inconclusive'] += 1
                    continue

                manifest, score = rescore_rollout(row)
                identity = {key: manifest[key] for key in (
                    'episode_sha256', 'query_sha256', 'materialization_sha256', 'criteria',
                    'max_steps', 'wrist_feedback_config', 'wrist_camera_model', 'source_sha256')}

                if manifest['checkpoint_sha256'] != checkpoint_hash or manifest['mode'] != 'learned_policy':
                    raise ValueError('Evidence is not autonomous execution of this checkpoint')

                if row['id'] in conditions and conditions[row['id']] != identity:
                    raise ValueError('Candidate initial conditions or scoring changed')

                conditions[row['id']] = identity
                candidate['successes'] += int(row.get('returncode') == 0
                                              and score.get('complete_transfer_success') is True)
                candidate['contacts'] += int(score.get('checks', {}).get('no_prohibited_contact') is False)
                candidate['inconclusive'] += int(row.get('returncode') != 0
                                                or score['physical_result'] != 'evaluated')

            report['candidates'].append(candidate)
            write_json(output / 'selection.json', report)

        winner = max(report['candidates'], key=lambda row: (row['successes'], -row['contacts'], -row['inconclusive']))

        if winner['successes']:
            report['selected_checkpoint'] = winner['checkpoint']
            report['selected_checkpoint_sha256'] = winner['checkpoint_sha256']

        report.update(status='completed', reason=('positive_validation_result' if winner['successes']
                                                 else 'no_candidate_completed_a_transfer'))
        return report
    except BaseException as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}', selected_checkpoint=None)
        raise
    finally:
        write_json(output / 'selection.json', report)


def main():
    """Expose small explicit stages so failed experiments can be inspected."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    collect_parser = commands.add_parser('collect')
    collect_parser.add_argument('--cases', type=Path, required=True)
    collect_parser.add_argument('--output', type=Path, required=True)
    collect_parser.add_argument('--splits', nargs='+', choices=['train', 'validation', 'test'], default=['train', 'validation'])
    collect_parser.add_argument('--approach-config', type=Path, default=DEFAULT_APPROACH)
    collect_parser.add_argument('--workers', type=int, default=2)
    collect_parser.add_argument('--timeout', type=float, default=600)
    assemble_parser = commands.add_parser('assemble')
    assemble_parser.add_argument('--batch', type=Path, required=True)
    assemble_parser.add_argument('--output', type=Path, required=True)
    assemble_parser.add_argument('--horizon', type=int, default=24)
    eval_parser = commands.add_parser('evaluate')
    eval_parser.add_argument('--batch', type=Path, required=True)
    eval_parser.add_argument('--checkpoint', type=Path, required=True)
    eval_parser.add_argument('--output', type=Path, required=True)
    eval_parser.add_argument('--split', choices=['validation', 'test'], default='validation')
    eval_parser.add_argument('--max-steps', type=int, default=18000)
    eval_parser.add_argument('--timeout', type=float, default=600)
    eval_parser.add_argument('--residual', type=Path)
    eval_parser.add_argument('--wrist-feedback', type=Path)
    select_parser = commands.add_parser('select')
    select_parser.add_argument('--batch', type=Path, required=True)
    select_parser.add_argument('--checkpoints', type=Path, nargs='+', required=True)
    select_parser.add_argument('--output', type=Path, required=True)
    select_parser.add_argument('--max-steps', type=int, default=18000)
    select_parser.add_argument('--timeout', type=float, default=600)
    select_parser.add_argument('--wrist-feedback', type=Path)
    compare_parser = commands.add_parser('compare')
    compare_parser.add_argument('--baseline', type=Path, required=True)
    compare_parser.add_argument('--candidate', type=Path, required=True)
    compare_parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    if args.command == 'collect':
        collect(args.cases, args.output, args.splits, args.approach_config, args.workers, args.timeout)
    elif args.command == 'assemble':
        result = assemble(args.batch, args.output, args.horizon)
        print(json.dumps({key: value for key, value in result.items() if key != 'outcomes'}, indent=2))
    elif args.command == 'evaluate':
        evaluate(args.batch, args.checkpoint, args.output, args.split, args.max_steps, args.timeout,
                 args.residual, args.wrist_feedback)
    elif args.command == 'select':
        result = select_checkpoint(args.batch, args.checkpoints, args.output, args.max_steps,
                                   args.timeout, args.wrist_feedback)
        print(json.dumps(result, indent=2))
    else:
        result = compare(args.baseline, args.candidate, args.output)
        print(json.dumps({key: value for key, value in result.items() if key != 'cases'}, indent=2))


if __name__ == '__main__':
    main()
