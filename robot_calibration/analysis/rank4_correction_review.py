"""Build the Experiment 4 annotation ledger from manual-recorder logs."""
import argparse
import json
from pathlib import Path

from robot_calibration.collection.rank4_corrections import SPLITS, schedule


def build(split, recordings):
    rows = schedule(split)
    by_id = {row['trial_id']: row for row in rows}
    original = {row['trial_id']: row for row in schedule(split, legacy_train_yaw=True)}
    for row in rows:
        row['attempts'] = []
    for directory in recordings:
        metadata = json.loads((directory / 'metadata.json').read_text())
        recorded = metadata['rank4_correction_schedule']
        if not recorded or recorded[0]['split'] != split:
            raise ValueError(f'Session split mismatch in {directory}')
        if not (directory / 'registration.json').is_file():
            raise ValueError(f'Missing registration in {directory}')
        setups = {row['trial_id']: row for row in recorded}
        attempts = {}
        with (directory / 'samples.jsonl').open() as trace:
            for line in trace:
                event = json.loads(line)
                if event['event'] != 'rank4_correction':
                    continue
                row = by_id[event['trial_id']]
                setup = setups.get(row['trial_id'])
                current = {k: v for k, v in row.items() if k != 'attempts'}
                if (setup not in (current, original[row['trial_id']])
                        or any(key not in event or event[key] != val for key, val in setup.items())):
                    raise ValueError(f'Unexpected trial setup for {row["trial_id"]} in {directory}')
                stages = attempts.setdefault(row['trial_id'], {})
                stage = event['stage']
                if stage in stages:
                    raise ValueError(f'Duplicate {stage} in {directory} for {row["trial_id"]}')
                stages[stage] = {key: event[key] for key in ('time_monotonic', 'expected_stage',
                                 'frames', 'ticks', 'feedback_monotonic', 'operator_start_yaw_deg') if key in event}
        for trial_id, stages in attempts.items():
            by_id[trial_id]['attempts'].append(dict(recording=str(directory.resolve()), recorded_setup=setups[trial_id], markers=stages,
                before_xy_mm=None, before_uncertainty_mm=None, after_xy_mm=None, after_uncertainty_mm=None,
                settled_base_xy_error_mm=None, physical_outcome=None, evidence_frames=None,
                actual_knight_yaw_deg=None, alignment_actions_review=None, reviewer=None, notes=None))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=SPLITS)
    parser.add_argument('recordings', nargs='*', type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.split, args.recordings), indent=2))
