"""Session 3 local supervised contact trial or registered device-free replay."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from manipulation.controller.pick_and_place import BENCH, SESSION, move_trial, run_trial, write_transfer_sheet
from manipulation.controller.piece_act import RELEASE_MODE
from robot_calibration.records import read_json, write_json

CAMERA_BENCH = BENCH | dict(fixed_camera='http://127.0.0.1:8765/arm-frame/1.jpg',
                            wrist_camera='http://127.0.0.1:8765/arm-frame/0.jpg')
SYMBOLS = dict(rook='R', queen='Q', bishop='B', king='K', pawn='P')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('pickup', 'transfer', 'record-demo'))
    parser.add_argument('piece', choices=RELEASE_MODE)
    parser.add_argument('source')
    parser.add_argument('destination')
    parser.add_argument('--yaw-deg', type=float, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--replay-from', type=Path)
    args = parser.parse_args(argv)
    if args.replay_from and args.mode == 'record-demo':
        parser.error('Manual demonstration recording requires the local arm')
    if not args.replay_from and not (sys.stdin.isatty() and sys.stdout.isatty()):
        parser.error('Physical bench runs require a local operator terminal')
    trial = move_trial(args.source,args.destination,{args.source: SYMBOLS[args.piece]},args.yaw_deg,(0,0))
    if args.mode == 'pickup':
        trial['bench_pickup_only'] = True
    folder = args.output
    if folder is None:
        folder = Path(tempfile.mkdtemp(prefix=f'session3-{args.piece}-{args.mode}-', dir='runs/robot-calibration'))
    else:
        folder.mkdir(parents=True, exist_ok=False)
    print(f'Session 3 {args.mode} for a single centered {args.piece} on {args.source}. Evidence in {folder}', flush=True)
    session = folder/'session.json'
    write_json(session, read_json(SESSION) | {'supervised_piece_act': True})
    recording = folder/'recording'
    attempt = dict(mode=args.mode, trial=trial, replay=bool(args.replay_from), release_mode=RELEASE_MODE[args.piece],
                   pickup_outcome='unverified', release_outcome='not attempted' if args.mode == 'pickup' else 'unverified')
    try:
        if args.mode == 'record-demo':
            sheet = folder/'trial.csv'
            write_transfer_sheet(sheet,trial)
            command = ['scripts/jog-arm','--backend','lerobot','--record-transfer-trial',str(sheet),'1',
                       '--session',str(SESSION),'--output',str(recording)]
            for key, value in CAMERA_BENCH.items():
                command += ['--'+key.replace('_','-'), str(value)]
            code = subprocess.run(command).returncode
            attempt['operator_outcome'] = 'manual demonstration; requires video review'
        else:
            code = run_trial(trial, output=recording, replay_from=args.replay_from, session=session,
                             **({} if args.replay_from else CAMERA_BENCH))
            attempt['operator_outcome'] = 'offline route only' if args.replay_from else 'unverified'
        attempt['exit_code'] = code
        return code
    except (OSError, ValueError, RuntimeError) as exc:
        attempt['first_failure'] = str(exc)
        attempt['operator_outcome'] = 'unverified'
        attempt['exit_code'] = 4
        print(exc,file=sys.stderr)
        return 4
    finally:
        trace = recording/'samples.jsonl'
        if trace.is_file():
            with trace.open() as stream:
                for line in stream:
                    row = json.loads(line)
                    if row['event'] == 'supervised_transfer_stage' and row.get('stage') == 'attempt_failed':
                        attempt['operator_outcome'] = 'failed manual demonstration'
                        attempt.setdefault('first_failure', row.get('expected_stage'))
                    if row['event'] in ('automatic_check_failed', 'automatic_fault', 'automatic_stopped'):
                        attempt.setdefault('first_failure', f"{row['phase']}: {row['reason']}")
                    if row['event'] == 'supervised_piece_contact':
                        if row.get('first_failure'):
                            attempt.setdefault('first_failure', row['first_failure'])
                        if row['outcome'] == 'operator verified visible retention':
                            attempt['pickup_outcome'] = 'supervised ACT pickup verified'
                        if row['outcome'] in ('operator verified ACT release', 'operator verified assisted release'):
                            attempt['release_outcome'] = row['outcome']
                        if 'operator' in row['outcome'] or 'recovery' in row['outcome']:
                            attempt['operator_outcome'] = row['outcome']
        if args.replay_from:
            attempt['operator_outcome'] = 'offline route only'
        if attempt.get('exit_code') and not attempt.get('first_failure'):
            attempt['first_failure'] = f"Runner exited with status {attempt['exit_code']} before a phase outcome"
        write_json(folder/'attempt.json',attempt)


if __name__ == '__main__':
    raise SystemExit(main())
