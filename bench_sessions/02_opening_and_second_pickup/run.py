"""Session 2 archive replay, passive screen, and local operator bench entry points."""
import argparse
import json
from pathlib import Path
import sys
import time

import chess

from gameplay import chess_game as game
from manipulation.controller import pick_and_place as transfer
from robot_calibration.records import JOINTS, read_json, write_json

from .fixture import LINE, edge_mm, phase_evidence, position_before, read_survey, screen, surveyed_trial, version


class BenchGame(game.Game):
    """Use the ordinary observation/hold/commit loop with the two specified White moves."""
    def __init__(self, observe, survey, output):
        self.opening = survey
        self.line = (LINE[0], LINE[2]) if survey['move'] == LINE[0] else ('b1c3',)
        def remember(cancel=None):
            self.last_snapshot = observe(cancel)
            return self.last_snapshot
        super().__init__(remember, self.select_move, output)

    def select_move(self, board, candidates):
        if self.turn_count == 1 and board.fen() != position_before('f3d4').fen():
            raise ValueError('Expected the observed human reply e7e5; ending this trial')
        return chess.Move.from_uci(self.line[self.turn_count])

    def wait_for_black(self, cancel=None):
        if self.turn_count < len(self.line):
            super().wait_for_black(cancel)

    def choose(self, cancel=None):
        if self.turn_count == len(self.line):
            return None
        selected, position = super().choose(cancel)
        write_json(self.output / f'before-{self.turn_count}.json', self.last_snapshot)
        survey = self.opening
        if self.turn_count == 2:
            path = self.output / 'landing.json'
            if path.exists():
                raise ValueError(f'Landing survey already present before the invitation: {path}')
            print(f'Leave the knight untouched. Publish the fresh f3d4 survey at {path}. '
                  'Feedback continues at the observation pose. S stops.', flush=True)
            while not path.exists():
                if cancel.wait(.1):
                    raise InterruptedError('Stopped while awaiting the landing survey')
            survey = read_survey(path)
        if selected['notation'] != survey['move']:
            raise ValueError('The survey does not match the observed turn')
        write_json(self.output / f'survey-{self.turn_count}.json', survey)
        return surveyed_trial(self.board, survey), position


def observed_board(snapshot, move, after_reply):
    board = position_before(move, after_reply=after_reply)
    return game.initial_board(game.piece_map(snapshot), board.fen())


def bench(args, survey):
    if not sys.stdin.isatty():
        raise ValueError('Execute from the local operator terminal')
    if survey['move'] == 'f3d4' or survey['move'] == 'g1f3' and survey['posture'] == 'normal':
        raise ValueError('Use capture/screen for the centered control; f3d4 follows the live g1 withdrawal')
    if survey['move'] not in ('g1f3', 'b1c3'):
        raise ValueError('Choose the staged opening or the separate b1 comparator')
    args.output.mkdir(parents=True, exist_ok=False)
    version(args.output)
    read_board = game.live_observer(args.vision_url)
    def observe(cancel=None):
        snapshot = read_board(cancel)
        with (args.output / 'observations.jsonl').open('a') as log:
            print(json.dumps(dict(time_monotonic=time.monotonic(), snapshot=snapshot)), file=log)
        return snapshot

    session = BenchGame(observe, survey, args.output)
    reason = None
    status = 2
    try:
        board = position_before(survey['move'], after_reply=args.after_reply)
        trial, _ = session.first(board.fen())
        session.record_choice(trial)
        devices = {key: getattr(args, key) for key in transfer.BENCH}
        status = transfer.run_trial(trial, output=session.turn_dir(), replay_from=None,
                                    session=args.session, game=session, **devices)
        return status
    except (ValueError, RuntimeError, OSError) as exc:
        reason = str(exc)
        raise
    finally:
        # A TaskCheck at the second preflight may enter the normal jogger and
        # return a code. Keep the controller's original reason in that case too.
        turns = []
        for directory in sorted(args.output.glob('turn-*-*')):
            preflight = directory / 'preflight'
            phases = phase_evidence(preflight)
            turn = dict(directory=str(directory), preflight=phases)
            reg = preflight / 'registration.json'
            if reg.is_file():
                samples = read_json(reg)['observations']
                turn.update(rank1_edge_mm=edge_mm(samples), fixed_frames=[s['frame'] for s in samples])
            if phases:
                request = read_json(next(iter(phases.values()))['request'])
                turn.update(measured_start=request['start'], trial=request['trial'])
            turns.append(turn)
        events = []
        withdrawals = []
        observation_holds = []
        for path in args.output.glob('turn-*/samples.jsonl'):
            with path.open() as stream:
                for line in stream:
                    row = json.loads(line)
                    if row['event'] in ('automatic_fault', 'automatic_stopped', 'automatic_jogger_handoff',
                                        'automatic_check_failed'):
                        events.append(dict(log=str(path), **row))
                    if row['event'] == 'automatic_phase_complete' and row['phase'] == 'withdraw':
                        withdrawals.append(dict(log=str(path), **row))
                    if row['event'] == 'automatic_phase_complete' and row['phase'] == 'observe-end':
                        observation_holds.append(dict(log=str(path), **row))
        if not reason and status and events:
            reason = events[0].get('reason')
        if turns and (reason or status) and turns[-1]['preflight']:
            # Before a preflight passes there is no dispatch for that turn. A
            # later execution failure instead has its own phase in samples.jsonl.
            final = turns[-1]
            if not (Path(final['directory']) / 'approach/request.json').exists():
                last = list(final['preflight'].values())[-1]
                if (not last.get('plan') or 'grasp range' in (reason or str(events))):
                    final['first_rejected_phase'] = last['phase']
                    final['phase_start'] = last['start']
        write_json(args.output / 'result.json', dict(controller_exit=status, reason=reason,
                   controller_events=events, measured_withdrawals=withdrawals, observation_holds=observation_holds, turns=turns))


def capture(args):
    from manipulation.controller.transfer_preflight import capture as passive_capture
    if read_json(args.session)['hardware']['registers']['Torque_Enable'] != dict.fromkeys(JOINTS, 0):
        raise ValueError('The passive reference session must have all six torque bits off')
    read_board = game.live_observer(args.vision_url)
    args.output.mkdir(parents=True, exist_ok=False)
    version(args.output)
    first = read_board()
    write_json(args.output / 'before.json', first)
    observed_board(first, args.move, args.after_reply)
    folder = args.output / 'capture'
    passive_capture(argparse.Namespace(**(vars(args) | {'output': folder})), square=args.move[:2])
    snapshot = read_board()
    write_json(args.output / 'snapshot.json', snapshot)
    observed_board(snapshot, args.move, args.after_reply)
    print(f"Registered playing edge: {edge_mm(read_json(folder / 'registration.json')['observations']):.1f} mm")


def screen_saved(args, survey):
    move = survey['move']
    snapshot = read_json(args.snapshot)
    board = observed_board(snapshot, move, args.after_reply)
    reg = read_json(args.capture / 'registration.json')['observations']
    held = args.capture / 'observe-start/request.json'
    if not held.exists():  # Earlier sessions started directly with approach.
        held = args.capture / 'approach/request.json'
    passive = args.capture / 'passive-snapshot.json'
    hold = False
    if held.exists() and not (args.capture / 'pose.json').exists():
        request = read_json(held)
        if (request['registration'] != reg or request['trial']['notation'] != 'f3d4'
                or args.capture.parent.name != 'turn-002-f3d4' or request['phase'] != held.parent.name
                or board.fen() != position_before('f3d4').fen()):
            raise ValueError('Expected the measured second-turn preflight after g1f3 and e7e5')
        pose, source, hold = {'final': request['start']}, held, True
    elif passive.exists():
        record = read_json(passive)
        if record['hardware'] != read_json(args.session)['hardware']:
            raise ValueError('Passive hardware differs from the reviewed session')
        pose = dict(final=record['final_raw'], torque=record['hardware']['registers']['Torque_Enable'])
        source = passive
    else:
        source = args.capture / 'pose.json'
        pose = read_json(source)
    if move == 'f3d4' and not hold:
        raise ValueError('f3d4 requires the measured second-turn hold from the same powered session')
    report = screen(args.output, board, survey, pose, reg, provenance=str(source), session=args.session, hold=hold)
    write_json(args.output / 'snapshot.json', snapshot)
    version(args.output)
    return 0 if report['status'] == 'screened through withdrawal' else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    for name in ('archive', 'screen', 'capture', 'bench'):
        sub = subs.add_parser(name)
        sub.add_argument('--output', type=Path, required=True, help='Fresh run directory')
        if name == 'archive':
            continue
        sub.add_argument('--session', type=Path, default=transfer.SESSION)
        if name == 'capture':
            sub.add_argument('--move', choices=('g1f3', 'b1c3'), required=True)
        else:
            sub.add_argument('--survey', type=Path, required=True)
        sub.add_argument('--after-reply', action='store_true', help='Screen b1 on the board after Nf3 e5')
        if name == 'screen':
            sub.add_argument('--capture', type=Path, required=True)
            sub.add_argument('--snapshot', type=Path, required=True)
        else:
            sub.add_argument('--vision-url', default='http://127.0.0.1:8765')
            sub.add_argument('--port', default=transfer.BENCH['port'])
            sub.add_argument('--robot-id', default=transfer.BENCH['robot_id'])
            if name == 'bench':
                sub.add_argument('--execute', action='store_true', required=True,
                                 help='Local operator confirms this setup, supported arm, clear path and accessible power-off')
                sub.add_argument('--angetube-camera', default=transfer.BENCH['angetube_camera'])
    args = parser.parse_args(argv)
    try:
        if args.command == 'archive':
            from .archive import replay
            return replay(args.output)
        survey = read_survey(args.survey) if args.command != 'capture' else None
        if args.after_reply and (survey['move'] if survey else args.move) != 'b1c3':
            raise ValueError('--after-reply applies to the separate b1c3 comparison')
        if args.command == 'screen':
            return screen_saved(args, survey)
        url = args.vision_url.rstrip('/')
        args.wrist_camera, args.fixed_camera = (url + f'/arm-frame/{i}.jpg' for i in (0, 1))
        if args.command == 'bench':
            return bench(args, survey)
        capture(args)
        return 0
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f'Session 2 stopped: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
