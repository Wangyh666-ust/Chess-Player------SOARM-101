"""Replay the supervisor's additional whole-transfer simulation from nominal screen artifacts."""
import argparse
import json
from pathlib import Path

from manipulation.controller.trial1_clearance import screen_registered_setup
from manipulation.controller.pick_and_place import SESSION
from robot_calibration.records import JOINTS, read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('game', type=Path, help='Output directory of queen_sacrifice --replay-from')
    args = parser.parse_args()
    line = read_json(args.game / 'line.json')
    capture = Path(line['capture'])
    pose = read_json(capture / 'pose.json')
    if pose['torque'] != dict.fromkeys(JOINTS, 0):
        parser.error('Archived screen requires all six encoders with torque off')
    hardware = read_json(SESSION)['hardware']
    blocked = False
    for row in line['transfers']:
        (directory,) = args.game.glob('turn-???-' + row['move'])
        request = read_json(directory / 'approach' / 'request.json')
        trial = request['trial'] | dict(order=int(directory.name[5:8]))
        snapshot = dict(hardware=hardware, profile=request['profile'], limits=request['limits'], final_raw=pose['final'])
        output = directory / 'supervised-screen'
        result = screen_registered_setup(trial, capture, output, snapshot)
        result['evidence'] = 'Archived torque-off start with PGN-derived occupants, offline simulation'
        (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        print(row['move'], result['outcome'], result['reason'], flush=True)
        blocked |= not result['simulation_passed']
    return int(blocked)


if __name__ == '__main__':
    raise SystemExit(main())
