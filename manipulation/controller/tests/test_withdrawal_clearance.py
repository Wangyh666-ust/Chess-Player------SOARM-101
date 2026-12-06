"""Reproduce the first shoulder tap after the i2gcbz77 release."""
import unittest
from pathlib import Path

from manipulation.controller import supervised_transfer as transfer
from robot_calibration.records import JOINTS, read_json


class WithdrawalClearance(unittest.TestCase):
    def test_release_with_residual_motor_lag(self):
        archive = Path('runs/robot-calibration/session1-reference-bench-i2gcbz77/'
                       'turn-001-d4b5/withdraw/request.json')
        if not archive.is_file():
            self.skipTest('Recorded withdrawal request unavailable')
        try:
            from manipulation.controller.supervised_transfer_plan import plan
        except ModuleNotFoundError as exc:
            if exc.name != 'pybullet':
                raise
            self.skipTest('Withdrawal geometry requires PyBullet')

        request = read_json(archive)
        actual, held = request['start'], request['held']
        joint = 'shoulder_lift'
        request = request | {'phase': 'withdraw-clearance'}
        for step in (-1, -2):
            with self.subTest(step=step):
                target = held | {joint: held[joint] + step}
                poses = transfer.withdrawal_span(actual, held, target, transfer.tap_response_edge(actual, joint, step))
                low, high = ({j: bound(p[j] for p in poses) for j in JOINTS} for bound in (min, max))
                region = plan(request | {'start': actual, 'span': [low, high]})['region']
                self.assertIsNotNone(region)
                self.assertTrue(transfer.descent_box_covers(*region, *poses))
            actual = actual | {joint: actual[joint] + step}
            held = target

        toward_knight = actual | {'shoulder_pan': actual['shoulder_pan'] - 18}
        self.assertIsNone(plan(request | {'start': actual, 'span': [toward_knight, actual]})['region'])
