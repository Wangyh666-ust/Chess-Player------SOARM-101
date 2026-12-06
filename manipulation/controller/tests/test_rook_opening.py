from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from manipulation.controller import supervised_transfer as transfer
from robot_calibration.records import JOINTS


class RookOpening(TestCase):
    def exercise(self, start, lag, phase, frozen=False):
        low, high = 2186, 2194
        sign = -1 if start > high else 1
        endpoint = low if sign < 0 else high
        measured = dict.fromkeys(JOINTS, 0) | {'gripper': start}
        held = measured.copy()
        ticks = list(range(start + 2*sign, endpoint, 2*sign)) + [endpoint]
        plan = dict(phase=phase, start=measured.copy(), opening_window=[low, high],
                    goals=[held | {'gripper': n} for n in ticks], transit_clearance_rows=[[] for _ in range(len(ticks)+1)])
        writes = []
        controller = SimpleNamespace(raw=dict, goal=held)

        def send(_, target, actual):
            self.assertEqual(actual, measured)
            self.assertLessEqual(abs(target['gripper'] - held['gripper']), 2)
            self.assertTrue(all(target[j] == held[j] for j in JOINTS[:-1]))
            writes.append(target['gripper'])
            held.update(target)
            if not frozen:
                measured['gripper'] = start + sign * max(0, sign*(held['gripper']-start) - lag)

        with patch.object(transfer, 'send_raw', side_effect=send):
            actual, _ = transfer.transit_steps(controller, plan, measured.copy(), lambda: (measured.copy(), None))
        return writes, actual['gripper']

    def test_release_advances_until_measured_threshold_with_lag(self):
        for lag in (0, 4):
            writes, end = self.exercise(2088, lag, 'open')
            self.assertEqual(end, 2186)
            self.assertEqual(max(writes), 2186+lag)

    def test_oversized_start_narrows_before_travel(self):
        writes, end = self.exercise(2270, 4, 'size-jaw')
        self.assertEqual(sorted(writes, reverse=True), writes)
        self.assertTrue(2186 <= end <= 2194)

    def test_stalled_opening_cannot_authorize_travel(self):
        with self.assertRaisesRegex(transfer.JoggerHandoff, 'tracking range'):
            self.exercise(2185, 0, 'size-jaw', frozen=True)
