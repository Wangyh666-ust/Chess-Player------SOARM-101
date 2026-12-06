import unittest

from manipulation.rank4_transfer import TrialStop, placement_shoulder_step


class PlacementShoulderStepTest(unittest.TestCase):
    def test_each_upward_correction_is_limited_to_two_ticks(self):
        self.assertEqual(placement_shoulder_step(-1, 100, 100), -1)
        self.assertEqual(placement_shoulder_step(-2, 100, 100), -2)
        self.assertEqual(placement_shoulder_step(-1, 98, 100), -1)
        with self.assertRaisesRegex(TrialStop, 'more than two upward'):
            placement_shoulder_step(-3, 105, 100)

    def test_descent_limit_still_applies(self):
        self.assertEqual(placement_shoulder_step(6, 112, 100), 1)
        self.assertEqual(placement_shoulder_step(-1, 113, 100), -1)
        with self.assertRaisesRegex(TrialStop, 'descent limit'):
            placement_shoulder_step(0, 113, 100)
