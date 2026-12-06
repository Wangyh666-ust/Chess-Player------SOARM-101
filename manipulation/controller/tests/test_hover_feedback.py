import unittest

from manipulation.controller.d4_hover import feedback_goal
from robot_calibration.records import JOINTS


class HoverFeedbackTest(unittest.TestCase):
    def test_corrects_recorded_seven_tick_shortfall_and_retains_hold_bias(self):
        actual = dict(zip(JOINTS, (2201, 1763, 2402, 2849, 2026, 2102)))
        desired = dict(actual, elbow_flex=2395)
        goal = dict(desired)
        for _ in range(7):
            previous = goal
            goal = feedback_goal(desired, actual, previous)
            self.assertEqual(goal['elbow_flex'], previous['elbow_flex'] - 1)
            # Exercise a servo that settles seven ticks above the written goal.
            actual['elbow_flex'] = goal['elbow_flex'] + 7
        self.assertEqual(actual, desired)
        self.assertEqual(goal['elbow_flex'], 2388)
        self.assertEqual(feedback_goal(desired, actual, goal), goal)
        actual['elbow_flex'] -= 1
        self.assertEqual(feedback_goal(desired, actual, goal)['elbow_flex'], 2389)

    def test_stalled_encoder_cannot_accumulate_goals_beyond_tracking_window(self):
        actual = dict.fromkeys(JOINTS, 2402)
        desired = dict(actual, elbow_flex=2395, wrist_roll=2400, gripper=2400)
        goal = dict(actual)
        for _ in range(25):
            goal = feedback_goal(desired, actual, goal)
        self.assertEqual(goal, dict(actual, elbow_flex=2394))

    def test_raise_only_continues_from_recorded_stall(self):
        actual = dict.fromkeys(JOINTS, 2403)
        latched = dict(actual, elbow_flex=2395)
        desired = dict(actual, elbow_flex=2402)
        self.assertEqual(feedback_goal(desired, actual, latched,
                                       elbow_tracking_ticks=26)['elbow_flex'], 2394)
        for _ in range(40):
            latched = feedback_goal(desired, actual, latched, elbow_tracking_ticks=26)
        self.assertEqual(latched['elbow_flex'], 2377)

    def test_d4_inspection_retains_pan_command_while_correcting_loaded_elbow(self):
        actual = dict.fromkeys(JOINTS, 2403)
        desired = dict(actual, shoulder_pan=2101, elbow_flex=2402)
        held = dict(actual, shoulder_pan=2104, elbow_flex=2395)
        for pan in (2099, 2103):
            actual['shoulder_pan'] = pan
            result = feedback_goal(desired, actual, held, elbow_tracking_ticks=26, hold_pan=True)
            self.assertEqual(result['shoulder_pan'], 2104)
            self.assertEqual(result['elbow_flex'], 2394)
