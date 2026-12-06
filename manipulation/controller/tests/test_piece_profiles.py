"""Verify the runtime profiles against the reviewed pickup and pre-open markers."""
import json
from math import degrees
from statistics import median, median_low
import unittest

from manipulation.controller.pick_and_place import move_trial
from manipulation.piece_profiles import CONFIGS, ROUND_TRIP_PIECES, round_trip_profile
from robot_calibration.records import read_json


class PieceProfiles(unittest.TestCase):
    def test_round_trip_replay_preserves_piece_and_scene(self):
        for symbol, kind in zip('PRBQK', ROUND_TRIP_PIECES, strict=True):
            board = {'e4': symbol, 'b8': 'n'}
            trial = move_trial('e4', 'f4', board, 90, (1., 0.), replay=True)
            self.assertEqual((trial['piece'], trial['neighbors'], trial['yaw_deg']), (kind, [['b8', 'knight']], 90))
            self.assertFalse(trial['square_transfer'])  # Use the general supervised phase planner.
            self.assertEqual(move_trial('e4', 'f4', board, 90, (1., 0.)), trial)

    def test_profiles_match_all_twenty_reviewed_legs(self):
        root = CONFIGS.parents[1]
        source = root / round_trip_profile('pawn')['source']
        if not source.exists():
            self.skipTest('local round-trip recordings required')
        from manipulation.calibration import arm_ticks_to_degrees, arm_to_model
        from robot_calibration.collection.start_registration import Robot, URDF, transfer_start_setup

        legs = read_json(source)['legs']
        registration = read_json(source.parent / 'registration.json')['observations']
        arm_profile = read_json(source.parent / 'metadata.json')['profile']
        calibration = arm_profile['hardware']['last_observed_calibration']
        robot = Robot(str(URDF))
        with (source.parent / 'samples.jsonl').open() as stream:
            feedback = {r['time_monotonic']: r['registers'] for r in map(json.loads, stream) if r['event'] == 'feedback'}
        self.assertEqual(len(legs), 20)
        for kind in ROUND_TRIP_PIECES:
            profile = round_trip_profile(kind)
            group = [leg for leg in legs if leg['piece'] == kind]
            self.assertEqual(len(group), 4)
            self.assertEqual(profile['trials'], sorted({leg['trial'] for leg in group}))
            rolls = {}
            for stage, section, height_key in [('pickup_ready', 'pickup', 'fixed_tip_height_mm'),
                                               ('release_height', 'place', 'pre_open_fixed_tip_height_mm')]:
                heights = []
                pitches = []
                for leg in group:
                    marker = next(m for m in leg['markers'] if m['stage'] == stage)
                    ticks = marker['ticks']
                    pose = transfer_start_setup(leg, registration, arm_profile, calibration, ticks, robot=robot)
                    heights.append(pose['tip_board_mm'][2])
                    joints = arm_to_model(arm_profile, arm_ticks_to_degrees(calibration, ticks))
                    pitches.append(degrees(sum(joints[1:4])))
                    if stage == 'pickup_ready':
                        rolls.setdefault(leg['source'], []).append(ticks['wrist_roll'])
                self.assertAlmostEqual(profile[section][height_key], median(heights), delta=.00051)
                if stage == 'pickup_ready':
                    self.assertAlmostEqual(profile[section]['pitch_deg'], median(pitches), delta=.00051)
                    self.assertEqual(profile[section]['wrist_roll_ticks_by_source'],
                                     {square: median_low(ticks) for square, ticks in rolls.items()})
            for stage, section in [('pickup_ready', 'pickup'), ('released_upright', 'place'), ('lift_clear', 'pickup')]:
                readings, goals = [], []
                for leg in group:
                    marker = next(m for m in leg['markers'] if m['stage'] == stage)
                    registers = feedback[marker['feedback_monotonic']]
                    self.assertEqual(marker['ticks'], registers['Present_Position'])
                    readings.append(marker['ticks']['gripper'])
                    goals.append(registers['Goal_Position']['gripper'])
                if stage == 'lift_clear':
                    self.assertEqual(profile[section]['closing_goal_ticks'], max(goals))
                    loaded = [raw for raw, goal in zip(readings, goals, strict=True) if goal == max(goals)]
                    self.assertEqual(profile[section]['loaded_encoder_ticks'], median_low(loaded))
                else:
                    self.assertEqual(profile[section]['opening_window_ticks'], [min(readings + goals), max(readings + goals)])
