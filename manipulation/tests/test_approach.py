"""Geometric examples only: dimensions here are not measured robot envelopes."""

import copy
import itertools
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from manipulation.approach import check_approach, check_wrist_aligned_approach, projected_bounds
from manipulation.wrist_feedback import camera_measurement, relative_feedback
from robot_calibration.records import sha256


def scene(opening=0.018, width=0.011):
    """Place a centred piece between one fixed and one moving illustrative jaw."""
    centre = opening / 2

    return dict(
        scene_complete=True, descent_m=0.03,
        fixed_finger=[[-0.004, -0.004, 0.006], [0, 0.004, 0.036]],
        moving_finger=[[opening, -0.004, 0.006], [opening + 0.004, 0.004, 0.036]],
        target=[[centre - width / 2, -0.004, 0], [centre + width / 2, 0.004, 0.025]],
        other_gripper={"palm": [[-0.004, -0.005, 0.04], [opening + 0.004, 0.005, 0.045]]},
        obstacles={"board": [[-0.15, -0.15, -0.019], [0.15, 0.15, 0]]},
    )


class ApproachTests(unittest.TestCase):
    config = dict(clearance_margin_m=0.005)

    def test_width_threshold_and_camera_requirement(self):
        report = check_approach(scene(), self.config)
        self.assertEqual(report["status"], "needs_camera_alignment")
        self.assertAlmostEqual(report["actual_opening_m"], 0.018)
        self.assertAlmostEqual(report["residual_error_must_be_less_than_m"], 0.0035)
        self.assertAlmostEqual(report["required_opening_strictly_greater_than_m"], 0.021)

        self.assertEqual(check_approach(scene(0.021), self.config)["status"], "needs_camera_alignment")
        self.assertEqual(check_approach(scene(0.022), self.config)["status"], "enough_clearance")
        self.assertEqual(check_approach(scene(0.010), self.config)["status"], "cannot_fit")
        self.assertEqual(check_approach(scene(), dict(clearance_margin_m=0.002))["status"], "enough_clearance")

    def test_asymmetric_opening_shifts_centre_and_outer_finger_hits_neighbour(self):
        initial = scene()
        wider = copy.deepcopy(initial)
        wider["moving_finger"] = [[0.022, -0.004, 0.006], [0.026, 0.004, 0.036]]
        report = check_approach(wider, self.config)

        self.assertAlmostEqual(report["grasp_centre_x_m"], 0.011)
        self.assertAlmostEqual(report["centred"]["shift_x_m"], -0.002)
        self.assertEqual(report["status"], "needs_camera_alignment")

        wider["obstacles"]["neighbour"] = [[0.023, -0.006, 0], [0.030, 0.006, 0.04]]
        self.assertEqual(check_approach(wider, self.config)["status"], "cannot_fit")

    def test_sweep_checks_obstacles_above_endpoint_and_board_below(self):
        example = scene(0.022)
        example["obstacles"]["upper_obstacle"] = [[-0.005, -0.003, 0.05], [-0.001, 0.003, 0.06]]
        report = check_approach(example, self.config)
        self.assertEqual(report["status"], "cannot_fit")
        self.assertIn("upper_obstacle", report["current"]["limiting_pair"])

        example = scene(0.022)
        example["fixed_finger"][0][2] = -0.001
        self.assertEqual(check_approach(example, self.config)["status"], "cannot_fit")

    def test_rotated_geometry_and_missing_or_invalid_inputs(self):
        points = list(itertools.product((-0.003, 0.003), (-0.007, 0.007), (0, 0.025)))
        transform = np.array([[0, -1, 0, 0.01], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        box = projected_bounds(points, transform)
        self.assertAlmostEqual(box[1][0] - box[0][0], 0.014)
        self.assertAlmostEqual((box[1][0] + box[0][0]) / 2, 0.01)

        example = scene()
        example["scene_complete"] = False
        with self.assertRaises(ValueError):
            check_approach(example, self.config)

        for value in (-0.005, float("nan"), True):
            with self.assertRaises(ValueError):
                check_approach(scene(), dict(clearance_margin_m=value))

        example = scene()
        example["moving_finger"][1][1] = float("nan")
        with self.assertRaises(ValueError):
            check_approach(example, self.config)

        with self.assertRaises(ValueError):
            projected_bounds(points, np.diag([2, 1, 1, 1]))

        example = scene()
        example["target"] = (np.array(example["target"]) + [0, 0.1, 0]).tolist()
        with self.assertRaisesRegex(ValueError, "capture region"):
            check_approach(example, self.config)

    def test_base_below_fingers_still_checked_without_blocking_the_jaw_gap(self):
        example = scene()
        top = copy.deepcopy(example["target"])
        top[0][2] = 0.006
        base = [[-0.001, -0.010, 0], [0.019, 0.010, 0.004]]
        example["target"] = [base[0], [0.019, 0.010, 0.025]]
        example["target_parts"] = dict(base=base, top=top)
        example["target_capture"] = top

        result = check_approach(example, self.config)
        self.assertTrue(result["current"]["nominal_fit"])
        self.assertAlmostEqual(result["target_width_m"], 0.011)

        example["target_parts"]["base"][1][2] = 0.007
        self.assertEqual(check_approach(example, self.config)["status"], "cannot_fit")

    def test_reviewed_wrist_error_only_reduces_target_margin(self):
        with tempfile.TemporaryDirectory() as tmp:
            example, feedback, review = self.aligned_example(Path(tmp))
            result = check_wrist_aligned_approach(example, self.config, feedback, 1.1, review)
            self.assertEqual(result["status"], "enough_clearance")
            self.assertAlmostEqual(result["target_margin_m"], 0.001)

            # A neighbour 3 mm from the outer finger still needs 5 mm clearance.
            example["obstacles"]["neighbour"] = [[0.025, -0.004, 0], [0.035, 0.004, 0.04]]
            result = check_wrist_aligned_approach(example, self.config, feedback, 1.1, review)
            self.assertFalse(result["alignment"]["current_corridor_passes"])
            self.assertIn("neighbour", result["current"]["limiting_margin_pair"])
            self.assertEqual(result["alignment"]["obstacle_margin_unchanged_m"], 0.005)

    def test_rotation_and_unknown_yaw_cannot_hide_target_extent_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            example, feedback, review = self.aligned_example(Path(tmp))
            review["rotation_bound_rad"] = math.radians(10)
            result = check_wrist_aligned_approach(example, self.config, feedback, 1.1, review)
            self.assertGreater(result["target_margin_m"], 0.005)
            self.assertFalse(result["alignment"]["current_corridor_passes"])

            feedback.update(yaw_valid=False, yaw_sin_cos=[0, 0])
            example["alignment"]["feedback"] = feedback
            review["rotation_bound_rad"] = 0
            result = check_wrist_aligned_approach(example, self.config, feedback, 1.1, review)
            self.assertAlmostEqual(result["alignment"]["rotation_bound_used_rad"], math.pi)

    def test_review_evidence_freshness_and_geometry_binding_are_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            example, feedback, review = self.aligned_example(Path(tmp))

            for key, value in (("reviewed", False), ("evidence_sha256", "wrong"),
                               ("source", "synthetic_wrist_proxy"), ("max_age_s", 0.05),
                               ("translation_bound_m", float("nan"))):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    check_wrist_aligned_approach(example, self.config, feedback, 1.1, dict(review, **{key: value}))

            with self.assertRaises(ValueError):
                check_wrist_aligned_approach(example, self.config, feedback, 1.4, review)

            example["alignment"]["geometry_at_s"] = 1.0
            with self.assertRaisesRegex(ValueError, "Rebuild geometry"):
                check_wrist_aligned_approach(example, self.config, feedback, 1.1, review)

    def test_engine_endpoint_guard_cannot_be_waived_by_a_smaller_wrist_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            example, feedback, review = self.aligned_example(Path(tmp))
            example["engine_endpoint"] = dict(clearances_m={"target": 0.0015, "obstacle:board": 0.006},
                                              minimum_required_m=0.002, query_distance_m=0.05)
            result = check_wrist_aligned_approach(example, self.config, feedback, 1.1, review)
            self.assertEqual(result["status"], "needs_camera_alignment")
            self.assertFalse(result["alignment"]["current_corridor_passes"])
            self.assertEqual(result["current"]["limiting_margin_pair"], "engine_endpoint:target")

            example["engine_endpoint"]["clearances_m"]["target"] = -0.0001
            self.assertEqual(check_approach(example, self.config)["status"], "cannot_fit")

            example["engine_endpoint"]["query_distance_m"] = 0.001
            with self.assertRaisesRegex(ValueError, "cover all required margins"):
                check_approach(example, self.config)

    def aligned_example(self, tmp):
        """Explicit test-only evidence; no real estimator error has been validated."""
        evidence = tmp / "test-only.txt"
        evidence.write_text("Synthetic unit-test residual bound, not calibration evidence")
        review = dict(reviewed=True, includes_calibration_tracking_and_latency=True,
                      source="wrist_pose_estimator", translation_bound_m=0.001,
                      rotation_bound_rad=0.0, max_age_s=0.2,
                      evidence_path=str(evidence), evidence_sha256=sha256(evidence))
        pose = np.eye(4)
        pose[0, 3] = 0.009
        packet = camera_measurement(pose, np.eye(4), 1.0, 1.05, 0.9, yaw_known=True)
        context = dict(robot_from_board=np.eye(4).tolist(), destination_xyz_m=[0, 0, 0])
        feedback = relative_feedback(packet, 1.1, np.eye(4), context)
        example = scene()
        example["alignment"] = dict(feedback=copy.deepcopy(feedback), geometry_at_s=1.1,
                                    target_origin_m=[0.009, 0, 0])
        return example, feedback, review
