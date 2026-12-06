"""Offline clearance screening for a fixed-orientation, straight approach.

All geometry uses metres in one approach frame: X across the jaws, Z upward
away from the piece. Bounds conservatively enclose actual geometry, including
the whole part of the target which passes between the fingers during descent.
This is a geometric precheck, not IK, a full-arm planner or hardware approval.
"""

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

from manipulation.observations import rigid_transform

DEFAULT_CONFIG = Path(__file__).with_name("configs") / "approach.json"


def bounds(value):
    """Validate an axis-aligned enclosing box [minimum XYZ, maximum XYZ]."""
    box = np.asarray(value, dtype=float)

    if box.shape != (2, 3) or not np.isfinite(box).all() or np.any(box[1] <= box[0]):
        raise ValueError("Bounds must be finite 2 x 3 metre coordinates with positive extent")

    return box


def projected_bounds(points, approach_from_geometry):
    """Enclose transformed mesh vertices; include rotation before measuring width.

    Use the actual pose/opening's finger geometry, not a nominal TCP-centred jaw
    model. For collision compounds, provide vertices from every relevant hull.
    """
    vertices = np.asarray(points, dtype=float)
    transform = rigid_transform(approach_from_geometry)

    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4 or not np.isfinite(vertices).all():
        raise ValueError("Expected finite N x 3 geometry vertices")

    moved = vertices @ transform[:3, :3].T + transform[:3, 3]
    return bounds([moved.min(axis=0), moved.max(axis=0)]).tolist()


def separation(first, second):
    """Signed box clearance: Euclidean separation, zero touch, negative overlap."""
    gaps = np.maximum(first[0] - second[1], second[0] - first[1])

    if np.any(gaps > 0):
        return float(np.linalg.norm(np.maximum(gaps, 0)))

    return float(np.max(gaps))


def check_approach(scene, config, *, target_margin_m=None):
    """Classify one supplied pose/path, and a possible centring correction.

    fixed_finger/moving_finger are enclosing boxes AT THE END of open-jaw
    descent. Their inner X faces define the actual conservative free opening;
    these positions retain asymmetric-jaw centre shifts. other_gripper encloses
    the remaining palm/finger mounts, obstacles includes neighbours and board.
    An explicit scene_complete acknowledgement prevents empty/missing geometry
    from being silently treated as free space. It does not validate that claim.
    target_parts may replace a whole-target box with enclosing collision hulls;
    target_capture encloses ALL sections above the lower finger tip, not only
    the narrow neck. Supplying these is a geometry-adapter responsibility.
    Only check_wrist_aligned_approach should reduce the target margin from wrist
    evidence. The obstacle margin always comes from the original config.
    """
    margin = config["clearance_margin_m"]
    target_margin = margin if target_margin_m is None else target_margin_m
    descent = scene["descent_m"]

    for name, value in (("margin", margin), ("target margin", target_margin), ("descent", descent)):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite nonnegative metres")

    if scene.get("scene_complete") is not True:
        raise ValueError("Supply complete gripper/target/obstacle envelopes before checking")

    fixed, moving = bounds(scene["fixed_finger"]), bounds(scene["moving_finger"])
    target = bounds(scene["target"])
    capture = bounds(scene.get("target_capture", target))
    target_parts = {name: bounds(box) for name, box in scene.get("target_parts", {"whole": target}).items()}

    if not target_parts or any(np.any(box[0] < target[0] - 1e-9) or np.any(box[1] > target[1] + 1e-9)
                               for box in [capture, *target_parts.values()]):
        raise ValueError("Target capture region and collision parts must lie inside the target envelope")

    gripper = {"fixed_finger": fixed, "moving_finger": moving}

    if any(name in gripper for name in scene["other_gripper"]):
        raise ValueError("Other gripper bodies cannot replace the two finger envelopes")

    gripper.update({name: bounds(box) for name, box in scene["other_gripper"].items()})
    obstacles = {name: bounds(box) for name, box in scene["obstacles"].items()}
    left, right = fixed[1, 0], moving[0, 0]

    if right <= left:
        raise ValueError("Finger envelopes must define a positive free opening along X")

    for finger in (fixed, moving):
        overlap = np.minimum(finger[1, 1:], capture[1, 1:]) - np.maximum(finger[0, 1:], capture[0, 1:])

        if np.any(overlap <= 0):
            raise ValueError("End-pose fingers must overlap the target's Y/Z capture region")

    opening = right - left
    width = capture[1, 0] - capture[0, 0]
    centre = (left + right) / 2
    correction = float(capture[:, 0].mean() - centre)
    engine = scene.get("engine_endpoint")

    if engine is not None:
        values = list(engine["clearances_m"].values())

        if (not values or "target" not in engine["clearances_m"]
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)
                or type(engine["minimum_required_m"]) not in (int, float)
                or not math.isfinite(engine["minimum_required_m"]) or engine["minimum_required_m"] < 0
                or type(engine["query_distance_m"]) not in (int, float)
                or not math.isfinite(engine["query_distance_m"])
                or engine["query_distance_m"] <= max(margin, target_margin, engine["minimum_required_m"])):
            raise ValueError("Engine endpoint distances must cover all required margins")

    def assess(shift):
        """Check lateral correction at hover, then descent, without moving a robot."""
        clearances = {
            "target:left_gap": float(capture[0, 0] - left - shift),
            "target:right_gap": float(right + shift - capture[1, 0]),
        }

        for name, box in gripper.items():
            swept = box + [shift, 0, 0]
            swept[1, 2] += descent

            # A proposed correction must also fit while translating at hover.
            hover = box + [0, 0, descent]
            hover[0, 0] += min(0, shift)
            hover[1, 0] += max(0, shift)

            for phase, corridor in (("descent", swept), ("alignment_at_hover", hover)):
                for part, other in target_parts.items():
                    clearances[f"{phase}:{name}:target:{part}"] = separation(corridor, other)

                for obstacle, other in obstacles.items():
                    clearances[f"{phase}:{name}:obstacle:{obstacle}"] = separation(corridor, other)

        engine_checked = engine is not None and abs(shift) < 1e-12

        if engine_checked:
            clearances.update({f"engine_endpoint:{key}": value
                               for key, value in engine["clearances_m"].items()})

        limiting = min(clearances, key=clearances.get)
        available = clearances[limiting]
        required = {key: margin if ":obstacle:" in key else target_margin for key in clearances}

        if engine_checked:
            for key in required:
                if key.startswith("engine_endpoint:"):
                    required[key] = max(required[key], engine["minimum_required_m"])

        slack = {key: value - required[key] for key, value in clearances.items()}
        limiting_margin = min(slack, key=slack.get)

        return dict(
            shift_x_m=shift, minimum_clearance_m=available, limiting_pair=limiting,
            nominal_fit=available > 1e-9,
            margin_satisfied=slack[limiting_margin] > 1e-9,
            limiting_margin_pair=limiting_margin, minimum_margin_slack_m=slack[limiting_margin],
            clearances_m=clearances, required_margins_m=required,
            engine_endpoint_checked=engine_checked,
        )

    current, centred = assess(0.0), assess(correction)
    best = max((current, centred), key=lambda candidate: (candidate["nominal_fit"], candidate["minimum_margin_slack_m"]))

    if current["margin_satisfied"]:
        status = "enough_clearance"
        reason = "Current approach exceeds the configured margin against supplied envelopes"
        best = current
    elif best["nominal_fit"]:
        status = "needs_camera_alignment"
        reason = "A nominal corridor fits; verify pose and residual error before descent"
    else:
        status = "cannot_fit"
        reason = "Neither supplied nor centred corridor fits the conservative envelopes"

    return dict(
        status=status, reason=reason, clearance_margin_m=margin, target_margin_m=target_margin,
        actual_opening_m=float(opening), target_width_m=float(width),
        grasp_centre_x_m=float(centre), required_opening_strictly_greater_than_m=float(width + 2 * target_margin),
        current=current, centred=centred, selected_candidate=best,
        residual_error_must_be_less_than_m=(best["minimum_clearance_m"] if best["nominal_fit"] else None),
        scope="Supplied conservative gripper envelopes and fixed-orientation corridor only; no full-arm or hardware approval",
    )


def check_wrist_aligned_approach(scene, config, feedback, now_s, review):
    """Screen UPDATED geometry using a reviewed relative-pose error bound.

    This is an offline contract, not a live estimator or robot motion gate.
    The caller must rebuild the scene from the supplied feedback/current joints,
    attach alignment metadata, and rerun after any motion or new observation.
    A review must bound localization, calibration, tracking AND latency errors
    over its stated age range. An evidence hash proves identity, not accuracy.
    The rotation bound covers full 3D orientation, not merely yaw variance.
    """
    from manipulation.wrist_feedback import feedback_features
    from robot_calibration.records import sha256

    feedback_features(feedback, now_s)

    if not feedback["position_valid"]:
        raise ValueError("Fresh valid wrist position feedback is required")

    if (review.get("reviewed") is not True
            or review.get("includes_calibration_tracking_and_latency") is not True
            or review["source"] != feedback["source"]):
        raise ValueError("A reviewed error budget for this feedback source is required")

    translation, angle, max_age = (review[k] for k in
                                  ("translation_bound_m", "rotation_bound_rad", "max_age_s"))

    for value in (translation, angle, max_age):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("Residual bounds and maximum age must be finite and nonnegative")

    if angle > math.pi or now_s - feedback["captured_at_s"] > max_age:
        raise ValueError("Rotation bound or measurement age is outside the reviewed range")

    evidence = Path(review["evidence_path"])

    if sha256(evidence) != review["evidence_sha256"]:
        raise ValueError("Residual-error evidence hash mismatch")

    alignment = scene["alignment"]

    if (alignment["feedback"] != feedback
            or alignment["geometry_at_s"] != now_s):
        raise ValueError("Rebuild geometry from this feedback and the current joint sample")

    origin = np.asarray(alignment["target_origin_m"], dtype=float)

    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("Supply the estimated piece-bottom origin in the approach frame")

    corners = np.array(list(itertools.product(*zip(*bounds(scene["target"])))))
    radius = float(np.linalg.norm(corners - origin, axis=1).max())

    # Unknown yaw cannot inherit a small orientation error from a review.
    angle = angle if feedback["yaw_valid"] else math.pi
    residual = translation + 2 * radius * math.sin(angle / 2)
    report = check_approach(scene, config, target_margin_m=residual)
    report["alignment"] = dict(
        evidence_sha256=review["evidence_sha256"], source=feedback["source"],
        geometry_at_s=now_s, target_radius_m=radius, target_residual_bound_m=residual,
        rotation_bound_used_rad=angle,
        obstacle_margin_unchanged_m=config["clearance_margin_m"],
        current_corridor_passes=report["current"]["margin_satisfied"],
    )
    return report


def main():
    """Read explicit geometry and print a report; never connect to hardware."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = check_approach(json.loads(args.scene.read_text()), json.loads(args.config.read_text()))
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"

    if args.output:
        with args.output.open("x") as stream:
            stream.write(text)

    print(text, end="")


if __name__ == "__main__":
    main()
