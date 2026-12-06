"""Causal wrist-pose interface and an explicitly synthetic sensor approximation.

The piece-frame origin is its bottom centre, not its centre of mass or grasp
point. Camera poses must already be metric and calibrated. No image estimator,
depth reconstruction or contact-force inference is implemented here.
"""

from collections import deque
import math

import numpy as np
from scipy.spatial.transform import Rotation

from manipulation.observations import rigid_transform

CONTRACT = "wrist_relative_v1"
ENCODING = "structured_wrist_1001_v1"
MAX_AGE_S = 0.25
MIN_CONFIDENCE = 0.5
SOURCES = ("wrist_pose_estimator", "synthetic_wrist_proxy")


def camera_measurement(camera_from_piece, robot_from_camera, captured_at_s,
                       available_at_s, confidence, yaw_known=False, orientation_known=False):
    """Convert a real estimator result using camera calibration AT CAPTURE time.

    Both transforms use the same camera optical frame. Timestamps must share
    the controller's monotonic clock. Detection boxes alone are not 3D poses.
    Set orientation_known only for a full piece-frame estimate. It supplies the
    planner's quaternion and the optional ACT tilt features.
    """

    return {
        "robot_from_piece": (rigid_transform(robot_from_camera)
                             @ rigid_transform(camera_from_piece)).tolist(),
        "captured_at_s": captured_at_s, "available_at_s": available_at_s,
        "confidence": confidence, "yaw_known": yaw_known,
        "orientation_known": orientation_known,
        "source": "wrist_pose_estimator",
    }


def relative_feedback(packet, now_s, robot_from_tcp, context):
    """Express the latest available pose relative to the CURRENT TCP and board.

    A retained pose is not extrapolated as the piece moves. Its age stays visible
    and, after 250 ms, pose features are masked. Missing is never zero offset.
    """

    if not math.isfinite(now_s) or now_s < 0:
        raise ValueError("Feedback time must be finite nonnegative seconds")

    tcp = rigid_transform(robot_from_tcp)
    board = rigid_transform(context["robot_from_board"])
    result = dict(
        contract=CONTRACT, source=None, captured_at_s=None, available_at_s=None,
        piece_in_tcp_m=[0.0] * 3, destination_error_board_m=[0.0] * 3,
        yaw_sin_cos=[0.0, 0.0], position_valid=False, yaw_valid=False,
        confidence=0.0, age_s=1.0,
        orientation_valid=False, piece_quaternion_robot_xyzw=[0.0] * 4,
    )

    if packet is None:
        return result

    pose = rigid_transform(packet["robot_from_piece"])
    captured, available = packet["captured_at_s"], packet["available_at_s"]
    confidence = packet["confidence"]

    if (
        not np.isfinite([captured, available, confidence]).all()
        or not 0 <= captured <= available <= now_s + 1e-9
        or not 0 <= confidence <= 1
        or type(packet["yaw_known"]) is not bool
        or type(packet.get("orientation_known", False)) is not bool
        or packet["source"] not in SOURCES
    ):
        raise ValueError("Invalid or future wrist measurement")

    age = max(0.0, now_s - captured)
    valid = age <= MAX_AGE_S and confidence >= MIN_CONFIDENCE
    result.update(
        source=packet["source"], captured_at_s=captured, available_at_s=available,
        confidence=confidence, age_s=min(age, 1.0), position_valid=valid,
    )

    if valid:
        if packet.get("orientation_known", False):
            result.update(orientation_valid=True, piece_quaternion_robot_xyzw=
                          Rotation.from_matrix(pose[:3, :3]).as_quat().tolist())

        result["piece_in_tcp_m"] = (tcp[:3, :3].T @ (pose[:3, 3] - tcp[:3, 3])).tolist()
        result["destination_error_board_m"] = (
            board[:3, :3].T @ (pose[:3, 3] - context["destination_xyz_m"])
        ).tolist()
        axis = (board[:3, :3].T @ pose[:3, :3])[:, 0]

        if packet["yaw_known"] and np.linalg.norm(axis[:2]) > 1e-6:
            yaw = math.atan2(axis[1], axis[0])
            result.update(yaw_valid=True, yaw_sin_cos=[math.sin(yaw), math.cos(yaw)])

    return result


def feedback_features(value, now_s):
    """Validate recorded feedback and encode 12 values identically at train/run.

    Order: TCP offset(3), destination error in board axes(3), yaw sin/cos(2),
    position/yaw validity(2), confidence, age. Offsets are scaled by 0.1 metre.
    Optional full orientation is validated here; tilt_features encodes it separately.
    """

    if value["contract"] != CONTRACT or not math.isfinite(now_s) or now_s < 0:
        raise ValueError("Invalid wrist feedback contract or sample time")

    position, yaw = value["position_valid"], value["yaw_valid"]
    vectors = [np.asarray(value[k], dtype=float) for k in
               ("piece_in_tcp_m", "destination_error_board_m", "yaw_sin_cos")]
    confidence, age = value["confidence"], value["age_s"]

    if (
        [v.shape for v in vectors] != [(3,), (3,), (2,)]
        or not all(np.isfinite(v).all() for v in vectors)
        or type(position) is not bool or type(yaw) is not bool
        or not np.isfinite([confidence, age]).all()
        or not 0 <= confidence <= 1 or not 0 <= age <= 1
        or (yaw and not position)
    ):
        raise ValueError("Invalid wrist feedback values")

    captured, available = value["captured_at_s"], value["available_at_s"]

    if captured is None:
        if available is not None or value["source"] is not None or confidence != 0 or age != 1:
            raise ValueError("Missing wrist measurement has inconsistent metadata")
        expected_valid = False
    else:
        if (
            available is None or not np.isfinite([captured, available]).all()
            or not 0 <= captured <= available <= now_s + 1e-9
            or value["source"] not in SOURCES
            or not math.isclose(age, min(max(now_s - captured, 0), 1), abs_tol=1e-8)
        ):
            raise ValueError("Wrist measurement is future-dated or has inconsistent age")
        expected_valid = now_s - captured <= MAX_AGE_S and confidence >= MIN_CONFIDENCE

    if position != expected_valid:
        raise ValueError("Wrist position mask disagrees with freshness/confidence")
    if not position and any(np.any(v) for v in vectors[:2]):
        raise ValueError("Unavailable positions must be zero-masked")
    if (yaw and not np.isclose(vectors[2] @ vectors[2], 1)) or (not yaw and np.any(vectors[2])):
        raise ValueError("Invalid wrist yaw mask or sine/cosine pair")

    # Optional orientation extension: old recordings and ACT's 12 features stay
    # compatible. A missing orientation is unknown, never an upright assumption.
    orientation = value.get("orientation_valid", False)
    quaternion = np.asarray(value.get("piece_quaternion_robot_xyzw", [0.] * 4), dtype=float)
    if (
        type(orientation) is not bool or quaternion.shape != (4,)
        or not np.isfinite(quaternion).all()
        or (orientation and (not position or not np.isclose(quaternion @ quaternion, 1)))
        or (not orientation and np.any(quaternion))
    ):
        raise ValueError("Invalid wrist orientation mask or unit quaternion")

    return np.concatenate((vectors[0] / .1, vectors[1] / .1, vectors[2],
                           [position, yaw, confidence, age])).astype(np.float32)


def tilt_features(value, now_s, context):
    """Encode the piece's up axis in board coordinates, then a validity flag.

    This carries roll/pitch without Euler wrapping or dependence on the sign of
    a quaternion. Yaw remains in the existing features. Unknown orientation is
    explicitly masked; legacy data must be upgraded before training with tilt.
    """

    if not {"orientation_valid", "piece_quaternion_robot_xyzw"} <= value.keys():
        raise ValueError("Tilt inputs require explicit orientation fields")

    feedback_features(value, now_s)
    result = np.zeros(4, dtype=np.float32)

    if value["orientation_valid"]:
        board = rigid_transform(context["robot_from_board"])
        rotation = Rotation.from_quat(value["piece_quaternion_robot_xyzw"]).as_matrix()
        result[:3] = board[:3, :3].T @ rotation[:, 2]
        result[3] = 1

    return result


class SyntheticWristSensor:
    """Geometry-based visibility/noise proxy, NOT an image-based pose estimator.

    It uses the configured wrist frustum and collision-ray visibility of the
    piece centre. This coarse visibility test does not model texture, distortion,
    partial occlusion or estimator accuracy. Confidence is a configured proxy.
    """

    def __init__(self, reader, config):
        required = {"period_s", "latency_s", "position_std_m", "yaw_std_deg",
                    "dropout_probability", "confidence", "seed"}
        if set(config) not in (required, required | {"tilt_std_deg"}):
            raise ValueError("Unexpected synthetic wrist sensor configuration")
        values = [config[k] for k in set(config) - {"seed"}]
        if (
            not np.isfinite(values).all() or min(values) < 0 or config["period_s"] <= 0
            or config["confidence"] > 1 or config["dropout_probability"] > 1
            or type(config["seed"]) is not int or config["seed"] < 0
        ):
            raise ValueError("Invalid synthetic wrist sensor bounds")

        self.reader, self.config = reader, dict(config)
        self.rng = np.random.default_rng(config["seed"])
        # Keep position, dropout and yaw draws identical to the legacy proxy.
        self.tilt_rng = np.random.default_rng(np.random.SeedSequence([config["seed"], 1]))
        self.next_capture_s = 0.0
        self.pending = deque()
        self.latest = None

    def observe(self, now_s, context):
        """Capture at sensor rate, delay delivery, and transform at current joints."""

        if now_s + 1e-9 >= self.next_capture_s:
            self.next_capture_s = now_s + self.config["period_s"]
            packet = self.capture(now_s)
            if packet is not None:
                self.pending.append(packet)

        while self.pending and self.pending[0]["available_at_s"] <= now_s + 1e-9:
            self.latest = self.pending.popleft()

        world, p = self.reader.world, self.reader.p
        state = p.getLinkState(world.robot, world.tcp_link, computeForwardKinematics=1,
                               physicsClientId=world.client)
        tcp = np.eye(4)
        tcp[:3, :3] = np.array(p.getMatrixFromQuaternion(state[5])).reshape(3, 3)
        tcp[:3, 3] = state[4]
        return relative_feedback(self.latest, now_s, tcp, context)

    def capture(self, now_s):
        """Read only visible geometry; never expose contact forces or outcomes."""

        world, p = self.reader.world, self.reader.p
        key = world.case["target_key"]
        pose = world.bottom_pose(key)
        # Runtime returns the mesh-bottom position/quaternion, not the COM.
        position, quaternion = pose
        rotation = np.array(p.getMatrixFromQuaternion(quaternion)).reshape(3, 3)
        piece = next(item for item in world.case["pieces"] if item["key"] == key)
        height = world.geometry[piece["type"]]["height_m"]
        centre = np.asarray(position) + rotation[:, 2] * height / 2
        eye, target, up = self.reader.camera_pose("wrist")
        forward = target - eye
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, up)
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        delta = centre - eye
        depth = float(delta @ forward)
        cameras = self.reader.cameras
        if not cameras["near_m"] <= depth <= cameras["far_m"]:
            return None
        horizontal, vertical = delta @ right, delta @ up
        if "lens" in cameras["wrist"]:
            from manipulation.wrist_lens import video_pixels

            lens = cameras["wrist"]["lens"]
            pixel = video_pixels(lens, [horizontal, -vertical, depth])
            if not np.all((pixel >= 0) & (pixel < lens["video_size"])):
                return None
        else:
            half_y = math.tan(math.radians(cameras["wrist"]["vertical_fov_deg"]) / 2)
            half_x = half_y * cameras["width"] / cameras["height"]
            if abs(horizontal) > depth * half_x or abs(vertical) > depth * half_y:
                return None

        hit = p.rayTest(eye.tolist(), centre.tolist(), physicsClientId=world.client)[0][0]
        if hit != world.bodies[key] or self.rng.random() < self.config["dropout_probability"]:
            return None

        noisy = np.eye(4)
        angle = math.radians(self.rng.normal(0, self.config["yaw_std_deg"]))
        c, s = math.cos(angle), math.sin(angle)
        noisy[:3, :3] = rotation @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        noisy[:3, 3] = np.asarray(position) + self.rng.normal(0, self.config["position_std_m"], 3)
        if "tilt_std_deg" in self.config:
            tilt = self.tilt_rng.normal(0, self.config["tilt_std_deg"], 2)
            noisy[:3, :3] = noisy[:3, :3] @ Rotation.from_euler("xy", tilt, degrees=True).as_matrix()

        return dict(robot_from_piece=noisy.tolist(), captured_at_s=now_s,
                    available_at_s=now_s + self.config["latency_s"],
                    confidence=self.config["confidence"], yaw_known=piece["type"] == "knight",
                    orientation_known="tilt_std_deg" in self.config,
                    source="synthetic_wrist_proxy")
