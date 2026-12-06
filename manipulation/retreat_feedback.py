"""Bounded, stationary wrist observations for the experimental retreat planner.

This consumes public camera estimates only. It does not infer support or use
simulator poses. Every contributing frame must still be fresh at the handoff.
"""

import copy
import math

import numpy as np
from scipy.spatial.transform import Rotation

from manipulation.wrist_feedback import MAX_AGE_S, feedback_features


def mean_pose(samples, now_s, context):
    """Average two fresh poses in robot coordinates, including quaternion sign.

    Keep the original capture times; averaging never makes an old frame fresh.
    The caller supplies the unchanged task transform used by both measurements.
    """
    if len(samples) != 2:
        raise ValueError("Retreat fusion requires two distinct wrist frames")

    for sample in samples:
        feedback = dict(sample, age_s=min(max(now_s - sample["captured_at_s"], 0), 1))
        feedback_features(feedback, now_s)
        if not feedback["position_valid"] or not feedback.get("orientation_valid", False):
            raise ValueError("Retreat fusion requires fresh full wrist poses")

    if (samples[0]["captured_at_s"] >= samples[1]["captured_at_s"]
            or samples[0]["source"] != samples[1]["source"]):
        raise ValueError("Retreat fusion requires ordered frames from one source")

    rotation = np.asarray(context["robot_from_board"])[:3, :3]
    positions = np.asarray(context["destination_xyz_m"]) + np.array([
        rotation @ np.asarray(sample["destination_error_board_m"]) for sample in samples
    ])
    orientations = Rotation.from_quat([sample["piece_quaternion_robot_xyzw"] for sample in samples])

    if (np.linalg.norm(positions[1] - positions[0]) > .006
            or (orientations[0].inv() * orientations[1]).magnitude() > math.radians(10)):
        raise ValueError("Wrist poses disagree beyond the retreat fusion bounds")

    return positions.mean(axis=0).tolist(), orientations.mean().as_quat().tolist()


class RetreatObservations:
    """Collect two distinct frames after settling, while measured joints hold.

    Reset the collection after >0.5 degree movement of any joint, including the
    gripper. A two-second timeout stops the attempt rather than using stale data.
    Pose agreement is a noise/motion gate, not proof that the piece is stationary.
    """

    def __init__(self):
        self.started_at = self.stable_since = None
        self.anchor = None
        self.samples = []
        self.audit = []

    def observe(self, observation):
        """Consume feedback on every held-control tick; return readiness."""
        now = observation["time_s"]
        state = np.asarray(observation["state"], dtype=float)
        if state.shape != (6,) or not np.isfinite(state).all():
            raise ValueError("Invalid measured joints during retreat observation")

        if self.started_at is None:
            self.started_at = now
        if now - self.started_at > 2.:
            raise ValueError("Stationary retreat wrist observation timeout")

        if self.anchor is None or np.max(np.abs(state - self.anchor)) > math.radians(.5):
            self.anchor, self.stable_since = state.copy(), now
            self.samples = []

        self.samples = [sample for sample in self.samples
                        if now - sample["captured_at_s"] <= MAX_AGE_S]
        feedback = observation["wrist_feedback"]
        feedback_features(feedback, now)
        if (feedback["position_valid"] and feedback.get("orientation_valid", False)
                and feedback["captured_at_s"] >= self.stable_since
                and (not self.samples or feedback["captured_at_s"] > self.samples[-1]["captured_at_s"])):
            self.samples.append(copy.deepcopy(feedback))
            self.samples = self.samples[-2:]

        if len(self.samples) < 2:
            return False

        try:
            position, quaternion = mean_pose(self.samples, now, observation["task_context"])
        except ValueError as error:
            self.audit.append(dict(time_s=now, accepted=False, reason=str(error)))
            self.samples = self.samples[-1:]
            return False

        self.audit.append(dict(time_s=now, accepted=True, samples=copy.deepcopy(self.samples),
                               state=state.tolist(), stable_since_s=self.stable_since,
                               position_robot_m=position, quaternion_robot_xyzw=quaternion))
        return True
