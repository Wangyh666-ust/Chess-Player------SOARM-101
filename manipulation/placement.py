"""Bounded, feedback-based placement correction for simulated expert labels.

Privileged piece poses/support forces are used here, never in ACT observations.
This is a local correction near the destination, not a collision-free planner.
"""

import math

import numpy as np


class PlacementCorrection:
    """Teach supported placement, starting at release or an explicit handoff."""

    def __init__(self, stride):
        if type(stride) is not int or stride < 1:
            raise ValueError("Placement command stride must be a positive integer")

        self.stride = stride
        self.stage = "waiting"
        self.failure = None
        self.start_step = None
        self.support_ticks = 0
        self.q = None
        self.action = None
        self.travel_m = 0.0
        self.down_m = 0.0
        self.events = []
        self.config = dict(
            timeout_s=10.0, position_step_m=0.0001, max_travel_m=0.020,
            max_descent_m=0.010, joint_step_deg=0.5, support_dwell_s=0.15,
            xy_tolerance_m=0.001, orientation_weight_m=0.1, damping_m=0.001,
        )

    def stop(self, reason):
        """Record a failed correction; the collector stops without accepting labels."""

        self.failure = "placement_" + reason
        return self.action, True

    def start(self, env):
        """Start expert labels at the placement handoff, before any ACT action.

        This explicit entry point is for simulated demonstration collection.
        The caller must already have completed carry with a held piece and
        configure travel bounds for the planned hover height.
        """

        if self.stage != "waiting" or env.gripper.previous_intent != "hold":
            raise ValueError("Placement handoff needs a fresh expert and held piece")

        if env.elapsed_steps % self.stride:
            raise ValueError("Placement handoff must be on a command boundary")

        q = np.asarray(env.last["state"][:5], dtype=float)
        if q.shape != (5,) or not np.isfinite(q).all():
            raise ValueError("Placement handoff needs finite measured arm joints")

        self._begin(env, "placement_handoff")

    def _begin(self, env, event):
        """Anchor correction targets to measured joints, without resetting physics."""

        self.start_step = env.elapsed_steps
        self.q = np.array(env.last["state"][:5])
        self.action = dict(arm_targets=self.q.tolist(), gripper_intent="hold")
        self.stage = "support"
        self.events.append(dict(event=event, step=self.start_step))

    def command(self, env, requested):
        """Return (held action, pause reference clock) once per physics tick.

        Corrective targets change only at policy boundaries. Opening/settling
        keeps the corrected pose fixed before the original retreat resumes.
        """

        if self.stage == "done":
            return requested, False

        if self.stage == "waiting":
            if requested["gripper_intent"] != "open" or env.gripper.previous_intent != "hold":
                return requested, False

            self._begin(env, "release_intercepted")

        if (env.elapsed_steps - self.start_step) * env.world.dt > self.config["timeout_s"]:
            return self.stop("timeout")

        if self.stage == "opening":
            settled = (
                env.settle_start is not None
                and (env.last["step"] - env.settle_start + 1) * env.world.dt
                >= env.criteria["settle_s"]
            )

            if settled and env.elapsed_steps % self.stride == 0:
                self.stage = "done"
                self.events.append(dict(event="reference_resumed", step=env.elapsed_steps))
                return requested, False

            return self.action, True

        target = np.array(env.last["pieces"][env.world.case["target_key"]]["pos"])
        destination = np.array(env.context["destination_xyz_m"])
        xy_error = destination[:2] - target[:2]
        supported = env.last["support_N"] >= env.criteria["support_N"]
        aligned = np.linalg.norm(xy_error) <= env.criteria["xy_error_m"]
        self.support_ticks = self.support_ticks + 1 if supported and aligned else 0

        if env.elapsed_steps % self.stride:
            return self.action, True

        dwell = max(self.config["support_dwell_s"], env.criteria["support_before_open_s"])

        if self.support_ticks * env.world.dt >= dwell:
            self.action = dict(arm_targets=self.q.tolist(), gripper_intent="open")
            self.stage = "opening"
            self.events.append(dict(event="supported_release", step=env.elapsed_steps,
                                    support_N=env.last["support_N"]))
            return self.action, True

        if supported:
            if not aligned:
                return self.stop("supported_outside_destination")

            return self.action, True

        # Centre while airborne, then lower. Never drag a supported piece.
        delta = np.zeros(3)
        step = self.config["position_step_m"]

        if np.linalg.norm(xy_error) > self.config["xy_tolerance_m"]:
            delta[:2] = xy_error * min(1.0, step / np.linalg.norm(xy_error))
        else:
            delta[2] = -step

        if (
            self.travel_m + np.linalg.norm(delta) > self.config["max_travel_m"]
            or self.down_m - delta[2] > self.config["max_descent_m"]
        ):
            return self.stop("travel_limit")

        targets = self.translate(env, delta)

        if any(not lo <= q <= hi for q, (lo, hi) in zip(targets, env.limits)):
            return self.stop("joint_limit")

        self.q = targets
        self.travel_m += float(np.linalg.norm(delta))
        self.down_m -= float(delta[2])
        self.action = dict(arm_targets=targets.tolist(), gripper_intent="hold")

        return self.action, True

    def translate(self, env, delta):
        """Use a damped TCP Jacobian; never reset or teleport the execution world."""

        p, world = env.runtime.p, env.world
        movable = [j for j in range(p.getNumJoints(world.robot, physicsClientId=world.client))
                   if p.getJointInfo(world.robot, j, physicsClientId=world.client)[3] >= 0]
        positions = [p.getJointState(world.robot, j, physicsClientId=world.client)[0]
                     for j in movable]
        zeros = [0.0] * len(positions)
        linear, angular = p.calculateJacobian(
            world.robot, world.tcp_link, [0, 0, 0], positions, zeros, zeros,
            physicsClientId=world.client,
        )
        columns = [movable.index(j) for j in world.arm_joints]
        jacobian = np.vstack((linear, np.array(angular) * self.config["orientation_weight_m"]))[:, columns]
        desired = np.concatenate((delta, np.zeros(3)))
        damping = self.config["damping_m"] ** 2
        change = np.linalg.solve(jacobian.T @ jacobian + damping * np.eye(5), jacobian.T @ desired)
        cap = math.radians(self.config["joint_step_deg"])
        change *= min(1.0, cap / max(float(np.max(np.abs(change))), 1e-12))

        return self.q + change
