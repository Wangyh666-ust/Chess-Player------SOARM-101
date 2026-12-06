"""Check support-gated labels and bounded placement without changing physics."""

from types import SimpleNamespace
import unittest

import numpy as np
from unittest.mock import patch

from manipulation.placement import PlacementCorrection


def environment():
    return SimpleNamespace(
        elapsed_steps=0,
        world=SimpleNamespace(dt=0.05, case={"target_key": "piece"}),
        gripper=SimpleNamespace(previous_intent="hold"),
        last=dict(state=[0.0] * 6, support_N=0.0, step=0,
                  pieces={"piece": {"pos": [0.0, 0.0, 0.005]}}),
        context={"destination_xyz_m": [0.0, 0.0, 0.0]},
        criteria=dict(support_N=0.005, xy_error_m=0.003,
                      support_before_open_s=0.06, settle_s=0.1),
        settle_start=None, limits=[(-1.0, 1.0)] * 5,
    )


class PlacementTests(unittest.TestCase):
    def test_explicit_handoff_teaches_lowering_before_any_release_request(self):
        env = environment()
        gate = PlacementCorrection(stride=2)
        hold = dict(arm_targets=[0.5] * 5, gripper_intent="hold")
        gate.start(env)

        with patch.object(gate, "translate", side_effect=lambda env, delta: gate.q + 0.01):
            action, paused = gate.command(env, hold)

        self.assertTrue(paused)
        self.assertEqual(action["gripper_intent"], "hold")
        self.assertEqual(gate.events[0], dict(event="placement_handoff", step=0))
        self.assertEqual(action["arm_targets"], [0.01] * 5)
        self.assertGreater(gate.down_m, 0)

        with self.assertRaises(ValueError):
            gate.start(env)

        for invalid in ("opening", "off_boundary", "nonfinite"):
            env = environment()
            if invalid == "opening":
                env.gripper.previous_intent = "open"
            elif invalid == "off_boundary":
                env.elapsed_steps = 1
            else:
                env.last["state"][0] = float("nan")

            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                PlacementCorrection(stride=2).start(env)

    def test_release_needs_continuous_support_and_opening_keeps_pose(self):
        env = environment()
        gate = PlacementCorrection(stride=2)
        requested = dict(arm_targets=[0.5] * 5, gripper_intent="open")

        with patch.object(gate, "translate", side_effect=lambda env, delta: gate.q + 0.01):
            action, paused = gate.command(env, requested)
            self.assertTrue(paused)
            self.assertEqual(action["gripper_intent"], "hold")

            for tick, support in ((1, 0.01), (2, 0.0), (3, 0.01), (4, 0.01)):
                env.elapsed_steps = tick
                env.last.update(step=tick, support_N=support)
                action, paused = gate.command(env, requested)
                self.assertEqual(action["gripper_intent"], "hold")

            for tick in (5, 6):
                env.elapsed_steps = tick
                env.last["step"] = tick
                action, paused = gate.command(env, requested)

            self.assertEqual(action["gripper_intent"], "open")
            self.assertNotEqual(action["arm_targets"], requested["arm_targets"])
            self.assertTrue(paused)
            self.assertEqual(gate.stage, "opening")
            fixed_pose = action["arm_targets"][:]

            env.elapsed_steps = 7
            env.last["step"] = 7
            env.settle_start = 7
            self.assertEqual(gate.command(env, requested)[0]["arm_targets"], fixed_pose)
            env.elapsed_steps = 8
            env.last["step"] = 8
            self.assertEqual(gate.command(env, requested), (requested, False))
            self.assertEqual(gate.stage, "done")

    def test_bounds_stop_without_opening_or_dragging_supported_piece(self):
        for mode in ("timeout", "travel_limit", "joint_limit", "supported_outside_destination"):
            with self.subTest(mode=mode):
                env = environment()
                gate = PlacementCorrection(stride=2)
                requested = dict(arm_targets=[0.5] * 5, gripper_intent="open")

                with patch.object(gate, "translate", side_effect=lambda env, delta: gate.q.copy()):
                    gate.command(env, requested)
                    env.elapsed_steps = 2

                    if mode == "timeout":
                        env.elapsed_steps = 202
                    elif mode == "travel_limit":
                        gate.travel_m = gate.config["max_travel_m"]
                    elif mode == "joint_limit":
                        env.limits = [(0.5, 1.0)] * 5
                    else:
                        env.last["support_N"] = 0.01
                        env.last["pieces"]["piece"]["pos"][0] = 0.01

                    action, paused = gate.command(env, requested)
                    self.assertEqual(gate.failure, "placement_" + mode)
                    self.assertEqual(action["gripper_intent"], "hold")
                    self.assertTrue(paused)

    def test_ordinary_opening_and_carry_are_not_intercepted(self):
        env = environment()
        gate = PlacementCorrection(stride=2)
        carry = dict(arm_targets=[0.0] * 5, gripper_intent="hold")
        self.assertEqual(gate.command(env, carry), (carry, False))
        env.gripper.previous_intent = "open"
        opening = dict(arm_targets=[0.0] * 5, gripper_intent="open")
        self.assertEqual(gate.command(env, opening), (opening, False))
        self.assertEqual(gate.stage, "waiting")


    def test_jacobian_commands_are_bounded_and_only_read_the_world(self):
        env = environment()
        env.world.robot, env.world.client, env.world.tcp_link = 0, 0, 7
        env.world.arm_joints = list(range(5))
        physics = SimpleNamespace(
            getNumJoints=lambda *a, **k: 6,
            getJointInfo=lambda robot, j, **k: [None, None, None, j],
            getJointState=lambda *a, **k: [0.0],
            calculateJacobian=lambda *a, **k: (np.eye(3, 6), np.zeros((3, 6))),
        )
        env.runtime = SimpleNamespace(p=physics)
        gate = PlacementCorrection(2)
        gate.q = np.zeros(5)
        targets = gate.translate(env, np.array([1.0, 0.0, 0.0]))
        self.assertGreater(targets[0], 0)
        self.assertLessEqual(float(np.max(np.abs(targets))), np.radians(0.5) + 1e-12)
        np.testing.assert_array_equal(gate.q, np.zeros(5))

        for stride in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                PlacementCorrection(stride)
