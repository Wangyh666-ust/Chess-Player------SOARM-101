"""The separate approach must keep geometry guards and bounded contact entry."""

import copy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from manipulation.grasp_planning import checked_edge, installed, joint_samples, plan, validate_config
from robot_calibration.records import read_json


class GraspPlanningTests(unittest.TestCase):
    def setUp(self):
        self.config = read_json(Path(__file__).parents[1] / "configs/grasp_planning.json")

    def test_bounded_search_and_interpolation(self):
        validate_config(self.config)

        for key, value in (("clearance_margin_m", 0), ("opening_increments_rad", [float("nan")]),
                           ("retreat_offsets_m", [0.02]), ("joint_sample_deg", 1),
                           ("minimum_hover_m", .05), ("withdrawal_rise_m", .008)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_config(dict(self.config, **{key: value}))

        samples = np.array(joint_samples([0] * 5, [0.1] * 5, .25))
        np.testing.assert_allclose(samples[[0, -1]], [[0] * 5, [.1] * 5])
        self.assertLessEqual(np.degrees(np.abs(np.diff(samples, axis=0))).max(), .25 + 1e-9)
        self.assertFalse(plan(None, {"hover_m": .01}, {}, self.config)["ok"])

    def test_optional_adapter_restores_planner_after_failure(self):
        class Planner:
            _plan_impl = object()

        original = Planner._plan_impl
        module = SimpleNamespace(ResidentPlanner=Planner)
        exit_function = object()
        exit_modules = {name: SimpleNamespace(plan_exit=exit_function) for name in
                        ("release_planner_bound_v1", "stage_routes_bound_v3", "staged_runner_v2")}
        imports = dict(exit_modules, resident_planner_staged_v2=module,
                       tilt_ik_v1=SimpleNamespace(solve_pose=None, pose_fk=None),
                       tilt_route_base_v1=SimpleNamespace(), pybullet=SimpleNamespace())

        with patch.dict("sys.modules", imports):
            with self.assertRaisesRegex(RuntimeError, "collection failed"):
                with installed(self.config):
                    self.assertIsNot(Planner._plan_impl, original)
                    self.assertTrue(all(m.plan_exit is not exit_function for m in exit_modules.values()))
                    raise RuntimeError("collection failed")

            self.assertIs(Planner._plan_impl, original)
            self.assertTrue(all(m.plan_exit is exit_function for m in exit_modules.values()))

    def test_contact_entry_does_not_disable_collision_or_penetration_checks(self):
        state = dict(gap=.006, ok=True, table_checks=0)

        def pose(_kin, q):
            result = np.eye(4)
            result[0, 3] = q[0]
            return result

        def table(_world, _q):
            state["table_checks"] += 1

        geometry = SimpleNamespace(
            check=lambda *args: dict(ok=state["ok"], reason="neighbour collision"),
            jaw=lambda *args: [0] * 8 + [state["gap"]],
        )
        world = SimpleNamespace(case={"target_key": "piece"}, robot=0, client=0,
                                board=1, table=2, bodies={"piece": 3},
                                link_index={"gripper_link": 0, "fixed_jaw_collision": 1,
                                            "moving_jaw_so101_v1_link": 2})
        physics = SimpleNamespace(
            getNumJoints=lambda *args, **kw: 3,
            getJointInfo=lambda robot, i, **kw: [0] * 16 + [-1 if i == 0 else 0],
            getClosestPoints=lambda *args, **kw: state.get("obstacle_points", []),
        )
        planner = SimpleNamespace(w=world, p=physics,
                                  geo=geometry, kin=None, _pose_fk=pose,
                                  _base=SimpleNamespace(_table_check=table))
        snapshot = {"piece": {"pos": [0, 0, 0], "quat": [0, 0, 0, 1]}}
        first, last = [0] * 5, [.006, 0, 0, 0, 0]
        before = copy.deepcopy(snapshot)
        self.assertTrue(checked_edge(planner, first, last, .2, snapshot, self.config))
        self.assertGreater(state["table_checks"], 0)
        self.assertEqual(before, snapshot)

        state["gap"] = .0001
        with self.assertRaisesRegex(RuntimeError, "gap"):
            checked_edge(planner, first, last, .2, snapshot, self.config)

        self.assertTrue(checked_edge(planner, first, last, .2, snapshot, self.config, engaging=True))
        state["gap"] = -.001
        with self.assertRaisesRegex(RuntimeError, "gap"):
            checked_edge(planner, first, last, .2, snapshot, self.config, engaging=True)

        state.update(gap=.006, ok=False)
        with self.assertRaisesRegex(RuntimeError, "full-robot"):
            checked_edge(planner, first, last, .2, snapshot, self.config, engaging=True)

        state["ok"] = True
        with self.assertRaisesRegex(RuntimeError, "displacement bound"):
            checked_edge(planner, first, [.02, 0, 0, 0, 0], .2, snapshot, self.config, engaging=True)

        state["obstacle_points"] = [[0, 0, 0, 1, 0, 0, 0, 0, .004]]
        with self.assertRaisesRegex(RuntimeError, "gripper clearance to board"):
            checked_edge(planner, first, last, .2, snapshot, self.config, engaging=True)
