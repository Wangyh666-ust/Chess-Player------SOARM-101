"""Check local target boundaries and observable controller handoffs."""
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from collections import deque
from contextlib import nullcontext

import numpy as np

from manipulation.dataset import build_index, EpisodeDataset, validate_windows
from manipulation.staged import StagedController, PlannerRoutes
from manipulation.tests.test_pipeline import collection, label_goals
from manipulation.tests.test_training_adapter import structured_episode
from manipulation.training_adapter import TrainingAdapter, encode_history_step
from robot_calibration.records import read_json


class Actor:
    sample_stride = 2

    def __init__(self, scope):
        self.control_scope = scope
        self.reset()

    def reset(self):
        self.tick = self.calls = 0

    def observe_action(self, observation, action):
        self.tick += 1

    def record_applied_action(self, action):
        self.applied = action

    def __call__(self, observation):
        self.tick += 1
        self.calls += 1
        intent = ("close" if self.calls < 3 else "hold") if self.control_scope == "grasp" else "open"
        return dict(arm_targets=[0.] * 5, gripper_intent=intent)


class Routes:
    def __call__(self, stage, observation):
        return [dict(q=[0.] * 5)]

    def duration(self, first, last, dt):
        return dt


class StagedTests(unittest.TestCase):
    def test_visual_handoff_requires_distinct_fresh_stable_captures(self):
        from manipulation.evaluate_visual_hybrid import VisualActor
        actor = VisualActor.__new__(VisualActor)
        actor.audit = []
        actor.reset()
        observation = dict(time_s=0., state=[0.] * 6, wrist_feedback=dict(
            captured_at_s=0., destination_error_board_m=[0., 0., .01],
            position_valid=True, orientation_valid=True, age_s=.1, confidence=.9))
        for _ in range(20):
            self.assertFalse(actor.ready_to_handoff(observation))
        for stamp in (.1, .2, .3):
            observation["time_s"] = stamp + .1
            observation["wrist_feedback"]["captured_at_s"] = stamp
            ready = actor.ready_to_handoff(observation)
        self.assertTrue(ready)
        observation["wrist_feedback"]["age_s"] = .3
        self.assertFalse(actor.ready_to_handoff(observation))
        self.assertEqual(len(actor.readiness), 0)

    def test_grasp_readiness_blocks_premature_transport(self):
        controller = self.controller()
        observation = dict(state=[0.] * 5 + [.7])
        controller._enter("grasp", observation)
        actor = controller.actors["grasp"]
        with patch.object(controller, "_visible", return_value=True):
            actor.ready_to_handoff = lambda obs: False
            for _ in range(10):
                self.assertIsNotNone(controller(observation))
                self.assertEqual(controller.stage, "grasp")
            actor.ready_to_handoff = lambda obs: True
            for _ in range(2):
                controller(observation)
            self.assertEqual(controller.stage, "carry")

    def test_planner_preserves_observed_tilt_and_rejects_unknown_orientation(self):
        from scipy.spatial.transform import Rotation
        from manipulation.wrist_feedback import camera_measurement, relative_feedback
        planner = PlannerRoutes.__new__(PlannerRoutes)
        planner.world = SimpleNamespace(case={"target_key": "piece"})
        planner.snapshot = {"piece": {"pos": [0., 0., 0.], "quat": [0, 0, 0, 1]}}
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler('y', 9, degrees=True).as_matrix()
        pose[:3, 3] = [.1, .2, .03]
        context = dict(robot_from_board=np.eye(4).tolist(), destination_xyz_m=[.3, .1, 0])
        packet = camera_measurement(pose, np.eye(4), 1., 1.08, .9, orientation_known=True)
        feedback = relative_feedback(packet, 1.1, np.eye(4), context)
        observation = dict(time_s=1.1, wrist_feedback=feedback, task_context=context)
        planner._update_target(observation)
        np.testing.assert_allclose(planner.snapshot['piece']['pos'], pose[:3, 3])
        np.testing.assert_allclose(Rotation.from_quat(planner.snapshot['piece']['quat']).as_matrix(), pose[:3, :3])

        packet['orientation_known'] = False
        observation['wrist_feedback'] = relative_feedback(packet, 1.1, np.eye(4), context)
        with self.assertRaisesRegex(ValueError, 'full wrist orientation'):
            planner._update_target(observation)

    def controller(self, **options):
        config = read_json(Path(__file__).parents[1] / "configs/staged.json")
        config.update(stage_timeout_s=2, arrival_dwell_s=.1, grasp_hold_s=.2, release_settle_s=.2)
        return StagedController(Actor("grasp"), Actor("place"), Routes(), .1, .7,
                                [[-2, 2]] * 5, config, opening_ramp_s=.2, **options)

    def test_nominal_lowering_uses_the_checked_suffix_and_never_its_opening(self):
        planner = PlannerRoutes.__new__(PlannerRoutes)
        nodes = [dict(q=[0.] * 5, phase=phase) for phase in ("lift", "transfer", "lower", "open")]
        planner.runtime = SimpleNamespace(rebuild=lambda *args: dict(suffix=nodes))
        planner.world = SimpleNamespace(case={"target_key": "piece"})
        planner.geometry = SimpleNamespace(reset=lambda *args: None)
        planner.kin, planner.snapshot, planner.config = None, {}, {}
        planner.plan = dict(approach_config={}, home_q=[0.] * 5, g_open=.7)
        planner.hover_m = .03
        observation = dict(state=[0.] * 6)

        with patch.object(planner, "_update_target"), patch.object(planner, "_fit_contact_position"), \
                patch("manipulation.grasp_planning.installed", return_value=nullcontext()):
            planner.planner_lowering = False
            self.assertEqual(planner("carry", observation), nodes[:2])

            planner.planner_lowering = True
            self.assertEqual(planner("carry", observation), nodes[:3])
            nodes.pop(2)
            with self.assertRaisesRegex(ValueError, "no checked lowering"):
                planner("carry", observation)

    def test_lowering_holds_the_grasp_and_hands_off_only_after_measured_arrival(self):
        controller = self.controller(place_correction_limit_rad=np.radians(2))

        class LoweringRoutes(Routes):
            def __call__(self, stage, observation):
                return [dict(q=[0.] * 5, phase="transfer"), dict(q=[.01] * 5, phase="lower")]

        controller.planner = LoweringRoutes()
        observation = dict(state=[0.] * 5 + [.7])
        controller._enter("carry", observation)

        with patch.object(controller, "_visible", return_value=True):
            for _ in range(20):
                action = controller(observation)
                self.assertIsNotNone(action)
                self.assertEqual([a.tick for a in controller.actors.values()], [controller.tick] * 2)
                if controller.stage == "release":
                    break
                self.assertEqual(action["gripper_intent"], "hold")
                self.assertEqual(controller.actors["place"].calls, 0)
                observation["state"][:5] = action["arm_targets"]

        self.assertIn("lower", controller.ownership)
        self.assertEqual(controller.actors["place"].calls, 1)
        np.testing.assert_allclose(controller.release_targets, [.01] * 5)

    def test_final_correction_bound_stops_place_without_narrowing_grasp(self):
        for stage, stopped in (("place", True), ("grasp", False)):
            controller = self.controller(place_correction_limit_rad=np.radians(2))
            observation = dict(state=[.1] * 5 + [.7])
            controller._enter(stage, observation)
            with patch.object(Actor, "__call__", return_value=dict(
                    arm_targets=[.2] * 5, gripper_intent="hold")):
                action = controller(observation)
            self.assertEqual(action is None, stopped)
            if stopped:
                self.assertIn("displacement bound", controller.failure)

        with self.assertRaisesRegex(ValueError, "Place correction bound"):
            self.controller(place_correction_limit_rad=float("nan"))

    def test_progress_actor_gets_one_explicit_handoff_without_losing_history(self):
        from manipulation.training_adapter import HANDOFF_PROGRESS

        class ProgressActor(Actor):
            statistics = {"handoff_progress": HANDOFF_PROGRESS}

            def reset(self):
                super().reset()
                self.handoff_ticks = []

            def begin_placement(self, observation):
                self.handoff_ticks.append(self.tick)

            def __call__(self, observation):
                if len(self.handoff_ticks) != 1:
                    raise ValueError("Missing or repeated handoff")
                return super().__call__(observation)

        base = self.controller()
        grasp, place, planner = Actor("grasp"), ProgressActor("place"), Routes()
        args = (grasp, place, planner, .1, .7, [[-2, 2]] * 5, base.config)

        with self.assertRaisesRegex(ValueError, "requires planner lowering"):
            StagedController(*args, opening_ramp_s=.2)

        planner.planner_lowering = True
        controller = StagedController(*args, opening_ramp_s=.2)
        with patch.object(controller, "_visible", return_value=True):
            for _ in range(50):
                if controller(dict(state=[0.] * 5 + [.7])) is None:
                    break
                self.assertEqual([grasp.tick, place.tick], [controller.tick] * 2)

        self.assertEqual(controller.stage, "done")
        event = next(row for row in controller.transitions if row["to_stage"] == "place")
        self.assertEqual(place.handoff_ticks, [round(event["time_s"] / .1)])

    def test_handoffs_keep_both_clocks_and_planner_ownership(self):
        controller = self.controller()
        observation = dict(state=[0.] * 5 + [.7])
        with patch.object(controller, "_visible", return_value=True):
            for _ in range(50):
                action = controller(observation)
                if action is None:
                    break
                self.assertEqual([actor.tick for actor in controller.actors.values()], [controller.tick] * 2)

        self.assertEqual(controller.stage, "done")
        self.assertIsNone(controller.failure)
        self.assertEqual([r['to_stage'] for r in controller.transitions],
                         ["grasp", "carry", "place", "release", "retreat", "done"])
        self.assertTrue(all(round(r['time_s'] / .1) % 2 == 0 for r in controller.transitions))
        # This fake place actor requests release immediately; its proposed arm
        # command is replaced before execution, so no tick is place-owned.
        self.assertEqual(set(controller.ownership), {"approach", "grasp", "carry", "release", "retreat"})
        self.assertEqual(controller.actors['place'].calls, 1)
        times = {row['to_stage']: row['time_s'] for row in controller.transitions}
        self.assertGreaterEqual(times['retreat'] - times['release'],
                                controller.opening_ramp_s + controller.config['release_settle_s'])

    def test_release_latches_measured_pose_and_waits_for_opening_and_feedback(self):
        controller = self.controller()
        observation = dict(state=[.1] * 5 + [.7])
        controller._enter('place', observation)
        with patch.object(controller, '_visible', return_value=False):
            first = controller(observation)
            self.assertEqual(first, dict(arm_targets=[.1] * 5, gripper_intent='open'))
            self.assertEqual(controller.actors['place'].applied, first)
            for _ in range(8):
                # Measured arm movement cannot change the latched hold target.
                action = controller(dict(state=[.2] * 5 + [.7]))
                self.assertEqual(action, first)
            self.assertEqual(controller.stage, 'release')
            self.assertEqual(controller.actors['place'].calls, 1)
            self.assertEqual([a.tick for a in controller.actors.values()], [controller.tick] * 2)

        with patch.object(controller, '_visible', return_value=True):
            for _ in range(3):
                controller(observation)
        self.assertIn(controller.stage, ('retreat', 'done'))

    def test_missing_feedback_times_out_without_act_or_handoff(self):
        controller = self.controller()
        with patch.object(controller, "_visible", return_value=False):
            for _ in range(30):
                if controller(dict(state=[0.] * 5 + [.7])) is None:
                    break
        self.assertEqual(controller.failure, "approach_timeout")
        self.assertEqual(controller.actors["grasp"].calls, 0)
        self.assertEqual(controller.transitions, [])

    def test_planning_and_local_bounds_stop_before_issue(self):
        controller = self.controller()
        controller.planner = lambda *args: [dict(q=[float('nan')] * 5)]
        self.assertIsNone(controller(dict(state=[0.] * 6)))
        self.assertIn("invalid joint", controller.failure)
        self.assertEqual(controller.tick, 0)

        controller = self.controller()
        controller._enter("grasp", dict(state=[1.] * 5 + [.7]))
        self.assertIsNone(controller(dict(state=[1.] * 5 + [.7])))
        self.assertIn("displacement bound", controller.failure)
        self.assertEqual(controller.tick, 0)

    def test_targets_stay_local_but_history_keeps_planner_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            root, goals = Path(directory) / 'episodes', Path(directory) / 'goals.json'
            episode = structured_episode('one', 'game', 0)
            for row, phase in zip(episode['samples'], ['descend', 'source', 'hold', 'transfer', 'lower']):
                row['phase'] = phase
            collection(root, [episode])
            label_goals(root, goals)
            index = build_index(root, goals, horizon=3, sample_stride=2, control_scope='grasp')
            self.assertEqual([(w['start'], w['stop']) for w in index['windows']], [(2, 3)])
            dataset = EpisodeDataset(root, index, include_images=False)
            adapter = TrainingAdapter.fit(dataset, history_size=3)
            self.assertEqual(adapter[0]['history_valid'].tolist(), [False, True, True])
            self.assertEqual(adapter[0]['action_valid'].tolist(), [True, False, False])
            broken = copy.deepcopy(index)
            broken['windows'][0]['stop'] = 5
            with self.assertRaisesRegex(ValueError, 'local control stage'):
                validate_windows(broken, dataset.episodes)

            del episode['samples'][0]['phase']
            root = Path(directory) / 'missing-phase'
            goals = Path(directory) / 'missing-goals.json'
            collection(root, [episode])
            label_goals(root, goals)
            with self.assertRaisesRegex(ValueError, 'phase labels'):
                build_index(root, goals, control_scope='grasp')

    def test_place_targets_end_at_first_release_and_legacy_indexes_still_load(self):
        with tempfile.TemporaryDirectory() as directory:
            root, goals = Path(directory) / 'episodes', Path(directory) / 'goals.json'
            episode = structured_episode('one', 'game', 0)
            for row, phase, intent in zip(episode['samples'],
                    ['lower', 'support', 'open', 'settle_board', 'settle_board'],
                    ['hold', 'hold', 'open', 'open', 'open']):
                row.update(phase=phase, gripper_intent=intent)
            collection(root, [episode])
            label_goals(root, goals)
            index = build_index(root, goals, horizon=5, control_scope='place')
            self.assertTrue(index['release_handoff'])
            self.assertEqual([(w['start'], w['stop']) for w in index['windows']], [(0, 3), (1, 3), (2, 3)])
            data = EpisodeDataset(root, index)

            bad = copy.deepcopy(index)
            bad['windows'][0]['stop'] = 5
            with self.assertRaisesRegex(ValueError, 'release handoff'):
                validate_windows(bad, data.episodes)
            del bad['release_handoff']  # Legacy place indexes included opening/settling.
            validate_windows(bad, data.episodes)

            # A phase can begin between command boundaries. Keep the original
            # command grid so the last, first-release command is not skipped.
            for row, phase, intent in zip(episode['samples'],
                    ['transfer', 'lower', 'support', 'support', 'open'],
                    ['hold', 'hold', 'hold', 'hold', 'open']):
                row.update(phase=phase, gripper_intent=intent)
            second, second_goals = Path(directory) / 'offset', Path(directory) / 'offset-goals.json'
            collection(second, [episode])
            label_goals(second, second_goals)
            index = build_index(second, second_goals, horizon=5, sample_stride=2, control_scope='place')
            self.assertEqual([(w['start'], w['stop']) for w in index['windows']], [(2, 5), (4, 5)])
            EpisodeDataset(second, index)

    def test_contact_estimate_is_bounded_and_only_changes_query_pose(self):
        planner = PlannerRoutes.__new__(PlannerRoutes)
        planner.world = SimpleNamespace(case={"target_key": "piece"})
        planner.snapshot = {"piece": {"pos": [0., 0., 0.], "quat": [0, 0, 0, 1]}}
        planner.pose_adjustment_m = .003
        planner.pose_estimates = []

        class Geometry:
            def reset(self, *args):
                pass

            def jaw(self, q, g, side):
                point = [0.] * 9
                xyz = planner.snapshot["piece"]["pos"]
                point[8] = xyz[0] + .001 if side == "fixed" else xyz[1] - .001
                return point

        planner.geometry = Geometry()
        # A tilted noisy estimate starts below the board. Correct only its
        # planning translation while satisfying both jaw and board geometry.
        planner._board_gap = lambda: planner.snapshot['piece']['pos'][2] - .001
        observation = dict(state=[0.] * 6, time_s=1.)
        planner._fit_contact_position(observation)
        self.assertLess(np.linalg.norm(planner.snapshot["piece"]["pos"]), .003)
        self.assertLess(max(abs(v) for v in planner.pose_estimates[-1]["jaw_gaps_m"]), .00005)
        self.assertGreaterEqual(planner.pose_estimates[-1]['board_gap_m'], -.00005)
        np.testing.assert_allclose(planner.pose_estimates[-1]["wrist_position_m"], [0, 0, 0])

        planner.snapshot["piece"]["pos"] = [.1, .1, 0.]
        with self.assertRaisesRegex(ValueError, "bounded contact estimate"):
            planner._fit_contact_position(observation)
        self.assertEqual(planner.snapshot["piece"]["pos"], [.1, .1, 0.])

        # Released pieces need no jaw contact: already-clear geometry stays put.
        planner.snapshot['piece']['pos'] = [.01, .01, .01]
        with patch('scipy.optimize.least_squares', return_value=SimpleNamespace(x=np.zeros(3), success=False)):
            planner._fit_contact_position(observation, held=False)
        np.testing.assert_allclose(planner.snapshot['piece']['pos'], [.01, .01, .01])
        self.assertIn('non-penetration only', planner.pose_estimates[-1]['assumption'])
        self.assertFalse(planner.pose_estimates[-1]['optimizer_converged'])

    def test_unrecognized_stage_is_rejected_before_motors(self):
        from manipulation.rollout import RolloutEnv
        env = RolloutEnv.__new__(RolloutEnv)
        env.done = False
        with self.assertRaisesRegex(ValueError, "supervisor stage"):
            env.step({}, control_stage="invented")

    def test_external_commands_keep_causal_sample_grid_and_timer(self):
        from manipulation.act_policy import PolicyRunner
        from manipulation.tests.test_temporal import make_dataset
        with tempfile.TemporaryDirectory() as directory:
            adapter = TrainingAdapter.fit(make_dataset(directory), history_size=3)
            runner = PolicyRunner.__new__(PolicyRunner)
            runner.model = SimpleNamespace(history_size=3)
            runner.sample_stride = 2
            runner.statistics = adapter.statistics
            runner.reset()
            runner.pending = deque(["obsolete prediction"])
            for tick in range(3):
                runner.observe_action(dict(state=[float(tick)] * 6),
                                      dict(arm_targets=[float(tick)] * 5, gripper_intent='hold'))
            expected = encode_history_step([2.] * 6, dict(arm_targets=[0.] * 5, gripper_intent='hold'), adapter.statistics)
            np.testing.assert_allclose(runner.history[-1], expected)
            self.assertEqual(runner.tick, 3)
            self.assertEqual(runner.intent_started_tick, 0)
            self.assertFalse(runner.pending)

            # A residual replaces the executed command at the same tick, so the
            # next sampled history must contain the correction, not ACT's proposal.
            applied = dict(arm_targets=[.25] * 5, gripper_intent='hold')
            runner.record_applied_action(applied)
            self.assertEqual(runner.history_action, applied)
            runner.observe_action(dict(state=[3.] * 6), dict(arm_targets=[3.] * 5, gripper_intent='hold'))
            runner.observe_action(dict(state=[4.] * 6), dict(arm_targets=[4.] * 5, gripper_intent='hold'))
            np.testing.assert_allclose(runner.history[-1], encode_history_step([4.] * 6, applied, adapter.statistics))
            with self.assertRaisesRegex(ValueError, 'last arm target'):
                runner.record_applied_action(dict(arm_targets=[0.] * 5, gripper_intent='open'))
