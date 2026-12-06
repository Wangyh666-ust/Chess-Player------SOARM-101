"""Offline planner + local ACT controller, using observable handoff conditions.

Planning uses a separate static query world. The moving world's contacts and
piece poses are reserved for scoring; they never decide these handoffs. Wrist
poses currently come from the explicitly synthetic proxy, not a real estimator.
"""

import copy
from collections import deque
import math

import numpy as np

from manipulation.wrist_feedback import feedback_features


class PlannerRoutes:
    """Reuse the frozen collision/IK planner from measured joints and wrist poses.

    Initial neighbours come from the query's known board layout. Later target
    positions and full orientations come from wrist feedback. This remains an
    offline sensor approximation, not a calibrated hardware planner.
    """

    def __init__(self, runtime, query, plan, urdf, initial_state, pose_adjustment_m=.003,
                 planner_lowering=False):
        self.runtime = runtime
        if type(planner_lowering) is not bool:
            raise ValueError("Planner lowering must be a Boolean")
        self.planner_lowering = planner_lowering
        if not math.isfinite(pose_adjustment_m) or pose_adjustment_m <= 0:
            raise ValueError("Pose adjustment bound must be positive")
        self.pose_adjustment_m = pose_adjustment_m
        self.pose_estimates = []
        self.config = copy.deepcopy(query)
        self.plan = copy.deepcopy(plan)
        self.world = runtime.QueryWorld(self.config, self.config["case"],
                                        initial_state[:5], initial_state[5])
        self.kin = runtime.Robot(str(urdf))
        self.geometry = runtime.Geometry(self.world)
        self.snapshot = self.world.snapshot()
        self.world.plan_audits = []
        self.world.cfg["_runtime_reselect"] = True
        self.hover_m = float(plan["nominal"]["choice"]["hover_m"])

        from resident_planner_staged_v2 import ResidentPlanner
        self.resident = ResidentPlanner(deps={"kin": lambda _: self.kin})
        self.resident.w, self.resident.geo = self.world, self.geometry

    def close(self):
        """Dispose only of the static planning world."""
        self.world.close()

    def _update_target(self, observation):
        """Reconstruct bottom-centre position from the public wrist interface."""
        feedback = observation["wrist_feedback"]
        feedback_features(feedback, observation["time_s"])

        if not feedback["position_valid"]:
            raise ValueError("Planner handoff requires fresh confident wrist position")
        if not feedback.get("orientation_valid", False):
            raise ValueError("Planner handoff requires fresh confident full wrist orientation")

        context = observation["task_context"]
        rotation = np.asarray(context["robot_from_board"])[:3, :3]
        position = (np.asarray(context["destination_xyz_m"])
                    + rotation @ np.asarray(feedback["destination_error_board_m"]))
        key = self.world.case["target_key"]
        target = copy.deepcopy(self.snapshot[key])
        target["pos"] = position.tolist()

        target["quat"] = list(feedback["piece_quaternion_robot_xyzw"])

        if "retreat_wrist_samples" in observation:
            from manipulation.retreat_feedback import mean_pose

            target["pos"], target["quat"] = mean_pose(
                observation["retreat_wrist_samples"], observation["time_s"], context,
            )

        self.snapshot[key] = target

    def _fit_contact_position(self, observation, held=True):
        """Constrain a noisy wrist position by measured jaw and board geometry.

        When held, this assumes bilateral contact after the hold command. After
        release, only non-penetration is imposed; contacts are not assumed. It is an
        estimate, not a grasp-success signal. The estimated piece must also stay
        outside the board; otherwise two jaw gaps leave its height ambiguous.
        Only the static query pose changes;
        physical execution/scoring still detects a missed grasp or collision.
        """
        from scipy.optimize import least_squares

        q, g = observation["state"][:5], observation["state"][5]
        key = self.world.case["target_key"]
        original = np.array(self.snapshot[key]["pos"])
        bound = self.pose_adjustment_m

        def residual(offset):
            self.snapshot[key]["pos"] = (original + offset).tolist()
            self.geometry.reset(self.world.case, self.snapshot, q, g)
            points = [self.geometry.jaw(q, g, side) for side in ("fixed", "moving")]
            gaps = [point[8] if point is not None else .05 for point in points]
            board_gap = self._board_gap()
            # Contacts dominate; the weak positional prior picks the smallest
            # correction among otherwise underdetermined translations.
            errors = gaps if held else [min(0., gap) for gap in gaps]
            return ([gap / 1e-5 for gap in errors] + [min(0., board_gap) / 1e-5]
                    + (offset / bound).tolist())

        fit = least_squares(residual, np.zeros(3), bounds=(-bound, bound),
                            diff_step=1e-3, max_nfev=60)
        values = residual(fit.x)
        errors = [value * 1e-5 for value in values[:2]]
        points = [self.geometry.jaw(q, g, side) for side in ("fixed", "moving")]
        gaps = [point[8] if point is not None else .05 for point in points]
        board_gap = self._board_gap()
        audit = dict(time_s=observation["time_s"], wrist_position_m=original.tolist(),
                     adjustment_m=fit.x.tolist(), jaw_gaps_m=gaps,
                     wrist_quaternion_robot_xyzw=list(self.snapshot[key]["quat"]),
                     board_gap_m=board_gap, optimizer_converged=bool(fit.success),
                     assumption=("bilateral contact" if held else "released piece; non-penetration only")
                     + "; observed orientation; translation-only estimate")
        self.pose_estimates.append(audit)

        # The solver can exhaust its iteration budget after finding a feasible
        # estimate. Acceptance depends on finite, independently rechecked geometry
        # and the distance bound, not on minimizing the weak prior to convergence.
        if (not np.isfinite([*fit.x, *gaps, board_gap]).all()
                or np.linalg.norm(fit.x) > bound
                or max(abs(v) for v in errors) > .00005 or board_gap < -.00005):
            self.snapshot[key]["pos"] = original.tolist()
            raise ValueError("Wrist/gripper geometry cannot establish a bounded contact estimate")

    def _board_gap(self):
        """Signed estimated piece/board separation in the static query world."""
        import pybullet as p

        points = p.getClosestPoints(self.world.bodies[self.world.case["target_key"]],
                                     self.world.board, distance=.05,
                                     physicsClientId=self.world.client)
        return min((point[8] for point in points), default=.05)

    def __call__(self, stage, observation):
        """Plan approach, held transit, or empty retreat; no physics stepping."""
        runtime = self.runtime
        q, g = observation["state"][:5], observation["state"][5]
        key = self.world.case["target_key"]

        if stage != "approach":
            self._update_target(observation)

        self.geometry.reset(self.world.case, self.snapshot, q, g)

        if stage == "approach":
            from manipulation.grasp_planning import checked_edge

            # Reuse the original separated descent/contact-entry route, with a
            # fresh checked bridge from the measured starting joints. The static
            # query world was just set to those joints, not the moving world.
            nodes = self.resident.bridge(self.world, self.config, self.world.case,
                                         self.snapshot, self.plan)
            config = self.plan.get("approach_config")
            if config is None:
                raise ValueError("Staged approach needs a separated-contact plan")

            previous = self.plan["home_q"]
            for node in self.plan["prefix"]:
                checked_edge(self.resident, previous, node["q"], self.plan["g_open"],
                             self.snapshot, config, engaging=node["phase"] == "source")
                nodes.append(copy.deepcopy(node))
                previous = node["q"]
            return nodes

        if stage == "carry":
            from manipulation.grasp_planning import installed

            self._fit_contact_position(observation)

            # Transit planning also previews the later withdrawal. Keep the same
            # fixed-finger exit geometry here and at the actual release handoff.
            with installed(self.plan["approach_config"]):
                planned = runtime.rebuild(
                    self.world, self.geometry, self.kin, self.snapshot, q, g,
                    self.plan["home_q"], self.plan["g_open"], self.hover_m, True,
                )
            # The checked suffix already contains nominal lowering. Keeping it
            # avoids inventing a new bridge from measured hover joints to a
            # separately generated descent. ACT then starts near the board.
            phases = ("lift", "transfer", "lower") if self.planner_lowering else ("lift", "transfer")
            nodes = [node for node in planned["suffix"] if node["phase"] in phases]
            if self.planner_lowering and not any(node["phase"] == "lower" for node in nodes):
                raise ValueError("Planner returned no checked lowering route")
            return nodes

        if stage == "retreat":
            from manipulation.grasp_planning import installed

            self._fit_contact_position(observation, held=False)

            # Keep the fixed-finger withdrawal used by the expert. Its full
            # geometry checks still run against the wrist-estimated target.
            with installed(self.plan["approach_config"]):
                planned = runtime.plan_exit(
                    self.world, self.geometry, self.kin, self.snapshot, q, g,
                    self.plan["g_open"], self.config["safe_home_q"], runtime.route,
                )
            return [*planned["exit"], *planned["home"]]

        raise ValueError("Unknown planner stage")

    def duration(self, first, last, dt):
        """Use the existing expert's Cartesian/joint interpolation speed bounds."""
        distance = np.linalg.norm(self.runtime.pose_fk(self.kin, first)[:3, 3]
                                  - self.runtime.pose_fk(self.kin, last)[:3, 3])
        angle = np.max(np.abs(np.asarray(first) - last))
        return 1.5 * max(distance / .015, angle / .3, dt)


class StagedController:
    """Approach → local grasp → carry → local place → release → retreat.

    Both actors observe every issued command, including planner commands. Only
    the active actor predicts; queued chunks are discarded on loss of control.
    Stage transitions occur on a shared command boundary. A handoff is permission
    to try the next stage, never evidence of a successful physical transfer.
    """

    def __init__(self, grasp, place, planner, dt_s, opening_rad, limits, config,
                 opening_ramp_s, release_readiness=None, place_correction_limit_rad=None,
                 fuse_retreat_wrist=False, reacquire_retreat_wrist=False, supervise_grasp=False):
        if grasp is place or grasp.control_scope != "grasp" or place.control_scope != "place":
            raise ValueError("Need separate grasp and place ACT checkpoints")

        if grasp.sample_stride != place.sample_stride:
            raise ValueError("Local actors must share one command sampling grid")

        required = {"stage_timeout_s", "joint_tolerance_rad", "arrival_dwell_s",
                    "grasp_hold_s", "release_settle_s", "opening_tolerance_rad",
                    "max_local_joint_delta_rad", "pose_adjustment_m"}
        if set(config) != required or any(
            type(v) not in (int, float) or not math.isfinite(v) or v <= 0
            for v in config.values()
        ):
            raise ValueError("Invalid staged-controller bounds")

        if not math.isfinite(dt_s) or dt_s <= 0 or not math.isfinite(opening_rad):
            raise ValueError("Invalid controller period or opening")
        if not math.isfinite(opening_ramp_s) or opening_ramp_s <= 0:
            raise ValueError("Opening ramp must bound the full configured jaw travel")

        limits = np.asarray(limits, dtype=float)
        if limits.shape != (5, 2) or not np.isfinite(limits).all() or np.any(limits[:, 0] >= limits[:, 1]):
            raise ValueError("Expected five ordered joint limits")

        self.actors = {"grasp": grasp, "place": place}
        self.planner, self.dt, self.opening = planner, dt_s, opening_rad
        self.handoff_progress = getattr(place, "statistics", {}).get("handoff_progress") is not None

        if self.handoff_progress and not getattr(planner, "planner_lowering", False):
            raise ValueError("Progress-aware placement ACT requires planner lowering")

        self.limits, self.config = limits, dict(config)
        self.place_correction_limit_rad = place_correction_limit_rad
        if place_correction_limit_rad is not None and (
                not math.isfinite(place_correction_limit_rad)
                or not 0 < place_correction_limit_rad <= config["max_local_joint_delta_rad"]):
            raise ValueError("Place correction bound must be positive and no larger than the local joint bound")
        self.opening_ramp_s = opening_ramp_s
        if type(fuse_retreat_wrist) is not bool:
            raise ValueError("Retreat fusion must be a Boolean")
        self.fuse_retreat_wrist = fuse_retreat_wrist
        if type(reacquire_retreat_wrist) is not bool or (reacquire_retreat_wrist and not fuse_retreat_wrist):
            raise ValueError("Retreat reacquisition requires wrist fusion and a Boolean flag")
        self.reacquire_retreat_wrist = reacquire_retreat_wrist
        if type(supervise_grasp) is not bool:
            raise ValueError("Grasp supervision must be a Boolean")
        self.supervise_grasp = supervise_grasp
        self.stride = grasp.sample_stride
        from manipulation.release_readiness import ReleaseReadiness
        self.release_gate = ReleaseReadiness(release_readiness) if release_readiness is not None else None
        self.reset()

    def reset(self):
        """Reset once per transfer, not between local stages."""
        for actor in self.actors.values():
            actor.reset()

        self.stage = "approach"
        self.tick = self.stage_start = 0
        self.route = None
        self.planned_phase = None
        self.route_index = 0
        self.route_tick = 0
        self.arrival_ticks = self.hold_ticks = self.open_ticks = 0
        self.previous = None
        self.local_start = None
        self.release_targets = None
        self.release_wait_targets = None
        from manipulation.retreat_feedback import RetreatObservations
        self.retreat_window = RetreatObservations() if self.fuse_retreat_wrist else None
        self.retreat_samples = None
        self.retreat_retries = []
        self.retreat_retry_targets = None
        if self.release_gate is not None:
            self.release_gate.reset()
        self.failure = None
        self.transitions = []
        self.ownership = []
        self.grasp_openings = deque()
        self.grasp_closing = False
        self.grasp_supervision = []

    def _enter(self, stage, observation):
        self.transitions.append(dict(from_stage=self.stage, to_stage=stage,
                                     time_s=self.tick * self.dt, state=list(observation["state"])))
        self.stage, self.stage_start = stage, self.tick
        self.route = None
        self.planned_phase = None
        self.arrival_ticks = self.hold_ticks = self.open_ticks = 0
        self.local_start = np.asarray(observation["state"][:5])

        if stage == "place" and self.handoff_progress:
            self.actors["place"].begin_placement(observation)

    def _visible(self, observation):
        feedback = observation["wrist_feedback"]
        feedback_features(feedback, observation["time_s"])
        return feedback["position_valid"] and feedback.get("orientation_valid", False)

    def _planned_action(self, observation):
        """Interpolate checked nodes; finish only after measured arrival dwell."""
        if self.route is None:
            if self.retreat_retry_targets is not None:
                ready = self.retreat_window.observe(observation)
                if not ready or self.tick % self.stride:
                    return dict(arm_targets=self.retreat_retry_targets.tolist(), gripper_intent="open")
                self.retreat_samples = copy.deepcopy(self.retreat_window.samples)
            planner_observation = observation
            if self.stage == "retreat" and self.retreat_samples is not None:
                # Only the planner receives the fusion samples. ACT observes
                # the original causal feedback throughout the stationary hold.
                planner_observation = dict(observation, retreat_wrist_samples=self.retreat_samples)
            try:
                self.route = self.planner(self.stage, planner_observation)
            except RuntimeError as error:
                if not (self.reacquire_retreat_wrist and self.stage == "retreat"
                        and str(error).startswith("empty_return_no_plan:")
                        and len(self.retreat_retries) < 2):
                    raise
                if observation["time_s"] - self.retreat_window.started_at > 2.:
                    raise ValueError("Stationary retreat wrist observation timeout") from error
                self.retreat_retries.append(dict(time_s=observation["time_s"], failure=str(error),
                                                 samples=copy.deepcopy(self.retreat_samples)))
                if self.retreat_retry_targets is None:
                    self.retreat_retry_targets = np.asarray(observation["state"][:5]).copy()
                # Require a new pair captured after this failure. Preserve the
                # original observation deadline and joint-motion anchor.
                self.retreat_window.samples = []
                self.retreat_window.stable_since = observation["time_s"]
                self.retreat_samples = None
                return dict(arm_targets=self.retreat_retry_targets.tolist(), gripper_intent="open")
            if not self.route:
                raise ValueError("Planner returned an empty route")

            for node in self.route:
                q = np.asarray(node["q"], dtype=float)
                if q.shape != (5,) or not np.isfinite(q).all() or np.any(q < self.limits[:, 0] - 1e-6) or np.any(q > self.limits[:, 1] + 1e-6):
                    raise ValueError("Planner returned invalid joint targets")
                # Numerical IK/measurement round-off at a hard limit is not a
                # reason to send an out-of-range motor target. No larger error is repaired.
                node["q"] = np.clip(q, self.limits[:, 0], self.limits[:, 1]).tolist()

            self.route_index = self.route_tick = 0
            self.route_start = np.asarray(observation["state"][:5])

        self.planned_phase = self.route[self.route_index].get("phase")
        node = np.asarray(self.route[self.route_index]["q"])
        ticks = max(1, math.ceil(self.planner.duration(self.route_start, node, self.dt) / self.dt))
        self.route_tick += 1
        alpha = min(self.route_tick / ticks, 1.)
        blend = alpha * alpha * (3 - 2 * alpha)
        q = np.clip(self.route_start + blend * (node - self.route_start),
                    self.limits[:, 0], self.limits[:, 1])

        if self.route_tick >= ticks:
            if self.route_index + 1 < len(self.route):
                self.route_start = node
                self.route_index += 1
                self.route_tick = 0
            else:
                reached = np.max(np.abs(np.asarray(observation["state"][:5]) - node)) <= self.config["joint_tolerance_rad"]
                self.arrival_ticks = self.arrival_ticks + 1 if reached else 0

        return dict(arm_targets=q.tolist(), gripper_intent="hold" if self.stage == "carry" else "open")

    def _supervise_grasp(self, observation, action):
        # A stationary jaw is a timing gate, never proof of a grasp.
        requested = action["gripper_intent"]
        opening = float(observation["state"][5])
        if not math.isfinite(opening):
            raise ValueError("Invalid measured gripper opening")
        now = self.tick * self.dt
        dwell = self.config["arrival_dwell_s"]
        if self.grasp_closing:
            self.grasp_openings.append((now, opening))
            while len(self.grasp_openings) > 1 and self.grasp_openings[1][0] <= now - dwell:
                self.grasp_openings.popleft()
        stable = (bool(self.grasp_openings)
                  and now - self.grasp_openings[0][0] >= dwell - 1e-9
                  and max(g for _, g in self.grasp_openings) - min(g for _, g in self.grasp_openings)
                  <= self.config["opening_tolerance_rad"])
        applied = requested
        if requested == "open" and self.grasp_closing:
            applied = "hold" if self.previous["gripper_intent"] == "hold" else "close"
        elif requested == "hold" and not (self.grasp_closing and stable and self._visible(observation)):
            applied = "close"
        if applied == "close" and not self.grasp_closing:
            self.grasp_closing = True
            self.grasp_openings.append((now, opening))
        if applied != requested:
            action = dict(action, gripper_intent=applied)
            self.actors["grasp"].apply_grasp_intent(applied)
            self.grasp_supervision.append(dict(tick=self.tick, requested=requested,
                                               applied=applied, opening_rad=opening, stable=stable))
        return action

    def __call__(self, observation):
        """Return one action or stop with an explicit diagnostic reason."""
        if self.failure or self.stage == "done":
            return None

        if (self.tick - self.stage_start) * self.dt > self.config["stage_timeout_s"]:
            self.failure = f"{self.stage}_timeout"
            return None

        try:
            retreat_ready = False
            if self.stage == "release":
                elapsed = (self.tick - self.stage_start) * self.dt
                settled = elapsed >= self.opening_ramp_s + self.config["release_settle_s"]
                opened = self.open_ticks * self.dt >= self.config["release_settle_s"]
                if settled and opened:
                    retreat_ready = (self.retreat_window.observe(observation)
                                     if self.retreat_window is not None else self._visible(observation))

            # Only completed commands and measured feedback permit a handoff.
            if self.tick % self.stride == 0:
                if self.stage in ("approach", "carry", "retreat") and self.arrival_ticks * self.dt >= self.config["arrival_dwell_s"]:
                    target = {"approach": "grasp", "carry": "place", "retreat": "done"}[self.stage]
                    if target == "done" or self._visible(observation):
                        self._enter(target, observation)
                elif self.stage == "grasp" and self.hold_ticks * self.dt >= self.config["grasp_hold_s"] and self._visible(observation):
                    ready = getattr(self.actors["grasp"], "ready_to_handoff", None)
                    if ready is None or ready(observation):
                        self._enter("carry", observation)
                elif self.stage == "release":
                    # Measured opening tolerance alone can be reached before
                    # the command ramp ends. Budget its full configured travel
                    # before counting settling, without using simulator contacts.
                    if retreat_ready:
                        if self.retreat_window is not None:
                            self.retreat_samples = copy.deepcopy(self.retreat_window.samples)
                        self._enter("retreat", observation)

            if self.stage == "done":
                return None

            actor = self.actors.get(self.stage)
            if self.stage == "place" and self.release_wait_targets is not None:
                # After a veto the supervisor owns a stationary hold. It never
                # invents a lowering correction or replays ACT's queued opening.
                actor = None
                if self.tick % self.stride == 0:
                    elapsed = observation["time_s"] - self.release_gate.started_at
                    if elapsed > self.release_gate.config["timeout_s"]:
                        self.failure = "release_readiness_timeout"
                        return None
                    if self.release_gate.ready(observation):
                        self.release_targets = self.release_wait_targets.copy()
                        self._enter("release", observation)

                action = dict(arm_targets=self.release_wait_targets.tolist(),
                              gripper_intent="open" if self.stage == "release" else "hold")
            elif self.stage == "release":
                action = dict(arm_targets=self.release_targets.tolist(), gripper_intent="open")
            else:
                action = actor(observation) if actor else self._planned_action(observation)

            if self.stage == "grasp" and self.supervise_grasp:
                action = self._supervise_grasp(observation, action)

            if self.stage == "place" and action["gripper_intent"] == "open":
                # ACT requests release. The optional gate first requires fresh
                # stable wrist estimates while holding this measured arm pose.
                measured = np.asarray(observation["state"][:5], dtype=float)
                if (not np.isfinite(measured).all()
                        or np.any(measured < self.limits[:, 0] - 1e-6)
                        or np.any(measured > self.limits[:, 1] + 1e-6)):
                    raise ValueError("Invalid measured arm pose at release")
                measured = np.clip(measured, self.limits[:, 0], self.limits[:, 1])
                if self.release_gate is not None:
                    self.release_wait_targets = measured
                    self.release_gate.start(observation["time_s"])
                    action = dict(arm_targets=measured.tolist(), gripper_intent="hold")
                    actor.defer_release(measured)
                else:
                    self.release_targets = measured
                    action = dict(arm_targets=measured.tolist(), gripper_intent="open")
                    actor.record_applied_action(action)
                    self._enter("release", observation)
            q = np.asarray(action["arm_targets"], dtype=float)
            intent = action["gripper_intent"]
            if q.shape != (5,) or not np.isfinite(q).all() or np.any(q < self.limits[:, 0]) or np.any(q > self.limits[:, 1]):
                raise ValueError("Invalid staged joint target")

            local_limit = self.config["max_local_joint_delta_rad"]
            if actor is self.actors["place"] and self.place_correction_limit_rad is not None:
                local_limit = self.place_correction_limit_rad
            if actor and np.max(np.abs(q - self.local_start)) > local_limit:
                raise ValueError("Local ACT command exceeds its handoff displacement bound")

            if self.stage == "grasp" and intent == "open" and self.previous and self.previous["gripper_intent"] in ("close", "hold"):
                raise ValueError("Grasp actor attempted release before carry")

            for other in self.actors.values():
                if other is not actor:
                    other.observe_action(observation, action)

            self.hold_ticks = self.hold_ticks + 1 if intent == "hold" else 0
            opened = intent == "open" and abs(observation["state"][5] - self.opening) <= self.config["opening_tolerance_rad"]
            self.open_ticks = self.open_ticks + 1 if opened else 0
            self.previous = copy.deepcopy(action)
            waiting = self.stage == "place" and self.release_wait_targets is not None
            lowering = self.stage == "carry" and self.planned_phase == "lower"
            self.ownership.append("release_wait" if waiting else "lower" if lowering else self.stage)
            self.tick += 1
            return action

        except (ValueError, RuntimeError) as error:
            self.failure = f"{self.stage}: {error}"
            return None


def main():
    """Run an auditable staged simulation with two explicitly local checkpoints."""
    import argparse
    import gzip
    import json
    from pathlib import Path

    import torch
    from manipulation.act_policy import PolicyRunner
    from manipulation.episodes import read_episode
    from manipulation.gripper import ACTION_TYPE
    from manipulation.rollout import RolloutEnv
    from robot_calibration.records import read_json, sha256, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "query", "plan", "episode", "grasp", "place", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("configs") / "staged.json")
    parser.add_argument("--wrist-feedback", type=Path, default=Path(__file__).with_name("configs") / "wrist_feedback_full_pose.json")
    parser.add_argument("--release-readiness", type=Path,
                        help="Optional camera-based release gate configuration; default disabled")
    parser.add_argument("--planner-lowering", action="store_true",
                        help="Execute the checked nominal descent before local placement ACT")
    parser.add_argument("--fuse-retreat-wrist", action="store_true",
                        help="Experiment: hold after settling for two fresh consistent wrist poses")
    parser.add_argument("--reacquire-retreat-wrist", action="store_true",
                        help="Experiment: retry retreat with at most two new wrist pairs within the original timeout")
    parser.add_argument("--place-correction-limit-deg", type=float, default=2.,
                        help="Per-joint displacement from placement handoff with --planner-lowering")
    parser.add_argument("--supervise-grasp", action="store_true",
                        help="Experiment: veto grasp reopening and gate hold on measured jaw stationarity")
    parser.add_argument("--max-steps", type=int, default=24000)
    args = parser.parse_args()
    torch.set_num_threads(2)

    episode = read_episode(args.episode)
    query, plan = read_json(args.query), read_json(args.plan)
    if episode["action_type"] != ACTION_TYPE or plan.get("ok") is not True or plan["case"] != query["case"]:
        raise ValueError("Need a checked plan and intent episode for this query")
    task, case = episode["task"], query["case"]
    if (task["source_square"], task["destination_square"], task["piece_id"]) != (case["source"], case["dest"], case["target_key"]):
        raise ValueError("Episode initialization belongs to a different transfer")
    for plan_key, controller_key in (("g_open", "open_position_rad"), ("g_limit", "close_limit_rad")):
        if not math.isclose(plan[plan_key], episode["gripper_controller"][controller_key], abs_tol=1e-8):
            raise ValueError("Plan and episode gripper settings differ")
    urdf = Path(query["asset_dir"]) / "robot_windows.urdf"
    if episode["coordinate_system"] != "so101-urdf:" + sha256(urdf):
        raise ValueError("Episode and query robot models differ")

    actors = {name: PolicyRunner(getattr(args, name)) for name in ("grasp", "place")}
    env = RolloutEnv(args.workspace, args.query, episode["gripper_controller"],
                     episode["samples"][0]["state"], args.max_steps,
                     wrist_feedback_config=read_json(args.wrist_feedback))
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = dict(mode="staged_planner_local_act", status="running", hardware_validated=False,
                    input_sha256={name: sha256(getattr(args, name))
                                  for name in ("query", "plan", "episode", "grasp", "place", "config", "wrist_feedback")},
                    materialization_sha256=sha256(args.workspace / "materialization.json"),
                    planner_urdf_sha256=sha256(args.workspace / "reachability_eval/model/so101_new_calib.urdf"),
                    execution_urdf_sha256=sha256(urdf),
                    source_sha256={p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")},
                    criteria=env.criteria, config=read_json(args.config),
                    wrist_feedback_config=env.wrist_feedback_config, camera_model=env.cameras,
                    limitation="Synthetic full-pose wrist proxy; bounded translation fit assumes bilateral grasp; static neighbours")
    manifest["supervise_grasp"] = args.supervise_grasp
    manifest["planner_lowering"] = args.planner_lowering
    manifest["fuse_retreat_wrist"] = args.fuse_retreat_wrist
    manifest["reacquire_retreat_wrist"] = args.reacquire_retreat_wrist
    manifest["place_correction_limit_rad"] = (math.radians(args.place_correction_limit_deg)
                                              if args.planner_lowering else None)
    if args.release_readiness is not None:
        manifest["release_readiness_config"] = read_json(args.release_readiness)
        manifest["input_sha256"]["release_readiness"] = sha256(args.release_readiness)
    write_json(args.output / "manifest.json", manifest)
    planner = controller = None

    try:
        observation = env.reset()
        for actor in actors.values():
            actor.check_environment(env.coordinate_system, env.world.dt, episode["gripper_controller"])

        planner = PlannerRoutes(env.runtime, query, plan,
                                args.workspace / "reachability_eval/model/so101_new_calib.urdf",
                                observation["state"], manifest["config"]["pose_adjustment_m"],
                                planner_lowering=args.planner_lowering)
        controller = StagedController(actors["grasp"], actors["place"], planner,
                                      env.world.dt, plan["g_open"], env.limits, manifest["config"],
                                      (plan["g_open"] - plan["g_limit"])
                                      / episode["gripper_controller"]["open_speed_rad_s"],
                                      release_readiness=manifest.get("release_readiness_config"),
                                      place_correction_limit_rad=manifest["place_correction_limit_rad"],
                                      fuse_retreat_wrist=args.fuse_retreat_wrist,
                                      reacquire_retreat_wrist=args.reacquire_retreat_wrist,
                                      supervise_grasp=args.supervise_grasp)
        while not env.done:
            action = controller(observation)
            if action is None:
                env.done, env.reason = True, controller.failure or "staged_controller_finished"
                break
            observation, _, _ = env.step(action, control_stage=controller.stage)

        report = env.score()
        report.update(controller_stage=controller.stage, controller_failure=controller.failure)
        write_json(args.output / "report.json", report)
        manifest.update(status="completed", steps=env.elapsed_steps)
        print(json.dumps(report, indent=2))
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        env.execution_error = manifest["error"]
        raise
    finally:
        if env.world is not None and env.rows:
            write_json(args.output / "actions.json", env.actions)
            write_json(args.output / "wrist-feedback.json", env.feedback_observations)
            with gzip.open(args.output / "physical.json.gz", "wt") as stream:
                json.dump(env.evidence(), stream, allow_nan=False)
        if controller:
            write_json(args.output / "handoffs.json", controller.transitions)
            write_json(args.output / "ownership.json", controller.ownership)
            if controller.supervise_grasp:
                write_json(args.output / "grasp-supervision.json", controller.grasp_supervision)
            if controller.retreat_window is not None:
                write_json(args.output / "retreat-wrist-fusion.json", dict(
                    started_at_s=controller.retreat_window.started_at,
                    decisions=controller.retreat_window.audit,
                    selected_samples=controller.retreat_samples,
                    retries=controller.retreat_retries,
                    failure=controller.failure,
                ))
            if controller.release_gate is not None:
                write_json(args.output / "release-readiness.json", dict(
                    started_at_s=controller.release_gate.started_at,
                    decisions=controller.release_gate.audit,
                    failure=controller.failure,
                ))
        if planner:
            write_json(args.output / "planning-audits.json", planner.world.plan_audits)
            write_json(args.output / "pose-estimates.json", planner.pose_estimates)
            planner.close()
        env.close()
        write_json(args.output / "manifest.json", manifest)


if __name__ == "__main__":
    main()
