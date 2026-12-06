"""Policy-driven PyBullet execution, without expert trajectory planning.

Use one materialized runtime per process (its imports have global bindings).
reset creates a NEW physics world; step never teleports the arm or pieces.
This is a simulation interface, not a Gym/RL reward API or hardware driver.
"""

import copy
import importlib.util
import math
from pathlib import Path
from types import MethodType

import numpy as np

from manipulation.gripper import GripperController
from manipulation.observations import simulation_context, square_index
from manipulation.sim_env import SimEnv
from robot_calibration.records import read_json, sha256
from simulation.evaluation.physical import score_transfer
from simulation.tools.check_environment import ENTRY_REL

_LOADED_WORKSPACE = None


class RolloutEnv:
    """Execute one non-capture transfer with measured observations and bounded time."""

    def __init__(self, workspace, query, controller, initial_state, max_steps=12000,
                 wrist_feedback_config=None):
        global _LOADED_WORKSPACE

        workspace = Path(workspace).resolve()

        if not (workspace / "materialization.json").is_file():
            raise ValueError("Prepare a portable simulation workspace first")

        if _LOADED_WORKSPACE not in (None, workspace):
            raise ValueError("Different frozen runtimes require separate processes")

        if type(max_steps) is not int or max_steps <= 0:
            raise ValueError("max_steps must be a positive integer")

        state = np.asarray(initial_state, dtype=float)

        if state.shape != (6,) or not np.isfinite(state).all():
            raise ValueError("Initial state must contain six finite model-radian values")

        spec = importlib.util.spec_from_file_location("rollout_runtime", workspace / ENTRY_REL)
        entry = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(entry)
        _LOADED_WORKSPACE = workspace

        from manipulation.board_model import install

        install()

        self.entry = entry
        self.runtime = entry.recorder.S.E
        self.config = read_json(Path(query))
        self.coordinate_system = "so101-urdf:" + sha256(Path(self.config["asset_dir"]) / "robot_windows.urdf")
        self.controller_config = copy.deepcopy(controller)

        for name in ("open_position_rad", "close_limit_rad", "open_speed_rad_s",
                     "simulated_target_contact_force_N"):
            value = controller[name]

            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"Invalid controller parameter: {name}")

        if controller["simulated_target_contact_force_N"] <= 0:
            raise ValueError("Simulated contact force target must be positive")
        self.initial_state = state.tolist()
        self.max_steps = max_steps
        self.criteria = read_json(Path(__file__).parents[1] / "simulation/evaluation/criteria.json")
        self.cameras = read_json(Path(__file__).with_name("configs") / "cameras.json")
        self.wrist_feedback_config = copy.deepcopy(wrist_feedback_config)
        self.world = None
        self.done = True
        self.execution_error = None

    def reset(self):
        """Create and settle a fresh case; return only deployable policy inputs."""

        self.close()
        runtime = self.runtime
        cfg = copy.deepcopy(self.config)
        cfg["diagnostic_threshold"] = 0.002
        case = cfg.get("case", cfg)
        self.forwarding = []
        factory = self.entry.build_factory(runtime.p, runtime.QueryWorld, self.forwarding)
        self.world = factory(cfg, case, self.initial_state[:5], self.initial_state[5])

        try:
            # QueryWorld forbids stepping by default. Bind real integration, as
            # the expert execution world does; never use query pose setters here.
            self.world.step = MethodType(runtime.PhysicsWorld.step, self.world)
            self.reader = SimEnv(self.world, runtime.p, self.cameras)
            self.context = simulation_context(self.world)
            self.wrist_sensor = None

            if self.wrist_feedback_config is not None:
                from manipulation.wrist_feedback import SyntheticWristSensor

                self.wrist_sensor = SyntheticWristSensor(self.reader, self.wrist_feedback_config)
            self.gripper = GripperController(
                self.controller_config["open_position_rad"],
                self.controller_config["open_speed_rad_s"],
            )
            self.pressure = None
            self.gcmd = self.initial_state[5]
            self.rows = []
            self.actions = []
            self.feedback_observations = []
            self.elapsed_steps = 0
            self.reason = None
            self.execution_error = None
            self.released = False
            self.release_step = None
            self.settle_start = None
            self.done = False

            # Explicit reset warm-up establishes the scorer's resting baseline.
            for _ in range(math.ceil(0.25 / self.world.dt)):
                self.world.command(self.initial_state[:5], self.gcmd)
                self.world.step()
                obs = self.world.observe("home", self.initial_state[:5], self.gcmd)
                self._record(obs, "home")

            self.last = self.rows[-1]
            self.home_q = list(self.config.get("safe_home_q", self.initial_state[:5]))
            self.limits = [runtime.p.getJointInfo(
                self.world.robot, j, physicsClientId=self.world.client
            )[8:10] for j in self.world.arm_joints]

            return self.observe()
        except BaseException:
            self.close()
            raise

    def observe(self):
        """Same structured observation keys as EpisodeDataset, with fresh joints."""

        if self.world is None:
            raise RuntimeError("Call reset first")

        observation = {
            "state": self.reader.observe(),
            "goal_known": True,
            "goal": [
                square_index(self.context[k])
                for k in ("source_square", "destination_square")
            ],
            "task_context": copy.deepcopy(self.context),
        }

        if self.wrist_sensor is not None:
            now = self.elapsed_steps * self.world.dt
            observation.update(time_s=now, wrist_feedback=self.wrist_sensor.observe(now, self.context))

            if not self.feedback_observations or self.feedback_observations[-1]["step"] != self.elapsed_steps:
                self.feedback_observations.append(dict(step=self.elapsed_steps, time_s=now,
                                                      wrist_feedback=copy.deepcopy(observation["wrist_feedback"])))

        return observation

    def _record(self, obs, phase):
        """Keep privileged physical evidence outside policy observations."""

        row = self.reader.evaluation_state(obs)
        row.update(
            step=len(self.rows) + 1,
            time_s=(len(self.rows) + 1) * self.world.dt,
            phase=phase,
        )
        self.rows.append(row)
        return row

    def step(self, action, *, control_stage=None):
        """Apply one five-joint target + intent for exactly one physics tick.

        Invalid commands are rejected before motors are touched. Return
        (observation, done, info). Timeout is not success; score() decides that.
        control_stage is supplied by the staged supervisor, never an ACT output.
        """

        if self.done:
            raise RuntimeError("Rollout finished or not reset")

        if control_stage not in (None, "approach", "grasp", "carry", "place", "release", "retreat"):
            raise ValueError("Unknown supervisor stage")

        q = np.asarray(action["arm_targets"], dtype=float)

        if q.shape != (5,) or not np.isfinite(q).all():
            raise ValueError("Expected five finite model-radian arm targets")

        if any(not lo <= value <= hi for value, (lo, hi) in zip(q, self.limits)):
            raise ValueError("Arm target outside URDF joint limits")

        intent = action["gripper_intent"]
        previous = self.gripper.previous_intent
        mode, g = self.gripper.command(intent, self.gcmd, self.world.dt)
        p = self.runtime.p
        js = p.getJointState(
            self.world.robot, self.world.gripper_joint,
            physicsClientId=self.world.client,
        )
        decision = None

        if intent == "close":
            if previous != "close":
                self.pressure = self.runtime.PressureGrip(
                    self.gripper.open_position,
                    self.controller_config["close_limit_rad"],
                    self.controller_config["simulated_target_contact_force_N"],
                )

            decision = self.pressure.close(
                js[0], js[1], self.last["jaw_forces_N"], self.world.dt, 0.0, 0.0
            )

            if not decision.get("ok"):
                self.done, self.reason = True, "gripper_close_failed"
                return self.observe(), True, {"reason": self.reason}

            g = float(decision["command"])
        elif intent == "hold":
            self.pressure.velocity = js[1]
            self.pressure.measured_torque = js[3]
            self.pressure.jaw_gaps_mm = (
                [1000 * x for x in self.last["jaw_gaps_m"]]
                if min(self.last["jaw_forces_N"]) <= 0.01 else None
            )
            decision = self.pressure.hold(
                js[0], self.last["jaw_forces_N"], self.world.dt,
                supported=self.last["support_N"] > 0.005,
            )

        self.world.command(q.tolist(), g)

        if mode == "hold":
            self.runtime.apply_motor(p, self.world, decision)

        self.world.step()
        self.gcmd = g
        self.elapsed_steps += 1
        raw = self.world.observe("policy", q.tolist(), g)
        row = self._record(raw, "policy")
        if control_stage is not None:
            row["control_stage"] = control_stage
        self.actions.append({"arm_targets": q.tolist(), "gripper_intent": intent})

        # Evaluation labels come from commands and measured geometry, not a
        # learned phase label or the expert planner. They never enter observations.
        if intent == "open" and previous in ("close", "hold") and not self.released:
            self.released = True
            self.release_step = row["step"]
            row["phase"] = "open"
        elif self.released:
            fully_open = abs(self.gcmd - self.gripper.open_position) < 1e-8

            if fully_open and self.settle_start is None:
                self.settle_start = row["step"]

            settled_ticks = (
                row["step"] - self.settle_start + 1
                if self.settle_start is not None else 0
            )
            row["phase"] = "open"

            if settled_ticks:
                row["phase"] = (
                    "settle_board"
                    if settled_ticks * self.world.dt <= self.criteria["settle_s"] + 1e-9
                    else "exit"
                )

            home_error = max(
                abs(math.degrees(a - b))
                for a, b in zip(row["state"][:5], self.home_q)
            )

            if (
                settled_ticks * self.world.dt > self.criteria["settle_s"]
                and home_error <= self.criteria["home_error_deg"]
                and row["robot_target_gap_m"] >= self.criteria["target_clearance_m"]
            ):
                row["phase"] = "ready"
        elif intent == "hold":
            target = row["pieces"][self.world.case["target_key"]]["pos"]
            near_destination = (
                math.dist(target[:2], self.context["destination_xyz_m"][:2])
                <= self.criteria["xy_error_m"]
            )
            supported = row["support_N"] > self.criteria["support_N"]
            # The staged supervisor explicitly owns placement descent. Preserve
            # that commanded phase, as the expert recorder does. Contact forces,
            # lost-grip motion and final placement are still scored independently.
            row["phase"] = ("support" if near_destination and supported else
                            "lower" if control_stage == "place" else "carry")

        self.last = row

        if row["forbidden_contact_N"] > self.criteria["forbidden_contact_N"]:
            self.done, self.reason = True, "prohibited_contact"
        elif row["phase"] == "ready":
            # End at measured return-home, before a policy can start another
            # unrequested movement. The independent scorer still decides success.
            self.done, self.reason = True, "home_after_release"
        elif self.elapsed_steps >= self.max_steps:
            self.done, self.reason = True, "time_limit"

        info = {
            "reason": self.reason,
            "time_s": self.elapsed_steps * self.world.dt,
        }

        return self.observe(), self.done, info

    def evidence(self):
        """Export raw measurements for independent scoring and audit."""

        return {
            "schema_version": 1,
            "task": {
                "piece_id": self.world.case["target_key"],
                "source_square": self.context["source_square"],
                "destination_square": self.context["destination_square"],
            },
            "dt_s": self.world.dt,
            "home_q": self.home_q,
            "source_xyz": self.context["source_xyz_m"],
            "destination_xyz": self.context["destination_xyz_m"],
            "execution_error": self.execution_error,
            "reset_events": [],
            "rows": self.rows,
        }

    def score(self):
        """Score measurements independently of the policy's stop decision."""

        report = score_transfer(self.evidence(), self.criteria)
        if self.reason == "gripper_close_failed":
            report["complete_transfer_success"] = False

        report["stop_reason"] = self.reason
        return report

    def close(self):
        """Release the physics client; repeated calls are harmless."""

        if self.world is not None:
            self.world.close()
            self.world = None

        self.done = True


def run_policy(env, policy):
    """Call policy(observation) after every tick; None means an explicit stop.

    Caller owns close() so it can inspect evidence after the rollout. No expert
    actions or contact evidence are provided to the callable.
    """

    try:
        observation = env.reset()

        if hasattr(policy, "reset"):
            policy.reset()

        while not env.done:
            action = policy(observation)

            if action is None:
                env.done, env.reason = True, "policy_stop"
                break

            observation, _, _ = env.step(action)

    except BaseException as exc:
        env.done, env.reason = True, "execution_error"
        env.execution_error = f"{type(exc).__name__}: {exc}"
        raise

    return env.score()


def main():
    """Run a feedback idle baseline or explicit saved-action replay diagnostic."""
    import argparse
    import gzip
    import json

    from manipulation.episodes import read_episode
    from robot_calibration.records import sha256, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=240)
    parser.add_argument("--replay-stride", type=int, default=1,
                        help="Replay one recorded command every N physics ticks, holding it between")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--wrist-feedback", type=Path, help="Synthetic wrist sensor config; not real vision")
    parser.add_argument("--residual", type=Path, help="Directory from train_residual; requires --checkpoint")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--replay", action="store_true")
    modes.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()

    if args.residual and not args.checkpoint:
        raise ValueError("A residual requires its frozen ACT checkpoint")

    if args.replay_stride < 1 or (args.replay_stride != 1 and not args.replay):
        raise ValueError("Replay stride must be positive and applies only to --replay")

    episode = read_episode(args.episode)

    if args.replay:
        from manipulation.dataset import check_intent_sampling

        check_intent_sampling(episode["samples"], 0, len(episode["samples"]), args.replay_stride)

    from manipulation.gripper import ACTION_TYPE

    if episode["action_type"] != ACTION_TYPE:
        raise ValueError("Need an intent episode for controller initialization")

    query = read_json(args.query)
    case = query.get("case", query)
    task = episode["task"]

    if (case["source"], case["dest"], case["target_key"]) != (
        task["source_square"], task["destination_square"], task["piece_id"]
    ):
        raise ValueError("Query and episode describe different transfers")

    expected_model = "so101-urdf:" + sha256(Path(query["asset_dir"]) / "robot_windows.urdf")

    if episode["coordinate_system"] != expected_model:
        raise ValueError("Episode and simulation use different robot models")

    learned = None
    residual_metadata = None
    residual_model = None
    residual_runner = None

    if args.checkpoint:
        import torch
        from manipulation.act_policy import PolicyRunner

        torch.set_num_threads(2)
        learned = PolicyRunner(args.checkpoint, device=args.device)
        if learned.control_scope != "transfer":
            raise ValueError("Run local grasp/place checkpoints through manipulation.staged")

    if args.residual:
        from stable_baselines3 import PPO
        residual_metadata = read_json(args.residual / "manifest.json")
        if (residual_metadata["status"] != "completed"
                or residual_metadata["base_checkpoint_sha256"] != sha256(args.checkpoint)
                or residual_metadata["residual_sha256"] != sha256(args.residual / "residual.zip")):
            raise ValueError("Residual is incomplete or belongs to a different ACT checkpoint")
        if args.wrist_feedback and read_json(args.wrist_feedback) != residual_metadata["wrist_config"]:
            raise ValueError("Residual evaluation must use its recorded wrist sensor settings")
        residual_model = PPO.load(args.residual / "residual.zip", device=args.device)

    env = RolloutEnv(
        args.workspace, args.query, episode["gripper_controller"],
        episode["samples"][0]["state"], max_steps=args.max_steps,
        wrist_feedback_config=(residual_metadata["wrist_config"] if residual_metadata else
                               read_json(args.wrist_feedback) if args.wrist_feedback else None),
    )
    args.output.mkdir(parents=True, exist_ok=False)
    samples = iter(episode["samples"][::args.replay_stride])
    replay_ticks = 0
    replay_action = None
    manifest = {
        "mode": (
            "learned_policy" if learned is not None
            else "saved_action_replay" if args.replay else "feedback_idle_baseline"
        ),
        "checkpoint_sha256": sha256(args.checkpoint) if args.checkpoint else None,
        "residual_sha256": residual_metadata["residual_sha256"] if residual_metadata else None,
        "residual_metadata": residual_metadata,
        "criteria": env.criteria,
        "episode_sha256": sha256(args.episode),
        "query_sha256": sha256(args.query),
        "materialization_sha256": sha256(args.workspace / "materialization.json"),
        "source_sha256": {
            name: sha256(Path(__file__).with_name(name))
            for name in ("rollout.py", "act_policy.py", "training_adapter.py", "gripper.py", "sim_env.py", "observations.py", "wrist_feedback.py", "board_model.py")
        },
        "device": str(learned.device) if learned is not None else None,
        "replay_stride": args.replay_stride if args.replay else None,
        "policy_stride": learned.sample_stride if learned is not None else None,
        "intent_decoding": "legal_hold_after_close_v1" if learned is not None else None,
        "intent_timing": learned.statistics.get("intent_timing") if learned is not None else None,
        "max_steps": args.max_steps,
        "wrist_feedback_config": env.wrist_feedback_config,
        "wrist_camera_model": env.cameras if env.wrist_feedback_config is not None else None,
        "status": "running",
    }
    if residual_metadata is not None:
        manifest["source_sha256"]["residual.py"] = sha256(Path(__file__).with_name("residual.py"))
    write_json(args.output / "manifest.json", manifest)

    policy_checked = False

    def policy(observation):
        nonlocal policy_checked, replay_ticks, replay_action, residual_runner

        if learned is not None:
            if not policy_checked:
                learned.check_environment(
                    expected_model, env.world.dt, episode["gripper_controller"]
                )
                policy_checked = True
                if residual_model is not None:
                    from manipulation.residual import ResidualRunner
                    residual_runner = ResidualRunner(learned, residual_model, residual_metadata["config"],
                                                     env.limits, env.world.dt)

            return residual_runner(observation) if residual_runner else learned(observation)

        if not args.replay:
            return {"arm_targets": observation["state"][:5], "gripper_intent": "open"}

        if replay_ticks % args.replay_stride == 0:
            row = next(samples, None)

            if row is None:
                return None

            replay_action = {"arm_targets": row["action"], "gripper_intent": row["gripper_intent"]}

        replay_ticks += 1
        return replay_action

    try:
        report = run_policy(env, policy)
        write_json(args.output / "report.json", report)

        manifest.update(status="completed", steps=env.elapsed_steps)
        print(json.dumps(report, indent=2))
    except BaseException as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        env.execution_error = manifest["error"]

        if env.world is not None and env.rows:
            report = env.score()
            report.update(
                complete_transfer_success=False, execution_error=manifest["error"]
            )
            write_json(args.output / "report.json", report)

        raise
    finally:
        if env.world is not None and env.rows:
            write_json(args.output / "actions.json", env.actions)

            if env.wrist_feedback_config is not None:
                write_json(args.output / "wrist-feedback.json", env.feedback_observations)

            with gzip.open(args.output / "physical.json.gz", "wt") as stream:
                json.dump(env.evidence(), stream, allow_nan=False)

        env.close()
        if learned is not None:
            manifest["masked_hold_commands"] = learned.masked_hold_commands
        write_json(args.output / "manifest.json", manifest)


if __name__ == "__main__":
    main()
