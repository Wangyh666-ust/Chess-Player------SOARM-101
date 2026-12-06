"""Collect rate-matched expert replays and small, physically checked recoveries.

This is local trajectory recovery, not a replanning expert for arbitrary failures.
Disturbance and policy-prefix commands are excluded. Only complete successful
transfers are eligible; expert takeovers are assisted demonstrations, not policy wins.
"""

import argparse
import copy
import gzip
import json
import math
from pathlib import Path

import numpy as np

from manipulation.episodes import JOINTS, read_episode, write_episode, write_goals_template
from manipulation.dataset import check_intent_sampling
from manipulation.gripper import ACTION_TYPE
from manipulation.rollout import RolloutEnv
from manipulation.wrist_feedback import CONTRACT
from robot_calibration.records import read_json, sha256, write_json


class ExpertCommands:
    """Hold expert commands and inject one labelled disturbance without teleporting.

    Offsets last whole command intervals. Disturbed commands are never expert
    labels; subsequent nominal commands provide measured recovery examples.
    """

    def __init__(self, stride=1, phase="source", joint="wrist_roll",
                 degrees=0.0, commands=2):
        if type(stride) is not int or stride < 1:
            raise ValueError("Command stride must be a positive integer")

        if phase not in ("source", "hold") or joint not in JOINTS[:5]:
            raise ValueError("Disturbance must name source/hold and an arm joint")

        if not math.isfinite(degrees) or abs(degrees) > 2:
            raise ValueError("This local recovery diagnostic permits offsets up to two degrees")

        if type(commands) is not int or commands < 1:
            raise ValueError("Disturbance duration must be positive")

        self.config = dict(stride=stride, phase=phase, joint=joint,
                           degrees=degrees, commands=commands)
        self.tick = 0
        self.start = None
        self.held = None
        self.disturbed = False

    def sample(self, q, intent, phase):
        """Return copied held targets, held intent and whether to exclude this tick."""

        cfg = self.config

        if self.tick % cfg["stride"] == 0:
            if self.start is None and phase == cfg["phase"] and cfg["degrees"]:
                self.start = self.tick

            self.disturbed = (
                self.start is not None
                and self.tick < self.start + cfg["commands"] * cfg["stride"]
            )
            targets = list(q)

            if self.disturbed:
                targets[JOINTS.index(cfg["joint"])] += math.radians(cfg["degrees"])

            self.held = (targets, intent)

        self.tick += 1

        return list(self.held[0]), self.held[1], self.disturbed


def validate_takeover(takeover_step, resume_step, stride, source_length, degrees):
    """Require an explicit command-boundary handover; never guess expert progress."""

    for value in (takeover_step, resume_step):
        if type(value) is not int or value < 0 or value % stride:
            raise ValueError("Takeover and resume steps must be nonnegative command boundaries")

    if takeover_step == 0 or resume_step >= source_length:
        raise ValueError("Takeover needs a policy prefix and a valid source resume step")

    if degrees:
        raise ValueError("Do not combine a policy takeover with scripted disturbances")


def collect_replay(workspace, query, source, output, stride=12, phase="source",
                   joint="wrist_roll", degrees=0.0, commands=2, *,
                   checkpoint=None, takeover_step=None, resume_step=None,
                   placement_correction=False, wrist_feedback_config=None):
    """Record a fresh replay, optionally after a policy prefix in the same world.

    takeover_step selects the simulation tick; resume_step selects the source
    expert tick. Both are explicit physics-tick indices at command boundaries.
    Only the physically successful expert suffix supplies imitation targets.
    """

    stream = ExpertCommands(stride, phase, joint, degrees, commands)
    episode = read_episode(source)
    cfg = read_json(Path(query))
    case = cfg.get("case", cfg)
    task = episode["task"]

    if episode["action_type"] != ACTION_TYPE or not episode["imitation_candidate"]:
        raise ValueError("Replay requires a successful intent-based expert episode")

    if not episode.get("physical_outcome_verified") or episode.get("observation_type") != "structured_v1":
        raise ValueError("Replay requires physically verified structured observations")

    if (case["source"], case["dest"], case["target_key"]) != (
        task["source_square"], task["destination_square"], task["piece_id"],
    ):
        raise ValueError("Query and episode describe different tasks")

    robot = "so101-urdf:" + sha256(Path(cfg["asset_dir"]) / "robot_windows.urdf")

    if robot != episode["coordinate_system"]:
        raise ValueError("Query and demonstration use different robot models")

    rows = episode["samples"]

    if not all(row["eligible"] for row in rows):
        raise ValueError("Use an uninterrupted source expert episode, not a recovery collection")

    if degrees and not any(row.get("phase") == phase for row in rows):
        raise ValueError("Source has no requested disturbance phase")

    learned = None
    takeover = None

    if checkpoint is not None:
        validate_takeover(takeover_step, resume_step, stride, len(rows), degrees)

        import torch
        from manipulation.act_policy import PolicyRunner

        torch.set_num_threads(2)
        learned = PolicyRunner(checkpoint, device="cpu")
        if learned.control_scope != "transfer":
            raise ValueError("A local ACT checkpoint needs its staged planner, not a full-transfer replay prefix")

        if learned.sample_stride != stride:
            raise ValueError("Policy and expert command strides must match")

        takeover = dict(
            checkpoint=str(Path(checkpoint).resolve()),
            checkpoint_sha256=sha256(Path(checkpoint)),
            takeover_step=takeover_step, resume_step=resume_step,
        )
    elif takeover_step is not None or resume_step is not None:
        raise ValueError("Takeover steps require a policy checkpoint")

    placement = None
    release_step = None

    if placement_correction:
        if checkpoint is None or degrees:
            raise ValueError("Placement correction requires an undisturbed policy takeover")

        from manipulation.placement import PlacementCorrection

        placement = PlacementCorrection(stride)
        release_step = next((i for i in range(resume_step, len(rows), stride)
                             if i >= stride and rows[i]["gripper_intent"] == "open"
                             and rows[i - stride]["gripper_intent"] == "hold"), None)

        if release_step is None:
            raise ValueError("Placement source needs a hold-to-open transition after resume")

        # The correction replaces the remaining carry/lowering commands. Replay
        # resumes at opening only after the feedback expert has landed the piece.

    check_intent_sampling(rows, 0, len(rows), stride)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(status="running", episodes=[], expert_commands=stream.config,
                    source_episode_sha256=sha256(Path(source)), query_sha256=sha256(Path(query)),
                    materialization_sha256=sha256(Path(workspace) / "materialization.json"),
                    collector_sha256=sha256(Path(__file__)), takeover=takeover,
                    wrist_feedback_config=wrist_feedback_config,
                    runtime_sha256={name: sha256(Path(__file__).with_name(name))
                                    for name in ("rollout.py", "act_policy.py", "gripper.py", "sim_env.py", "wrist_feedback.py", "board_model.py", "observations.py")})
    write_json(output / "manifest.json", manifest)
    budget = math.ceil(len(rows) / stride) * stride

    if learned is not None:
        budget += takeover_step - resume_step

    source_limit = math.ceil(len(rows) / stride) * stride

    if placement is not None:
        # Additional time is bounded independently of the source trajectory.
        raw_dt = rows[1]["time_s"] - rows[0]["time_s"]
        budget += math.ceil(placement.config["timeout_s"] / raw_dt) + stride
        manifest["placement_correction"] = dict(
            config=placement.config, events=placement.events, release_source_step=release_step,
            source_sha256=sha256(Path(__file__).with_name("placement.py")),
        )

    env = None
    samples = []

    try:
        env = RolloutEnv(workspace, query, episode["gripper_controller"], rows[0]["state"], budget + 1,
                         wrist_feedback_config=wrist_feedback_config)
        observation = env.reset()

        # Replaying old joint commands is not replanning for a resized board.
        expected_context = episode["task_context"]
        actual_context = observation["task_context"]

        for key in ("robot_from_board", "cell_size_m", "source_xyz_m", "destination_xyz_m"):
            if not np.allclose(expected_context[key], actual_context[key], rtol=0, atol=1e-8):
                raise ValueError("Board geometry changed; collect a newly planned expert before replay")

        if expected_context.get("seam_width_m") != actual_context.get("seam_width_m"):
            raise ValueError("Board seam changed; collect a newly planned expert before replay")

        manifest["wrist_camera_model"] = copy.deepcopy(env.cameras) if wrist_feedback_config is not None else None
        warmup_steps = len(env.rows)
        dt = env.world.dt

        if learned is not None:
            learned.check_environment(robot, dt, episode["gripper_controller"])

        # Source scheduling is valid only for contiguous, same-rate recordings.
        for i, row in enumerate(rows):
            if row["source_sample"] != rows[0]["source_sample"] + i or not math.isclose(
                row["time_s"] - rows[0]["time_s"], i * dt, abs_tol=1e-7, rel_tol=0,
            ):
                raise ValueError("Source ticks must match the runtime without gaps")

        context = copy.deepcopy(observation["task_context"])

        if context != episode["task_context"]:
            raise ValueError("Source and runtime structured task geometry differ")

        source_tick = release_step if placement is not None else (0 if learned is None else resume_step)

        for tick in range(budget):
            policy_prefix = learned is not None and tick < takeover_step
            reasons = []
            paused = False

            if policy_prefix:
                action = learned(observation)
                q, intent = action["arm_targets"], action["gripper_intent"]
                reasons.append("policy_prefix")
            else:
                if source_tick >= source_limit:
                    env.done, env.reason = True, "expert_replay_complete"
                    break

                source_row = rows[min(source_tick, len(rows) - 1)]
                q, intent, disturbed = stream.sample(
                    source_row["action"], source_row["gripper_intent"], source_row.get("phase"),
                )

                if disturbed:
                    reasons.append("scripted_disturbance")

                if placement is not None:
                    if tick == takeover_step and env.gripper.previous_intent != "hold":
                        env.done, env.reason = True, "placement_requires_held_piece"
                        break

                    action, paused = placement.command(env, dict(arm_targets=q, gripper_intent=intent))

                    if placement.failure:
                        env.done, env.reason = True, placement.failure
                        break

                    q, intent = action["arm_targets"], action["gripper_intent"]

                if not paused:
                    source_tick += 1

                if learned is not None and tick == takeover_step:
                    # Evidence only: no pose reset, hidden controller reset or IK jump.
                    takeover["state"] = list(observation["state"])
                    takeover["first_expert_action"] = list(q)
                    takeover["previous_intent"] = env.gripper.previous_intent
                    takeover["expert_intent"] = intent

            before = observation
            previous_steps = env.elapsed_steps
            observation, done, _ = env.step(dict(arm_targets=q, gripper_intent=intent))

            if env.elapsed_steps > previous_steps:
                t = tick * dt
                samples.append(dict(
                    source_sample=tick, time_s=t, state=before["state"], frames={},
                    observation_interval_s=[t, t], command_interval_s=[t, t],
                    action=q, gripper_intent=intent, eligible=not reasons,
                    exclusion_reasons=reasons,
                    phase=("policy_prefix" if policy_prefix else
                           "support" if paused else source_row.get("phase")),
                ))

                if wrist_feedback_config is not None:
                    samples[-1]["wrist_feedback"] = copy.deepcopy(before["wrist_feedback"])

            if done:
                break
        else:
            env.done = True
            env.reason = "placement_time_limit" if placement is not None else "expert_replay_complete"

        report = env.score()

        if placement is not None:
            manifest["placement_correction"].update(stage=placement.stage, failure=placement.failure)

            if placement.stage != "done" or env.reason == "placement_time_limit":
                report["complete_transfer_success"] = False

        write_json(output / "physical-report.json", report)
        candidate = report["complete_transfer_success"] is True

        if learned is not None and "state" not in takeover:
            candidate = False  # No expert continuation was executed.

        if degrees and stream.start is None:
            raise ValueError("Requested disturbance phase was never reached")

        for row in samples:
            if not candidate:
                row["eligible"] = False
                row["exclusion_reasons"].append("transfer_not_verified_successful")

        evidence_path = output / "physical.json.gz"

        with gzip.open(evidence_path, "wt") as file:
            json.dump(env.evidence(), file, allow_nan=False)

        episode.update(
            feedback_contract=CONTRACT if wrist_feedback_config is not None else None,
            samples=samples, interval_s=[0, len(samples) * dt], videos={},
            command_stride=stride, task_context=context, reported_outcome=candidate,
            physical_outcome_verified=report["physical_result"] == "evaluated",
            imitation_candidate=candidate, segment_kind=("simulated_expert_takeover" if learned is not None
                          else "simulated_expert_recovery_replay"),
            evaluation_evidence=dict(
                path=str(evidence_path.resolve()), sha256=sha256(evidence_path),
                criteria=env.criteria, warmup_steps=warmup_steps,
            ),
            provenance=dict(source_episode=str(Path(source).resolve()),
                            source_episode_sha256=manifest["source_episode_sha256"],
                            expert_commands=stream.config, disturbance_start_tick=stream.start,
                            takeover=takeover,
                            placement_correction=manifest.get("placement_correction"),
                            wrist_feedback_config=wrist_feedback_config,
                            note="Same task/split group as source. Policy/disturbance labels excluded; assisted trajectory continuation, not autonomous policy success or arbitrary-state replanning."),
        )
        write_episode(output / "episode_000.json", episode)
        manifest.update(status="completed", physical_report=report, episodes=[dict(
            episode_id=episode["episode_id"], file="episode_000.json",
            sha256=sha256(output / "episode_000.json"),
        )])
    except BaseException as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")

        if env is not None:
            env.execution_error = manifest["error"]

        raise
    finally:
        if env is not None:
            if getattr(env, "rows", None) and not (output / "physical.json.gz").exists():
                with gzip.open(output / "physical.json.gz", "wt") as file:
                    json.dump(env.evidence(), file, allow_nan=False)

            env.close()

        write_json(output / "manifest.json", manifest)

    write_goals_template(output, output / "goals.json")
    goals = read_json(output / "goals.json")

    for goal in goals["goals"].values():
        goal.update(source_square=task["source_square"], destination_square=task["destination_square"],
                    reviewer="Explicit source transfer checked against simulation query")

    write_json(output / "goals.json", goals)

    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--command-stride", type=int, default=12)
    parser.add_argument("--disturbance-phase", choices=("source", "hold"), default="source")
    parser.add_argument("--disturbance-joint", choices=JOINTS[:5], default="wrist_roll")
    parser.add_argument("--disturbance-deg", type=float, default=0.0)
    parser.add_argument("--disturbance-commands", type=int, default=2)
    parser.add_argument("--checkpoint", type=Path, help="ACT policy for an excluded prefix (CPU)")
    parser.add_argument("--takeover-step", type=int, help="Physics tick where expert takes over")
    parser.add_argument("--resume-step", type=int, help="Source expert tick to continue from")
    parser.add_argument("--placement-correction", action="store_true", help="Simulated support-confirmed release expert")
    parser.add_argument("--wrist-feedback", type=Path, help="Synthetic wrist sensor config")
    args = parser.parse_args()
    result = collect_replay(
        args.workspace, args.query, args.episode, args.output, args.command_stride,
        args.disturbance_phase, args.disturbance_joint, args.disturbance_deg,
        args.disturbance_commands, checkpoint=args.checkpoint,
        takeover_step=args.takeover_step, resume_step=args.resume_step,
        placement_correction=args.placement_correction,
        wrist_feedback_config=read_json(args.wrist_feedback) if args.wrist_feedback else None,
    )
    print(json.dumps(result["physical_report"], indent=2))
