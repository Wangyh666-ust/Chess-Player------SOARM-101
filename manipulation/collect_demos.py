"""
Record one expert transfer with structured observations and optional cameras.

Run in a fresh Python process: the frozen runtime uses module-level bindings.
Only the first move of a saved session is supported; later moves require their
actual preceding physical history. No frozen source or configuration is edited.
"""

import argparse
import copy
from contextlib import nullcontext
import gzip
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

from manipulation.episodes import JOINTS, write_episode, write_goals_template
from manipulation.sim_env import SimEnv
from manipulation.gripper import ACTION_TYPE, GripperController, expert_intent
from manipulation.observations import simulation_context
from robot_calibration.records import read_json, sha256, write_json
from simulation.evaluation.physical import score_transfer
from simulation.tools.check_environment import ENTRY_REL


class DemoRecorder:
    """Preserve every physics tick; optionally render diagnostic camera frames."""

    def __init__(
        self,
        runner,
        output,
        cameras,
        criteria,
        physics,
        split_group,
        record_images=False,
    ):
        self.runner = runner
        self.split_group = split_group
        self.output = output
        self.cameras = cameras
        self.criteria = criteria
        self.env = SimEnv(runner.actual, physics, cameras)

        self.record_images = record_images
        self.context = simulation_context(runner.actual)

        if record_images:
            self.env.prepare_visuals()

        self.samples = []
        self.evidence_rows = []
        self.frames = {}
        self.frame_count = 0
        self.pending = None

        for view in (("fixed", "wrist") if self.record_images else ()):
            (output / view).mkdir()

    def before_tick(self, phase=None):
        """Capture measured state/images before any motor command for this tick."""

        world = self.runner.actual
        t = float(world.time - self.runner.start_time)
        tick = world.steps - self.runner.start_steps

        phases = self.cameras.get("record_phases")
        if (self.record_images and tick % self.cameras["every_n_ticks"] == 0
                and (phases is None or phase in phases)):
            from PIL import Image

            self.frames = {}

            for view in (("fixed", "wrist") if self.record_images else ()):
                image = Image.fromarray(self.env.render(view))

                image.save(self.output / view / f"{self.frame_count:06d}.png")

                self.frames[view] = {
                    "frame": self.frame_count,
                    "read_start_s": t,
                    "read_end_s": t,
                    "fresh": True,
                }

            self.frame_count += 1

        self.pending = {
            "time_s": t,
            "state": self.env.observe(),
            "frames": copy.deepcopy(self.frames),
        }

    def after_tick(self, obs, phase, mode, q, g, decision):
        """Pair the prior observation with this tick's command and resulting state."""

        row = self.pending

        if row is None:
            return  # The runner's constructor also emits an initial trace row.

        t = row["time_s"]
        intent = expert_intent(mode)

        row.update(
            source_sample=len(self.samples),
            observation_interval_s=[t, t],
            command_interval_s=[t, t],
            action=[float(value) for value in q],
            gripper_intent=intent,
            eligible=True,
            exclusion_reasons=[],
            phase=phase,
            applied_gripper_control={
                "mode": "velocity" if mode == "hold" else "position",
                "nominal_position_rad": float(g),
                "decision": decision,
            },
        )
        if self.record_images and self.cameras.get("record_phases") is not None:
            row["frames"] = {v: row["frames"].get(v) for v in ("fixed", "wrist")}
            if (phase not in self.cameras["record_phases"] or
                    any(f is None or t - f["read_end_s"] > self.runner.actual.dt * self.cameras["every_n_ticks"] + 1e-9
                        for f in row["frames"].values())):
                row["eligible"] = False
                row["exclusion_reasons"].append("outside_recorded_visual_scope")
        self.samples.append(row)

        self.pending = None

        state = self.env.evaluation_state(obs)

        state.update(
            phase=phase,
            step=len(self.samples),
            time_s=float(self.runner.actual.time - self.runner.start_time),
        )
        self.evidence_rows.append(state)

    def finish(self, result):
        """Score evidence, encode videos, then publish one validated episode."""

        runner = self.runner
        world = runner.actual
        task = {
            "piece_id": runner.target_key,
            "source_square": runner.case["source"],
            "destination_square": runner.case["dest"],
        }
        classification = result.get("classification")
        error = (
            result.get("reason")
            if classification in ("program_error", "resource_block")
            else None
        )
        evidence = {
            "schema_version": 1,
            "task": task,
            "dt_s": float(world.dt),
            "home_q": runner.query_cfg["safe_home_q"],
            "source_xyz": list(world.square_xyz(task["source_square"])),
            "destination_xyz": list(world.square_xyz(task["destination_square"])),
            "execution_error": error,
            "reset_events": result.get("guard_calls", []),
            "rows": self.evidence_rows,
        }
        evidence_path = self.output / "physical.json.gz"

        with gzip.open(evidence_path, "wt") as stream:
            json.dump(evidence, stream, allow_nan=False)

        report = score_transfer(evidence, self.criteria)

        write_json(self.output / "physical-report.json", report)

        if not self.samples:
            return None

        videos = {}
        fps = 1 / (world.dt * self.cameras["every_n_ticks"])

        for view in (("fixed", "wrist") if self.record_images else ()):
            path = self.output / f"{view}.avi"

            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-n",
                    "-framerate",
                    str(fps),
                    "-i",
                    str(self.output / view / "%06d.png"),
                    "-c:v",
                    "mjpeg",
                    "-q:v",
                    "2",
                    str(path),
                ],
                check=True,
            )

            videos[view] = {"path": str(path.resolve()), "sha256": sha256(path)}

        candidate = report["complete_transfer_success"] is True

        for row in self.samples:
            if not candidate:
                row["eligible"] = False

                row["exclusion_reasons"].append("transfer_not_verified_successful")

        episode = {
            "schema_version": 1,
            "episode_id": "episode_000",
            "domain": "simulation",
            "split_group": self.split_group,
            "joint_order": JOINTS,
            "units": {"arm": "model_rad", "gripper": "model_rad"},
            "action_type": ACTION_TYPE,
            "gripper_controller": {
                "implementation": "frozen_runner_pressure_feedback_with_intent_open_ramp",
                "open_position_rad": runner.g_open,
                "close_limit_rad": runner.g_limit,
                "open_speed_rad_s": runner.intent_controller.open_speed,
                "simulated_target_contact_force_N": runner.target_force_N,
                "hardware_validated": False,
            },
            "coordinate_system": "so101-urdf:"
            + sha256(Path(world.cfg["asset_dir"]) / "robot_windows.urdf"),
            "task": task,
            "observation_type": "structured_v1",
            "task_context": self.context,
            "interval_s": [0, len(self.samples) * world.dt],
            "segment_kind": "simulated_expert_transfer",
            "reported_outcome": result.get("ok"),
            "physical_outcome_verified": report["physical_result"] == "evaluated",
            "imitation_candidate": candidate,
            "max_frame_age_s": world.dt * self.cameras["every_n_ticks"] + 1e-9,
            "videos": videos,
            "samples": self.samples,
            "evaluation_evidence": {
                "path": str(evidence_path.resolve()),
                "sha256": sha256(evidence_path),
                "criteria": self.criteria,
            },
            "provenance": {
                "board_model": world.cfg.get("board_model"),
                "camera_model": self.cameras,
                "context_source": "simulator_initial_square_labels_and_board_geometry",
                "context_note": "Frozen pre-transfer snapshot; nominal centres, unknown yaw; no live piece poses or contact forces in policy inputs.",
                "note": "Five arm targets plus categorical open/close/hold. Pressure feedback remains in the simulation controller; all successful transfer phases are eligible.",
            },
        }

        write_episode(self.output.parent / "episode_000.json", episode)

        return episode


def collect_case(
    workspace, session_path, output, cameras, criteria, record_images=False, approach_config=None
):
    """Run the first saved transfer with expert arm planning and intent-based gripping."""

    workspace, output = Path(workspace).resolve(), Path(output).resolve()
    session_path = Path(session_path).resolve()

    if not (workspace / "materialization.json").is_file():
        raise ValueError("Prepare a portable simulation workspace first")

    session = read_json(session_path)
    session["steps"] = session["steps"][:1]
    session["expected_steps"] = 1
    entry_path = workspace / ENTRY_REL
    spec = importlib.util.spec_from_file_location("demo_runtime_entry", entry_path)
    entry = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(entry)

    from manipulation.board_model import install

    install()

    runtime = entry.recorder.S

    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "session.json", session)

    manifest = {
        "status": "running",
        "episodes": [],
        "session_sha256": sha256(session_path),
        "base_query_sha256": sha256(Path(session["base_query"])),
        "materialization_sha256": sha256(workspace / "materialization.json"),
        "source_sha256": {
            str(path): sha256(path)
            for path in [
                Path(__file__),
                Path(__file__).with_name("sim_env.py"),
                Path(__file__).with_name("wrist_lens.py"),
                Path(__file__).with_name("assets") / "taped_jaws/fixed_tape.obj",
                Path(__file__).with_name("assets") / "taped_jaws/moving_tape.obj",
                Path(__file__).with_name("observations.py"),
                Path(__file__).with_name("gripper.py"),
                Path(__file__).with_name("board_model.py"),
                Path(__file__).parents[1] / "simulation/evaluation/physical.py",
            ]
        },
    }
    manifest["runtime_files_sha256"] = {
        str(path.relative_to(workspace)): sha256(path)
        for path in sorted(workspace.rglob("*"))
        if path.is_file() and path.suffix in (".py", ".json", ".urdf", ".srdf")
    }
    manifest["record_images"] = record_images
    manifest["cameras"] = cameras
    manifest["criteria"] = criteria

    planning_context = nullcontext()

    if approach_config is not None:
        from manipulation.grasp_planning import installed

        planning_context = installed(approach_config)
        manifest["approach_config"] = approach_config

        for name in ("grasp_planning.py", "approach.py", "approach_geometry.py"):
            path = Path(__file__).with_name(name)
            manifest["source_sha256"][str(path)] = sha256(path)

    write_json(output / "manifest.json", manifest)

    original_runner = runtime.E.Runner
    recorder = None
    episode = None

    class RecordingRunner(original_runner):
        """Route expert gripper modes through the shared intent controller."""

        def __init__(self, *args, **kwargs):
            nonlocal recorder
            super().__init__(*args, **kwargs)

            self.intent_controller = GripperController(self.g_open)

            recording = output / "recording"

            recording.mkdir()

            recorder = DemoRecorder(
                self,
                recording,
                cameras,
                criteria,
                runtime.E.p,
                session["id"],
                record_images,
            )

        def tick(self, phase, q, g, mode):
            recorder.before_tick(phase)

            intent = expert_intent(mode)

            return self.step_intent(phase, q, intent)

        def step_intent(self, phase, q, intent):
            """Use the same low-level control for expert intents and later policy calls."""

            previous = self.intent_controller.previous_intent
            mode, g = self.intent_controller.command(intent, self.gcmd, self.actual.dt)

            if intent == "close" and previous != "close":
                self.press_ctrl = runtime.E.PressureGrip(
                    self.g_open, self.g_limit, self.target_force_N
                )

            return super().tick(phase, q, g, mode)

        def _record(
            self,
            obs,
            step,
            phase,
            mode,
            command_q,
            command_g,
            control_decision,
            gaps_m,
            boardforceN,
            gripperstate,
        ):
            super()._record(
                obs,
                step,
                phase,
                mode,
                command_q,
                command_g,
                control_decision,
                gaps_m,
                boardforceN,
                gripperstate,
            )

            if recorder is not None:
                recorder.after_tick(
                    obs, phase, mode, command_q, command_g, control_decision
                )

        def run(self):
            nonlocal episode

            result = super().run()
            episode = recorder.finish(result)

            return result

    forwarding = []
    runtime.E.Runner = RecordingRunner

    try:

        def run_session(cfg, _case, _q, _g):
            return runtime.run_prepared_session(session, output / "expert")

        # Keep the same threshold forwarding for execution and all query worlds.
        with planning_context:
            entry.build_factory(runtime.E.p, run_session, forwarding)(
                {"diagnostic_threshold": 0.002}, None, None, None
            )

        if episode is not None:
            path = output / "episode_000.json"

            manifest["episodes"].append(
                {
                    "episode_id": episode["episode_id"],
                    "file": path.name,
                    "sha256": sha256(path),
                }
            )

        manifest["status"] = "completed" if episode else "no_episode"
        manifest["physical_report"] = (
            read_json(output / "recording/physical-report.json") if episode else None
        )
    except BaseException as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        runtime.E.Runner = original_runner

        write_json(output / "threshold-forwarding.json", forwarding)
        write_json(output / "manifest.json", manifest)

    if manifest["status"] == "completed":
        goals_path = output / "goals.json"

        write_goals_template(output, goals_path)

        goals = read_json(goals_path)

        for goal in goals["goals"].values():
            goal.update(
                source_square=episode["task"]["source_square"],
                destination_square=episode["task"]["destination_square"],
                reviewer="Explicit requested transfer in saved simulation session",
            )

        write_json(goals_path, goals)

    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--approach-config", type=Path,
                        help="Opt into a separate free approach and bounded contact entry")
    parser.add_argument(
        "--cameras",
        type=Path,
        default=Path(__file__).with_name("configs") / "cameras.json",
    )
    parser.add_argument(
        "--criteria",
        type=Path,
        default=Path(__file__).parents[1] / "simulation/evaluation/criteria.json",
    )

    parser.add_argument(
        "--record-images",
        action="store_true",
        help="Render diagnostic fixed/wrist views; not policy inputs by default",
    )

    args = parser.parse_args()
    result = collect_case(
        args.workspace,
        args.session,
        args.output,
        read_json(args.cameras),
        read_json(args.criteria),
        record_images=args.record_images,
        approach_config=read_json(args.approach_config) if args.approach_config else None,
    )

    print(
        json.dumps(
            {
                "status": result["status"],
                "physical_report": result.get("physical_report"),
            },
            indent=2,
        )
    )
    sys.exit(0 if result["status"] == "completed" else 1)
