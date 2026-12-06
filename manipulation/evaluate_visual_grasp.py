"""Same-case grasp gate: replay planner prefix, then teacher or closed-loop RGB ACT.

The saved teacher prefix is an approach fixture, not a new planner evaluation.
Privileged physics is logged/scored only. Simulation pauses during remote inference;
this checks control behavior, not real-time deployment latency robustness.
"""
import argparse
import base64
import gzip
from io import BytesIO
import json
from pathlib import Path
import select
import subprocess
import time

import numpy as np
from PIL import Image

from manipulation.rollout import RolloutEnv
from robot_calibration.records import read_json, sha256, write_json


def receive(process):
    if not select.select([process.stdout], [], [], 60)[0]:
        raise TimeoutError("Remote inference exceeded60s")
    line = process.stdout.readline()
    if not line:
        raise RuntimeError("Remote inference worker exited; inspect inference.log")
    return json.loads(line)


def run(args):
    episode = read_json(args.demo / "episode_000.json")
    rows = episode["samples"]
    if not episode["imitation_candidate"]:
        raise ValueError("Need a successful teacher demonstration")
    first_phase, next_phase = ("descend", "transfer") if args.scope == "grasp" else ("lower", "empty_exit")
    start = next(i for i, r in enumerate(rows) if r["phase"] == first_phase)
    stop = next(i for i in range(start, len(rows)) if rows[i]["phase"] == next_phase)
    feedback = read_json(Path("manipulation/configs/wrist_feedback_full_pose.json")) if args.release_readiness else None
    env = RolloutEnv(args.workspace, args.query, episode["gripper_controller"],
                     rows[0]["state"], max_steps=len(rows) + 2400, wrist_feedback_config=feedback)
    env.cameras = read_json(args.cameras)
    args.output.mkdir(parents=True, exist_ok=False)
    process = log = None
    requests = []
    clipped = []
    outcome = {"mode": args.mode, "scope": "same-training-case " + args.scope + " only",
               "complete_transfer_evaluated": False, "prefix_ticks": start,
               "teacher_grasp_ticks": stop - start, "input_sha256": {
                   "episode": sha256(args.demo / "episode_000.json"),
                   "query": sha256(args.query), "cameras": sha256(args.cameras)},
               "limitation": "Saved planner-prefix fixture; inference pauses simulation; no heldout or real-time claim."}
    outcome["clip_joint_limits"] = args.clip_joint_limits
    gate = None
    held_targets = None
    release_started = False
    if args.release_readiness:
        if args.scope != "place" or args.mode != "visual":
            raise ValueError("Release supervisor is only for visual placement")
        from manipulation.release_readiness import ReleaseReadiness
        gate = ReleaseReadiness(read_json(Path("manipulation/configs/release_readiness.json")))
        outcome["release_supervision"] = {"config": gate.config, "wrist_sensor": feedback,
            "limitation": "Synthetic wrist pose estimate; no hardware perception validation"}
    try:
        obs = env.reset()
        env.reader.prepare_visuals()
        for row in rows[:start]:
            obs, done, _ = env.step({"arm_targets": row["action"], "gripper_intent": row["gripper_intent"]}, control_stage="approach")
            if done:
                raise RuntimeError("Approach fixture failed: " + str(env.reason))
        outcome["handoff_joint_error_rad"] = float(np.max(np.abs(np.array(obs["state"]) - rows[start]["state"])))
        baseline = env.rows[-1]
        first_eval_row = len(env.rows)
        if args.mode == "visual":
            job = args.remote_job
            log = (args.output / "inference.log").open("w")
            process = subprocess.Popen([
                "ssh", "-F", "training-desktop.ssh", "training-desktop", "wsl", "-d", "Ubuntu-22.04", "-u", "training-ssh", "--",
                job + "/venv/bin/python", "-u", job + "/manipulation/visual_inference.py", "--checkpoint", job + "/" + args.remote_checkpoint,
            ], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
            ready = receive(process)
            outcome["inference_worker"] = ready
            if not ready.get("ready"):
                raise RuntimeError("Inference worker not ready")
        chunk = None
        # A sampled release can shift by one control period. Retain the final
        # open target for0.2s so the teacher control gets a full settling window.
        dwell = 48 if args.scope == "place" else 0
        duration = stop - start + dwell if args.mode != "visual" else round(args.seconds / env.world.dt)
        action = None
        for tick in range(duration):
            if args.mode == "teacher240" or (args.mode == "teacher30" and tick % 8 == 0):
                row = rows[min(start + tick, stop - 1)]
                action = {"arm_targets": row["action"], "gripper_intent": row["gripper_intent"]}
            elif args.mode == "visual" and tick % 8 == 0 and held_targets is None:
                if tick % 24 == 0:
                    request = {"state": obs["state"]}
                    for view in ("fixed", "wrist"):
                        im = Image.fromarray(env.reader.render(view))
                        buffer = BytesIO()
                        im.save(buffer, format="PNG")
                        request[view] = base64.b64encode(buffer.getvalue()).decode("ascii")
                        im.save(args.output / f"{tick:05d}-{view}.png")
                    began = time.monotonic()
                    process.stdin.write(json.dumps(request) + "\n")
                    process.stdin.flush()
                    chunk = receive(process)
                    requests.append({"tick": tick, "latency_s": time.monotonic() - began, "prediction": chunk})
                j = (tick // 8) % 3
                action = {"arm_targets": chunk["arm"][j], "gripper_intent": ("open", "close", "hold")[chunk["intent"][j]]}
                if args.clip_joint_limits:
                    raw = np.array(action["arm_targets"])
                    limits = np.array(env.limits)
                    bounded = np.clip(raw, limits[:, 0] + 1e-6, limits[:, 1] - 1e-6)
                    if np.any(raw != bounded):
                        clipped.append({"tick": tick, "raw": raw.tolist(), "bounded": bounded.tolist(),
                                        "max_change_rad": float(np.max(np.abs(raw - bounded)))})
                    action["arm_targets"] = bounded.tolist()
            if gate is not None:
                if held_targets is None and action["gripper_intent"] == "open":
                    limits = np.array(env.limits)
                    held_targets = np.clip(obs["state"][:5], limits[:, 0] + 1e-6, limits[:, 1] - 1e-6).tolist()
                    gate.start(obs["time_s"])
                if held_targets is not None:
                    if not release_started and tick % 8 == 0:
                        if obs["time_s"] - gate.started_at > gate.config["timeout_s"]:
                            outcome["policy_rejection"] = "release_readiness_timeout"
                            break
                        release_started = gate.ready(obs)
                    action = {"arm_targets": held_targets, "gripper_intent": "open" if release_started else "hold"}
            try:
                obs, done, _ = env.step(action, control_stage=args.scope)
            except (ValueError, RuntimeError) as exc:
                outcome["policy_rejection"] = str(exc)
                break
            if done:
                break
        target = episode["task"]["piece_id"]
        trace = env.rows[first_eval_row:]
        z0 = baseline["pieces"][target]["pos"][2]
        lifts = [r["pieces"][target]["pos"][2] - z0 for r in trace]
        last = trace[-1] if trace else baseline
        neighbour = max((np.linalg.norm(np.array(r["pieces"][k]["pos"]) - baseline["pieces"][k]["pos"])
                         for r in trace for k in baseline["pieces"] if k != target), default=0.)
        tail = trace[-48:]
        lifted = len(tail) == 48 and all(r["pieces"][target]["pos"][2] - z0 >= env.criteria["lift_m"] for r in tail)
        contact = bool(tail) and all(max(r["jaw_gaps_m"]) < .001 for r in tail)
        safe = all(r["forbidden_contact_N"] <= env.criteria["forbidden_contact_N"] for r in trace)
        outcome.update(status="completed", evaluated_ticks=len(trace), stop_reason=env.reason,
                       max_lift_m=max(lifts, default=0.), final_lift_m=last["pieces"][target]["pos"][2] - z0,
                       stable_lift_0_2s=lifted, both_jaws_near_last_0_2s=contact,
                       no_prohibited_contact=safe, max_neighbour_displacement_m=float(neighbour),
                       grasp_gate_pass=bool(lifted and contact and safe and neighbour <= env.criteria["neighbour_displacement_m"] and "policy_rejection" not in outcome))
        if args.scope == "place":
            outcome.pop("grasp_gate_pass")
            report = env.score()
            outcome["physical_score"] = report
            outcome["placement_gate_pass"] = bool(report.get("placement_success") is True and safe
                and neighbour <= env.criteria["neighbour_displacement_m"] and "policy_rejection" not in outcome)
    except Exception as exc:
        outcome.update(status="error", error=f"{type(exc).__name__}: {exc}")
    finally:
        if process:
            process.stdin.close()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.terminate()
        if log:
            log.close()
        if env.world is not None:
            with gzip.open(args.output / "physical.json.gz", "wt") as stream:
                json.dump(env.evidence(), stream)
            write_json(args.output / "actions.json", env.actions)
        write_json(args.output / "inference.json", requests)
        write_json(args.output / "joint-limit-clipping.json", clipped)
        if gate:
            write_json(args.output / "release-readiness.json", gate.audit)
        write_json(args.output / "result.json", outcome)
        env.close()
    print(json.dumps(outcome, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "demo", "query", "cameras", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--mode", choices=("teacher240", "teacher30", "visual"), required=True)
    p.add_argument("--scope", choices=("grasp", "place"), default="grasp")
    p.add_argument("--seconds", type=float, default=8.)
    p.add_argument("--clip-joint-limits", action="store_true")
    p.add_argument("--release-readiness", action="store_true")
    p.add_argument("--remote-job", default="/home/training-ssh/training/jobs/visual-act-20261119-rgb-v1")
    p.add_argument("--remote-checkpoint", default="output")
    run(p.parse_args())
