"""One-case hybrid integration gate using existing planner and stage supervisor.

The approach is a replayed verified planner-prefix fixture. Carry and retreat
replan from measured joints and synthetic wrist feedback. ACT gets RGB/joints
only. Remote inference pauses simulation; this is not a real-time benchmark.
"""
import argparse
import base64
from collections import deque
import gzip
from io import BytesIO
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image

from manipulation.evaluate_visual_grasp import receive
from manipulation.rollout import RolloutEnv
from manipulation.staged import PlannerRoutes, StagedController
from robot_calibration.records import read_json, write_json, sha256


class VisualActor:
    sample_stride = 8
    statistics = {}

    def __init__(self, env, scope, job, checkpoint, output):
        self.env, self.control_scope = env, scope
        self.audit = []
        self.log = (output / (scope + "-worker.log")).open("w")
        self.process = subprocess.Popen([
            "ssh", "-F", "training-desktop.ssh", "training-desktop", "wsl", "-d", "Ubuntu-22.04", "-u", "training-ssh", "--",
            job + "/venv/bin/python", "-u", job + "/manipulation/visual_inference.py", "--checkpoint", job + "/" + checkpoint,
        ], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1)
        self.identity = receive(self.process)
        if not self.identity.get("ready"):
            raise RuntimeError("Visual worker not ready")
        self.reset()

    def reset(self):
        self.tick = 0
        self.chunk = self.action = None
        self.readiness = deque()

    def ready_to_handoff(self, observation):
        """Require camera-estimated lift and stationary jaws over distinct captures.

        This uses the public wrist estimate, never simulator contact/pose truth.
        The gate can be fooled by perception errors and is not proof of grasp.
        """
        f = observation["wrist_feedback"]
        stamp = f["captured_at_s"]
        error = np.asarray(f["destination_error_board_m"])
        valid = (f["position_valid"] and f.get("orientation_valid", False)
                 and f["age_s"] <= .2 and f["confidence"] >= .8
                 and np.isfinite(error).all() and error[2] >= .003)
        if not valid:
            self.readiness.clear()
        elif not self.readiness or stamp > self.readiness[-1][0]:
            self.readiness.append((stamp, observation["state"][5], error.copy()))
            while self.readiness and stamp - self.readiness[0][0] > .4 + 1e-8:
                self.readiness.popleft()
        ready = False
        if len(self.readiness) >= 3:
            times, jaws, poses = zip(*self.readiness)
            positions = np.asarray(poses)
            ready = (times[-1] - times[0] >= .3 - 1e-8 and max(jaws) - min(jaws) <= .005
                     and np.linalg.norm(positions - positions.mean(0), axis=1).max() <= .003)
        self.audit.append({"handoff_time_s": observation["time_s"], "wrist_capture_s": stamp,
                           "estimated_height_m": float(error[2]), "ready": bool(ready)})
        return bool(ready)

    def observe_action(self, observation, action):
        self.reset()  # Inactive stages cannot retain queued commands.

    def record_applied_action(self, action):
        self.reset()

    def defer_release(self, measured):
        self.reset()

    def __call__(self, observation):
        if self.tick % 8 == 0:
            if self.tick % 24 == 0:
                request = {"state": observation["state"]}
                for v in ("fixed", "wrist"):
                    buffer = BytesIO()
                    Image.fromarray(self.env.reader.render(v)).save(buffer, format="PNG")
                    request[v] = base64.b64encode(buffer.getvalue()).decode("ascii")
                began = time.monotonic()
                self.process.stdin.write(json.dumps(request) + "\n")
                self.process.stdin.flush()
                self.chunk = receive(self.process)
                self.audit.append({"tick": self.tick, "latency_s": time.monotonic() - began,
                                   "prediction": self.chunk})
            j = self.tick // 8 % 3
            raw = np.asarray(self.chunk["arm"][j])
            limits = np.asarray(self.env.limits)
            bounded = np.clip(raw, limits[:, 0] + 1e-6, limits[:, 1] - 1e-6)
            self.action = {"arm_targets": bounded.tolist(),
                           "gripper_intent": ("open", "close", "hold")[self.chunk["intent"][j]]}
            self.audit.append({"tick": self.tick, "clip_max_rad": float(np.max(np.abs(raw - bounded)))})
        self.tick += 1
        return dict(self.action)

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.terminate()
        self.log.close()


def run(args):
    ep = read_json(args.demo / "episode_000.json")
    rows = ep["samples"]
    start = next(i for i, r in enumerate(rows) if r["phase"] == "descend")
    query, plan = read_json(args.query), read_json(args.plan)
    plan["approach_config"] = read_json(Path("manipulation/configs/grasp_planning.json"))
    env = RolloutEnv(args.workspace, args.query, ep["gripper_controller"], rows[0]["state"],
                     max_steps=24000, wrist_feedback_config=read_json(Path("manipulation/configs/wrist_feedback_full_pose.json")))
    env.cameras = read_json(args.cameras)
    args.output.mkdir(parents=True, exist_ok=False)
    actors, planner, controller = {}, None, None
    result = {"scope": "same-training-case hybrid integration", "status": "running",
              "approach": "verified saved planner-prefix fixture",
              "carry_and_retreat": "live PlannerRoutes using measured joints and synthetic wrist pose",
              "policy_inputs": "fixed/wrist RGB and measured joints only",
              "real_time_validated": False,
              "input_sha256": {"episode": sha256(args.demo / "episode_000.json"),
                               "query": sha256(args.query), "plan": sha256(args.plan)}}
    try:
        obs = env.reset()
        env.reader.prepare_visuals()
        for row in rows[:start]:
            obs, done, _ = env.step({"arm_targets": row["action"], "gripper_intent": row["gripper_intent"]}, control_stage="approach")
            if done:
                raise RuntimeError("Approach fixture failed: " + str(env.reason))
        for scope, ckpt in (("grasp", "output"), ("place", "output-place")):
            actors[scope] = VisualActor(env, scope, args.remote_job, ckpt, args.output)
        planner = PlannerRoutes(env.runtime, query, plan,
                                args.workspace / "reachability_eval/model/so101_new_calib.urdf",
                                obs["state"], planner_lowering=False)
        cfg = read_json(Path("manipulation/configs/staged.json"))
        controller = StagedController(actors["grasp"], actors["place"], planner, env.world.dt,
            ep["gripper_controller"]["open_position_rad"], env.limits, cfg,
            (ep["gripper_controller"]["open_position_rad"] - ep["gripper_controller"]["close_limit_rad"])
            / ep["gripper_controller"]["open_speed_rad_s"],
            release_readiness=read_json(Path("manipulation/configs/release_readiness.json")))
        controller._enter("grasp", obs)
        while not env.done:
            action = controller(obs)
            if action is None:
                env.reason = controller.failure or "hybrid_finished"
                break
            obs, _, _ = env.step(action, control_stage=controller.stage)
        result.update(status="completed", controller_stage=controller.stage,
                      controller_failure=controller.failure, physical_score=env.score())
    except Exception as exc:
        result.update(status="error", error=f"{type(exc).__name__}: {exc}")
    finally:
        for name, actor in actors.items():
            write_json(args.output / (name + "-inference.json"), {"identity": actor.identity, "calls": actor.audit})
            actor.close()
        if controller:
            write_json(args.output / "handoffs.json", controller.transitions)
            if controller.release_gate:
                write_json(args.output / "release-readiness.json", controller.release_gate.audit)
        if planner:
            write_json(args.output / "planning-audits.json", planner.world.plan_audits)
            write_json(args.output / "pose-estimates.json", planner.pose_estimates)
            planner.close()
        if env.world is not None:
            with gzip.open(args.output / "physical.json.gz", "wt") as stream:
                json.dump(env.evidence(), stream)
            write_json(args.output / "actions.json", env.actions)
        env.close()
        write_json(args.output / "result.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "demo", "query", "plan", "cameras", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--remote-job", default="/home/training-ssh/training/jobs/visual-act-20261119-rgb-v1")
    run(p.parse_args())
