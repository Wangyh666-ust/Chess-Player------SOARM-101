"""Visual ACT pilot: official LeRobot backbone with an explicit gripper-intent head.

This is a one-demonstration pipeline/overfit check, not a generalization benchmark.
Inputs are fixed/wrist RGB and six measured joints. Five absolute arm targets use
L1 loss; open/close/hold logits use cross entropy. The pressure controller remains
external. No six-position-action compatibility or deployment readiness is claimed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(root, output, scope):
    from PIL import Image

    episode_path = root / "episode_000.json"
    episode = json.loads(episode_path.read_text())
    report = json.loads((root / "recording/physical-report.json").read_text())
    if report.get("complete_transfer_success") is not True or not episode["imitation_candidate"]:
        raise ValueError("Only a physically verified successful demonstration may train")
    if episode["action_type"] != "arm_position_gripper_intent":
        raise ValueError("Expected five arm targets and explicit gripper intent")
    phases = {"grasp": {"descend", "source", "close", "hold", "lift"},
              "place": {"lower", "support", "open", "settle_board"},
              "transfer": None}[scope]
    rows = []
    image_pairs = []
    for row in episode["samples"]:
        if not row["eligible"] or (phases and row["phase"] not in phases):
            continue
        frames = row["frames"]
        # Use only fresh, pre-command paired images; never reuse old camera frames.
        if any(abs(frames[v]["read_end_s"] - row["time_s"]) > 1e-8 for v in ("fixed", "wrist")):
            continue
        if abs(row["command_interval_s"][0] - row["time_s"]) > 1e-8:
            raise ValueError("Observation/command alignment mismatch")
        pair = []
        for view in ("fixed", "wrist"):
            path = root / "recording" / view / f"{frames[view]['frame']:06d}.png"
            with Image.open(path) as im:
                pair.append(np.asarray(im.convert("RGB")).transpose(2, 0, 1))
        rows.append(row)
        image_pairs.append(pair)
        # Release requests hand control to the opening/settlement supervisor.
        if scope == "place" and row["gripper_intent"] == "open":
            break
    if len(rows) < 30:
        raise ValueError("Too few paired frames for a chunk")
    times = np.array([r["time_s"] for r in rows])
    if not np.allclose(np.diff(times), 1 / 30, atol=1e-8, rtol=0):
        raise ValueError("Pilot requires contiguous fresh frames at30Hz")
    intents = ["open", "close", "hold"]
    state = np.asarray([r["state"] for r in rows], dtype=np.float32)
    arm = np.asarray([r["action"] for r in rows], dtype=np.float32)
    grip = np.asarray([intents.index(r["gripper_intent"]) for r in rows])
    if not np.isfinite(state).all() or not np.isfinite(arm).all():
        raise ValueError("Nonfinite training values")
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "data.npz", state=state, arm=arm, grip=grip,
                        images=np.asarray(image_pairs, dtype=np.uint8), times=times)
    manifest = {"purpose": "one_episode_overfit_smoke_only", "scope": scope,
                "episode_sha256": digest(episode_path), "source": str(root.resolve()),
                "physical_report": report, "frames": len(rows), "control_hz": 30,
                "images": ["fixed", "wrist"], "task": episode["task"],
                "joint_order": episode["joint_order"], "units": episode["units"],
                "gripper_controller": episode["gripper_controller"],
                "data_sha256": digest(output / "data.npz"),
                "image_shape": list(np.asarray(image_pairs).shape[1:]),
                "rendering": episode.get("provenance", {}),
                "collection_manifest_sha256": digest(root / "manifest.json") if (root / "manifest.json").exists() else None,
                "control_boundary": "first release request" if scope == "place" else scope,
                "limitation": "Teacher targets sampled from240Hz at30Hz; closed-loop replay at30Hz remains required. No validation/test split or generalization claim."}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest), flush=True)


def train(data, output, steps, batch_size, horizon, seed):
    import torch
    import torch.nn.functional as F
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy

    if not torch.cuda.is_available() or not torch.version.hip:
        raise RuntimeError("Expected the remote ROCm GPU")
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    manifest = json.loads((data / "manifest.json").read_text())
    if digest(data / "data.npz") != manifest["data_sha256"]:
        raise ValueError("Dataset hash mismatch")
    output.mkdir(parents=True, exist_ok=False)
    arrays = np.load(data / "data.npz")
    state = torch.from_numpy(arrays["state"]).cuda()
    arm = torch.from_numpy(arrays["arm"]).cuda()
    grip = torch.from_numpy(arrays["grip"]).long().cuda()
    images = torch.from_numpy(arrays["images"]).cuda()
    state_mean, state_std = state.mean(0), state.std(0).clamp_min(0.01)
    arm_mean, arm_std = arm.mean(0), arm.std(0).clamp_min(0.01)
    state = (state - state_mean) / state_std
    arm = (arm - arm_mean) / arm_std
    height, width = images.shape[-2:]
    cfg = ACTConfig(input_features={
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(6,)),
        **{f"observation.images.{v}": PolicyFeature(type=FeatureType.VISUAL, shape=(3, height, width))
           for v in ("fixed", "wrist")}},
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(8,))},
        chunk_size=horizon, n_action_steps=3, device="cuda", push_to_hub=False)
    policy = ACTPolicy(cfg).cuda()
    optimizer = torch.optim.AdamW(policy.get_optim_params(), lr=cfg.optimizer_lr,
                                  weight_decay=cfg.optimizer_weight_decay)
    img_mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[None, :, None, None]
    img_std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[None, :, None, None]
    def batch(start):
        idx = start[:, None] + torch.arange(horizon, device="cuda")
        pad = idx >= len(state)
        idx = idx.clamp_max(len(state) - 1)
        targets = torch.cat([arm[idx], F.one_hot(grip[idx], 3).float()], -1)
        return {"observation.state": state[start],
                "observation.images": [(images[start, v].float() / 255 - img_mean) / img_std
                                       for v in range(2)],
                "action": targets, "action_is_pad": pad}, grip[idx]
    probe, probe_grip = batch(torch.linspace(0, len(state) - 1, 8, device="cuda").long())
    @torch.no_grad()
    def assess():
        policy.eval()
        pred = policy.model({k: v for k, v in probe.items() if k not in ("action", "action_is_pad")})[0]
        valid = ~probe["action_is_pad"]
        return {"training_probe_arm_mae_rad": float(((pred[..., :5] - probe["action"][..., :5]).abs() * arm_std)[valid].mean()),
                "training_probe_intent_accuracy": float((pred[..., 5:].argmax(-1)[valid] == probe_grip[valid]).float().mean())}
    initial = assess()
    print(json.dumps({"initial": initial, "parameters": sum(p.numel() for p in policy.parameters())}), flush=True)
    started = time.monotonic()
    for step in range(1, steps + 1):
        policy.train()
        b, g = batch(torch.randint(len(state), (batch_size,), device="cuda"))
        pred, (mu, logvar) = policy.model(b)
        valid = ~b["action_is_pad"]
        l1 = (pred[..., :5] - b["action"][..., :5]).abs()[valid].mean()
        ce = F.cross_entropy(pred[..., 5:][valid], g[valid])
        kl = (-0.5 * (1 + logvar - mu.square() - logvar.exp())).sum(-1).mean()
        loss = l1 + ce + cfg.kl_weight * kl
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 10, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 20 == 0 or step == steps:
            print(json.dumps({"step": step, "loss": float(loss.detach()), "l1": float(l1.detach()),
                              "intent_ce": float(ce.detach()), "kl": float(kl.detach()),
                              "grad_norm": float(norm), "elapsed_s": time.monotonic() - started}), flush=True)
    final = assess()
    policy.save_pretrained(output / "policy")
    torch.save({"state_mean": state_mean.cpu(), "state_std": state_std.cpu(),
                "arm_mean": arm_mean.cpu(), "arm_std": arm_std.cpu()}, output / "normalization.pt")
    result = {"status": "completed", "purpose": "one_episode_overfit_smoke_only",
              "steps": steps, "seed": seed, "batch_size": batch_size,
              "initial": initial, "final": final, "elapsed_s": time.monotonic() - started,
              "data_sha256": manifest["data_sha256"], "trainer_sha256": digest(__file__),
              "action_contract": "five absolute normalized joint targets plus three categorical intent logits; L1+CE+KL; external pressure controller",
              "inputs": "fixed/wrist RGB + measured joints only", "deployment_validated": False}
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scope", choices=("grasp", "place", "transfer"), default="grasp")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--horizon", type=int, default=30)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare, args.output, args.scope)
    elif args.data and min(args.steps, args.batch_size, args.horizon) > 0:
        train(args.data, args.output, args.steps, args.batch_size, args.horizon, args.seed)
    else:
        parser.error("Choose --prepare or --data and positive training sizes")
