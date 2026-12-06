"""Bounded stdin/stdout RGB inference worker for the isolated remote ACT environment."""
import argparse
import base64
import contextlib
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys


def serve(checkpoint):
    import numpy as np
    from PIL import Image
    import torch
    from lerobot.policies.act.modeling_act import ACTPolicy

    torch.set_num_threads(4)
    with contextlib.redirect_stdout(sys.stderr):
        policy = ACTPolicy.from_pretrained(checkpoint / "policy").cuda().eval()
    stats = torch.load(checkpoint / "normalization.pt", map_location="cuda", weights_only=True)
    mean = torch.tensor([.485, .456, .406], device="cuda")[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device="cuda")[None, :, None, None]
    print(json.dumps({"ready": True, "chunk_size": policy.config.chunk_size,
                      "checkpoint_sha256": hashlib.sha256((checkpoint / "policy/model.safetensors").read_bytes()).hexdigest(),
                      "normalization_sha256": hashlib.sha256((checkpoint / "normalization.pt").read_bytes()).hexdigest()}), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        state = torch.tensor(request["state"], device="cuda", dtype=torch.float32)[None]
        if state.shape != (1, 6) or not torch.isfinite(state).all():
            raise ValueError("Invalid measured state")
        batch = {"observation.state": (state - stats["state_mean"]) / stats["state_std"]}
        for view in ("fixed", "wrist"):
            with Image.open(BytesIO(base64.b64decode(request[view], validate=True))) as im:
                rgb = np.asarray(im.convert("RGB")).copy().transpose(2, 0, 1)
            if rgb.shape != (3, 180, 320):
                raise ValueError("Camera dimensions differ from training")
            batch["observation.images." + view] = (torch.from_numpy(rgb).cuda().float()[None] / 255 - mean) / std
        with torch.no_grad():
            prediction = policy.predict_action_chunk(batch)[0]
            arm = prediction[:, :5] * stats["arm_std"] + stats["arm_mean"]
        if not torch.isfinite(prediction).all():
            raise ValueError("Nonfinite model output")
        print(json.dumps({"arm": arm.cpu().tolist(),
                          "intent": prediction[:, 5:].argmax(-1).cpu().tolist()}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    serve(parser.parse_args().checkpoint)
