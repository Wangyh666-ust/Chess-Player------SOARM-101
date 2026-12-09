# Deployed chess-piece detector

The fixed and wrist camera workers use the same YOLOv8m weights, exported as `real_adapt_seed0.pt` and packaged as `best.pt`. The detector takes an upright board crop with the original camera perspective and returns piece classes, confidence scores and bounding boxes in crop pixels. The recognition service assigns detections to squares and combines the two cameras over time. [Recognition service and setup](README.md)

## Training lineage

1. **COCO initialization.** The project initialized YOLOv8m from COCO weights.
2. **Synthetic pretraining.** The project report, *Dual-View Chessboard State Recognition and Manipulation for an SO-ARM101 Robot*, describes 1,000 legal layouts from 129 games rendered from two cameras, giving 2,000 training views. Each pair shares its piece layout and lighting. The training export names `n2000_epoch005.pt` as the synthetic board-crop checkpoint used for real-image adaptation. The checkpoint name is the finest-grained provenance available in the handoff for that synthetic batch. [Blender generator and render settings](../vision_eval/photo_synthetic/README.md)
3. **Real-image fine-tuning.** The team kept both camera views of each real position in one split. Of 68 positions, 40 went to training, 12 to validation and 16 to testing. The run used 960-pixel inputs, batch size 8 and AdamW at a learning rate of 0.00005, with the first ten modules frozen. Validation selected seed 0, epoch 13 (one-based). The package records these settings in `training_parameters.json`.

The October R3 real-camera candidate has a separate fingerprint beginning `72997374`. The October 7 Dubrovnik experiment also has its own weights. Use the full seed-0 export digest below to identify the deployed detector. [October evaluation and checkpoint history](../REAL_VISION.en.md)

## Obtain and identify the export

Use [`docs/assets/soarm101_chess_vision_best.zip`](../docs/assets/soarm101_chess_vision_best.zip) from a full checkout or download [`soarm101_chess_vision_best.zip`](https://wangyh666-ust.github.io/Chess-Player------SOARM-101/assets/soarm101_chess_vision_best.zip) directly. It contains the weights, pinned Ultralytics requirement, prediction settings, class map, score helper and a fixed-camera validation crop with reference predictions.

| File | SHA-256 |
|---|---|
| `soarm101_chess_vision_best.zip` | `f885a016e047a3a01d1543bba1cda94eef0c46fefbcec9886a726ef4547df990` |
| `best.pt` | `e53a4dbb174e5c84740337a0e50b36f4b4a8fe8adda36560d2153eedc79d8450` |
| `yolo_full_scores_v1.py` | `70a6cbab5e7180dca4e45b2a552bd988c84c7659db6e1da6f3fce6a1a53e711f` |

## Reproduce the archived predictions on CPU

From the repository root on Linux, set `package` to the ZIP’s absolute path. Verify it and extract into a fresh directory outside the checkout. Run the following blocks in the same shell.

```sh
repo=$(pwd)
package="$repo/docs/assets/soarm101_chess_vision_best.zip"
detector_dir=$(mktemp -d)
printf '%s  %s\n' f885a016e047a3a01d1543bba1cda94eef0c46fefbcec9886a726ef4547df990 "$package" | sha256sum -c - &&
  unzip -q "$package" -d "$detector_dir" &&
  cd "$detector_dir" &&
  sha256sum -c SHA256SUMS.txt &&
  cmp yolo_full_scores_v1.py "$repo/recognition/vision_eval/yolo_full_scores_v1.py"
```

All nine entries in the packaged checksum manifest should report `OK`. The helper comparison succeeds silently. Use a Python environment with CPU-enabled PyTorch, matching torchvision, and the package’s `ultralytics==8.4.211`. With the environment active in the package directory, install the pinned dependency with `python -m pip install -r requirements.txt` before disconnecting. For an offline installation with a prepared wheel directory, use `python -m pip install --no-index --find-links /path/to/wheels -r requirements.txt`.

Run this check from the extracted directory. It uses the packaged `predict.json` settings, including `imgsz=960`, `conf=0.25`, and class-aware non-maximum suppression at `iou=0.50`. Each reference box must match one prediction of the same class within one pixel on all four edges. The comparison allows predictions to arrive in a different order.

```sh
export YOLO_OFFLINE=true YOLO_AUTOINSTALL=false
python - <<'PY'
import json
from pathlib import Path
from ultralytics import YOLO

settings = json.loads(Path("predict.json").read_text())
reference = json.loads(Path("example/expected_detections.json").read_text())
result = YOLO("best.pt").predict(
    "example/board_crop.png", device="cpu", verbose=False, **settings
)[0]
boxes = list(zip(result.boxes.cls.int().tolist(), result.boxes.xyxy.tolist()))
assert len(boxes) == reference["detections_count"] == 27
largest_error = 0.0
for expected in reference["detections"]:
    matches = []
    for index, (class_id, edges) in enumerate(boxes):
        if class_id == expected["class_id"]:
            error = max(abs(a - b) for a, b in zip(edges, expected["xyxy"]))
            if error <= 1.0:
                matches.append((index, error))
    assert len(matches) == 1, f"Unmatched or ambiguous box: {expected}"
    index, error = matches[0]
    boxes.pop(index)
    largest_error = max(largest_error, error)
print(f"Matched 27 detections. Largest box-edge difference: {largest_error:.4f} px")
PY
```

This checks reproducibility on one archived crop. The 27 boxes are reference predictions. Held-out detector accuracy and live board-state accuracy require labeled evaluation data.

## Use the weights with the recognition service

Set `model_path` in the installation’s `vision_eval/collection_config.json` to the persistent absolute path of the extracted `best.pt` on the recognition computer. Set `model_sha256` to the full `e53a4dbb…` digest above. Retain the installation’s writable `capture_root`. Class IDs 0–5 are white and 6–11 are black. Within each color the order is pawn, rook, knight, bishop, queen, king, as listed in the packaged `classes.json`. [Configuration example](vision_eval/collection_config.example.json) · [Service setup](README.md#ubuntu-recognition-service)
