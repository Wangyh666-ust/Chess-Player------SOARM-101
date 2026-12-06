import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from manipulation.train_visual_act import prepare


class VisualDataTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "episode"
        for v in ("fixed", "wrist"):
            (self.root / "recording" / v).mkdir(parents=True)
        rows = []
        for i in range(32):
            for v in ("fixed", "wrist"):
                Image.new("RGB", (4, 4), (i, 0, 0)).save(self.root / "recording" / v / f"{i:06d}.png")
            rows.append({"eligible": True, "phase": "source", "time_s": i / 30,
                         "command_interval_s": [i / 30, i / 30],
                         "frames": {v: {"frame": i, "read_end_s": i / 30} for v in ("fixed", "wrist")},
                         "state": [0.] * 6, "action": [float(i)] * 5, "gripper_intent": "open"})
        self.episode = {"imitation_candidate": True, "action_type": "arm_position_gripper_intent",
                        "samples": rows, "task": {}, "joint_order": [], "units": {}, "gripper_controller": {}}
        self.save()
        (self.root / "recording/physical-report.json").write_text(json.dumps({"complete_transfer_success": True}))

    def save(self):
        (self.root / "episode_000.json").write_text(json.dumps(self.episode))

    def test_failed_transfer_rejected(self):
        (self.root / "recording/physical-report.json").write_text(json.dumps({"complete_transfer_success": False}))
        with self.assertRaisesRegex(ValueError, "physically verified"):
            prepare(self.root, Path(self.tmp.name) / "data", "grasp")

    def test_missing_fresh_frame_breaks_contiguity(self):
        self.episode["samples"][10]["frames"]["wrist"]["read_end_s"] -= 1 / 30
        self.save()
        with self.assertRaisesRegex(ValueError, "contiguous"):
            prepare(self.root, Path(self.tmp.name) / "data", "grasp")

    def test_precommand_pairing_and_target_are_preserved(self):
        out = Path(self.tmp.name) / "data"
        prepare(self.root, out, "grasp")
        with np.load(out / "data.npz") as d:
            self.assertEqual(d["images"][17, 1, 0, 0, 0], 17)
            self.assertEqual(d["arm"][17, 0], 17.)
            self.assertEqual(d["state"].shape, (32, 6))

    def test_place_stops_at_first_release_request(self):
        for i, row in enumerate(self.episode["samples"]):
            row.update(phase="lower" if i < 30 else "open",
                       gripper_intent="hold" if i < 30 else "open")
        self.save()
        out = Path(self.tmp.name) / "place"
        prepare(self.root, out, "place")
        with np.load(out / "data.npz") as data:
            self.assertEqual(len(data["state"]), 31)
            self.assertEqual(data["grip"][-1], 0)


if __name__ == "__main__":
    unittest.main()
