"""Exercise data boundaries, goal/split safeguards and exact video frame selection."""

import copy
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from manipulation.dataset import (
    EpisodeDataset,
    build_index,
    compute_statistics,
    contiguous_runs,
)
from manipulation.episodes import (
    JOINTS,
    REAL_UNITS,
    load_collection,
    validate_episode,
    write_episode,
    write_goals_template,
)
from robot_calibration.records import sha256, write_json
from simulation.evaluation.check_episode import check_episode


def fixture_episode(key="one", group="session-one", offset=0):
    """Create internally consistent artificial observations; not robot commands."""

    rows = []

    for i in range(5):
        t = 0.1 + i * 0.1

        rows.append(
            {
                "source_sample": i,
                "time_s": t,
                "observation_interval_s": [t, t + 0.001],
                "command_interval_s": [t + 0.002, t + 0.003],
                "state": [float(offset + i)] * 5 + [10.0],
                "action": [float(offset + i + 1)] * 5 + [12.0],
                "frames": {
                    view: {
                        "frame": i,
                        "read_start_s": t - 0.04,
                        "read_end_s": t - 0.02,
                        "age_s": 0.02,
                        "fresh": True,
                    }
                    for view in ("fixed", "wrist")
                },
                "eligible": True,
                "exclusion_reasons": [],
            }
        )

    return {
        "schema_version": 1,
        "episode_id": key,
        "domain": "real",
        "split_group": group,
        "joint_order": JOINTS,
        "units": REAL_UNITS,
        "action_type": "joint_position_targets",
        "coordinate_system": "test-calibration",
        "task": {
            "piece_id": "test-pawn",
            "source_square": "e2",
            "destination_square": None,
        },
        "interval_s": [0, 1],
        "max_frame_age_s": 0.15,
        "segment_kind": "attempt",
        "reported_outcome": "success",
        "physical_outcome_verified": False,
        "imitation_candidate": True,
        "videos": {
            v: {"path": "unused.avi", "sha256": "0" * 64} for v in ("fixed", "wrist")
        },
        "samples": rows,
    }


def collection(root, episodes):
    """Write isolated test episodes with the same manifest checks as real imports."""
    root.mkdir()

    manifest = {"schema_version": 1, "status": "completed", "episodes": []}

    for ep in episodes:
        path = root / f"{ep['episode_id']}.json"

        write_episode(path, ep)
        manifest["episodes"].append(
            {"episode_id": ep["episode_id"], "file": path.name, "sha256": sha256(path)}
        )

    write_json(root / "manifest.json", manifest)


def label_goals(root, path):
    """Approve fixture goals only; no real recording is labelled by this helper."""
    write_goals_template(root, path)

    labels = json.loads(path.read_text())

    for value in labels["goals"].values():
        value.update(destination_square="e4", reviewer="unit-test fixture")

    write_json(path, labels)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()

        self.addCleanup(self.temp.cleanup)

        self.root = Path(self.temp.name) / "episodes"

    def test_unknown_goals_are_preview_only_and_reported_success_is_not_proof(self):
        episode = fixture_episode()

        collection(self.root, [episode])
        self.assertEqual(build_index(self.root)["windows"], [])

        index = build_index(self.root, preview=True)
        dataset = EpisodeDataset(self.root, index, include_images=False)

        self.assertEqual(len(dataset), 5)
        self.assertFalse(dataset[0]["observation"]["goal_known"])

        with self.assertRaisesRegex(ValueError, "Preview"):
            compute_statistics(dataset)

        result = check_episode(episode)

        self.assertEqual(result["data_status"], "valid")
        self.assertEqual(result["reported_outcome"], "success")
        self.assertIsNone(result["complete_transfer_success"])

    def test_chunks_stop_at_interventions_and_mask_the_tail(self):
        episode = fixture_episode()

        episode["samples"][2].update(eligible=False, exclusion_reasons=["hand_reset"])
        collection(self.root, [episode])

        index = build_index(self.root, horizon=4, preview=True)

        self.assertEqual(
            [(w["start"], w["stop"]) for w in index["windows"]],
            [(0, 2), (1, 2), (3, 5), (4, 5)],
        )

        dataset = EpisodeDataset(self.root, index, include_images=False)
        item = dataset[0]

        self.assertEqual(item["action_valid"], [True, True, False, False])
        self.assertEqual(item["action"][1:], [episode["samples"][1]["action"]] * 3)

        edited = copy.deepcopy(index)
        edited["windows"][0]["stop"] = 4

        with self.assertRaisesRegex(ValueError, "excluded sample"):
            EpisodeDataset(self.root, edited, include_images=False)

    def test_timestamp_and_source_index_gaps_start_new_runs(self):
        rows = fixture_episode()["samples"]
        rows[2]["time_s"] = 0.6
        rows[3]["time_s"] = 0.7
        rows[4]["time_s"] = 0.8
        rows[4]["source_sample"] = 9

        self.assertEqual(list(contiguous_runs(rows, 0.15)), [(0, 2), (2, 4), (4, 5)])

    def test_bad_timestamps_future_frames_and_nan_are_rejected(self):
        for mutation in ("future", "nan", "command", "duplicate"):
            with self.subTest(mutation=mutation):
                ep = fixture_episode()

                if mutation == "future":
                    ep["samples"][0]["frames"]["fixed"]["read_end_s"] = 9
                elif mutation == "nan":
                    ep["samples"][0]["state"][0] = float("nan")
                elif mutation == "command":
                    ep["samples"][0]["command_interval_s"] = [0, 0.01]
                else:
                    ep["samples"][1]["source_sample"] = 0

                self.assertTrue(validate_episode(ep))
                self.assertEqual(check_episode(ep)["data_status"], "invalid")

    def test_train_statistics_exclude_held_out_rows_and_padding_duplicates(self):
        collection(
            self.root, [fixture_episode(), fixture_episode("two", "session-two", 100)]
        )

        labels = Path(self.temp.name) / "goals.json"

        label_goals(self.root, labels)

        index = build_index(
            self.root,
            annotations=labels,
            assignments={"session-one": "train", "session-two": "test"},
            horizon=4,
        )
        dataset = EpisodeDataset(self.root, index, include_images=False)
        stats = compute_statistics(dataset)

        self.assertEqual(stats["rows"], 5)
        self.assertEqual(stats["state"]["mean"][0], 2)
        self.assertEqual(stats["action"]["mean"][0], 3)
        self.assertEqual(dataset[0]["observation"]["goal"], [12, 28])
        self.assertNotIn("reported_outcome", dataset[0]["observation"])

        index["windows"][-1]["split"] = "train"

        with self.assertRaisesRegex(ValueError, "split"):
            EpisodeDataset(self.root, index, include_images=False)

    def test_goal_labels_cannot_be_reused_for_a_different_collection(self):
        collection(self.root, [fixture_episode()])

        labels = Path(self.temp.name) / "goals.json"

        label_goals(self.root, labels)

        value = json.loads(labels.read_text())
        value["collection_sha256"] = "wrong"

        write_json(labels, value)

        with self.assertRaisesRegex(ValueError, "another collection"):
            build_index(self.root, annotations=labels)

    def test_mixed_calibrations_are_not_silently_merged(self):
        second = fixture_episode("two")
        second["coordinate_system"] = "different-calibration"

        collection(self.root, [fixture_episode(), second])

        with self.assertRaisesRegex(ValueError, "coordinate systems"):
            build_index(self.root, preview=True)

    def test_episode_tampering_and_overwrite_are_rejected(self):
        episode = fixture_episode()

        collection(self.root, [episode])

        with self.assertRaises(FileExistsError):
            write_episode(self.root / "one.json", episode)

        with (self.root / "one.json").open("a") as stream:
            stream.write(" ")

        with self.assertRaisesRegex(ValueError, "hash"):
            load_collection(self.root)

    @unittest.skipUnless(
        shutil.which("ffmpeg")
        and importlib.util.find_spec("PIL")
        and importlib.util.find_spec("numpy"),
        "Image integration requires ffmpeg and the analysis environment",
    )
    def test_decodes_the_requested_frame_not_nominal_playback_time(self):
        from PIL import Image

        work = Path(self.temp.name)

        for i, colour in enumerate(((255, 0, 0), (0, 255, 0), (0, 0, 255))):
            Image.new("RGB", (32, 24), colour).save(work / f"frame{i}.png")

        video = work / "test.avi"

        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-framerate",
                "30",
                "-i",
                str(work / "frame%d.png"),
                "-c:v",
                "mjpeg",
                "-q:v",
                "2",
                str(video),
            ],
            check=True,
        )

        episode = fixture_episode()
        episode["samples"] = episode["samples"][:1]

        for view in ("fixed", "wrist"):
            episode["samples"][0]["frames"][view]["frame"] = 1
            episode["videos"][view] = {"path": str(video), "sha256": sha256(video)}

        collection(self.root, [episode])

        dataset = EpisodeDataset(
            self.root,
            build_index(self.root, preview=True),
            cache_dir=work / "cache",
            image_size=(16, 12),
        )
        pixels = dataset[0]["observation"]["images"]["fixed"]

        self.assertEqual(pixels.shape, (3, 12, 16))
        self.assertGreater(pixels[1].mean(), 0.9)
        self.assertLess(pixels[0].mean(), 0.1)
        self.assertEqual(len(list((work / "cache").glob("*.png"))), 1)

        with video.open("ab") as stream:
            stream.write(b"tampered")

        with self.assertRaisesRegex(ValueError, "Video changed"):
            dataset[0]


if __name__ == "__main__":
    unittest.main()
