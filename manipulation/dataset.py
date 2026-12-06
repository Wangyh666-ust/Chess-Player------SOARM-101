"""
Build contiguous action chunks and load paired images for imitation learning.

Training indexes require reviewed goals. Preview indexes deliberately permit
unknown goals, but cannot produce training normalization statistics. No action
interpolation is used to conceal missing commands or excluded observations.
"""

import argparse
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import statistics
import subprocess
import tempfile

from manipulation.episodes import VIEWS, finite_number, is_square, load_collection
from manipulation.gripper import ACTION_TYPE, INTENTS
from robot_calibration.records import read_json, sha256

LOCAL_PHASES = {
    "grasp": {"source", "close", "hold"},
    "place": {"lower", "support", "open", "settle_board"},
}


def place_release_stop(rows):
    """Keep the first release command; later opening belongs to the supervisor."""
    return next((i + 1 for i, row in enumerate(rows)
                 if row['eligible'] and row.get('phase') in LOCAL_PHASES['place']
                 and row.get('gripper_intent') == 'open'), len(rows))


def target_runs(rows, max_gap_s, scope, release_handoff=False):
    """Restrict targets to one local stage; leave causal history untouched."""
    if scope not in ("transfer", *LOCAL_PHASES):
        raise ValueError("Unknown control scope")

    if scope != "transfer":
        if any(row["eligible"] and not row.get("phase") for row in rows):
            raise ValueError("Local ACT targets require recorded expert phase labels")

        rows = [dict(row, eligible=row["eligible"] and row["phase"] in LOCAL_PHASES[scope])
                for row in rows]

    if release_handoff:
        if scope != 'place':
            raise ValueError('Release handoff targets require place scope')
        stop = place_release_stop(rows)
        rows = [dict(row, eligible=row['eligible'] and i < stop) for i, row in enumerate(rows)]

    yield from contiguous_runs(rows, max_gap_s)


def contiguous_runs(rows, max_gap_s):
    """Yield [start, stop) runs without excluded rows, missing indices or large gaps."""

    start = None

    for index, row in enumerate(rows):
        adjacent = (
            index > 0
            and row["source_sample"] == rows[index - 1]["source_sample"] + 1
            and row["time_s"] - rows[index - 1]["time_s"] <= max_gap_s
        )

        if start is not None and (not row["eligible"] or not adjacent):
            yield start, index

            start = None

        if row["eligible"] and start is None:
            start = index

    if start is not None:
        yield start, len(rows)


def reviewed_goals(root, episodes, annotations):
    """Bind editable goal labels to this exact collection, leaving unknowns absent."""

    if annotations is None:
        return {}

    labels = read_json(Path(annotations))

    if labels["collection_sha256"] != sha256(Path(root) / "manifest.json"):
        raise ValueError("Goal labels belong to another collection")

    if set(labels["goals"]) - episodes.keys():
        raise ValueError("Goal labels reference an unknown episode")

    result = {}

    for key, goal in labels["goals"].items():
        if goal["reviewer"] is None:
            continue

        if not isinstance(goal["reviewer"], str) or not goal["reviewer"].strip():
            raise ValueError(f"Invalid reviewer: {key}")

        source, destination = goal["source_square"], goal["destination_square"]

        if not is_square(source) or not is_square(destination) or source == destination:
            raise ValueError(f"Reviewed goal must identify two distinct squares: {key}")

        if episodes[key].get("observation_type") == "structured_v1":
            task = episodes[key]["task"]

            if (source, destination) != (
                task["source_square"],
                task["destination_square"],
            ):
                raise ValueError("Reviewed goal conflicts with structured task context")

        result[key] = {
            "source_square": source,
            "destination_square": destination,
            "reviewer": goal["reviewer"],
        }

    return result


def split_groups(episodes, assignments=None):
    """Assign complete session/game groups; never randomly split adjacent frames."""

    groups = {ep["split_group"] for ep in episodes.values()}

    if assignments is None:
        return dict.fromkeys(groups, "train")

    if set(assignments) != groups or any(
        v not in ("train", "validation", "test") for v in assignments.values()
    ):
        raise ValueError("Assign every group exactly once to train, validation or test")

    return dict(assignments)


def build_index(
    root, annotations=None, assignments=None, horizon=10, max_gap_s=0.15, preview=False,
    sample_stride=1, control_scope="transfer",
):
    """Index fixed-length, masked action chunks without crossing a valid run."""

    if (
        type(horizon) is not int
        or horizon < 1
        or not finite_number(max_gap_s)
        or max_gap_s <= 0
    ):
        raise ValueError("Horizon and maximum time gap must be positive")

    if control_scope not in ("transfer", *LOCAL_PHASES):
        raise ValueError("Unknown control scope")

    if type(sample_stride) is not int or sample_stride < 1:
        raise ValueError("Sample stride must be a positive integer")

    _, episodes = load_collection(root)
    feedback_contracts = {ep.get("feedback_contract") for ep in episodes.values()}
    if len(feedback_contracts) != 1:
        raise ValueError("Do not mix episodes with and without wrist feedback")
    if len({ep.get("observation_type", "images_v1") for ep in episodes.values()}) != 1:
        raise ValueError("Do not mix structured and image observation contracts")

    if len({ep["action_type"] for ep in episodes.values()}) != 1:
        raise ValueError("Do not mix position-only and gripper-intent action contracts")

    goals = reviewed_goals(root, episodes, annotations)
    groups = split_groups(episodes, assignments)
    signatures = {
        (
            ep["domain"],
            ep["units"]["arm"],
            ep["units"]["gripper"],
            ep["coordinate_system"],
        )
        for ep in episodes.values()
    }

    if len(signatures) != 1:
        raise ValueError(
            "Mixed coordinate systems: establish an explicit calibrated conversion before combining data"
        )

    windows, exclusions = [], Counter()

    for key, episode in episodes.items():
        rows = episode["samples"]

        if not episode["imitation_candidate"]:
            exclusions["non_candidate_episode"] += len(rows)

            continue

        if not preview and key not in goals:
            exclusions["unreviewed_goal"] += len(rows)

            continue

        if episode.get("command_stride", sample_stride) != sample_stride:
            raise ValueError("Index sample stride must match the recorded command stride")

        exclusions["excluded_sample"] += sum(not r["eligible"] for r in rows)

        for start, stop in target_runs(rows, max_gap_s, control_scope,
                                       release_handoff=control_scope == 'place'):
            origin = next(a for a, b in contiguous_runs(rows, max_gap_s) if a <= start < b)
            check_intent_sampling(rows, origin, stop, sample_stride)
            first = start + (origin - start) % sample_stride

            for index in range(first, stop, sample_stride):
                windows.append(
                    {
                        "episode_id": key,
                        "start": index,
                        "stop": min(index + horizon * sample_stride, stop),
                        "split": (
                            "preview" if preview else groups[episode["split_group"]]
                        ),
                    }
                )

    return {
        "schema_version": 2,
        "control_scope": control_scope,
        "release_handoff": control_scope == 'place',
        "sample_stride": sample_stride,
        "mode": "preview" if preview else "training",
        "builder_sha256": sha256(Path(__file__)),
        "collection_sha256": sha256(Path(root) / "manifest.json"),
        "goals_sha256": sha256(Path(annotations)) if annotations else None,
        "horizon": horizon,
        "feedback_contract": next(iter(feedback_contracts)),
        "max_gap_s": max_gap_s,
        "goals": goals,
        "split_groups": groups,
        "coordinate_system": list(next(iter(signatures))),
        "exclusions": dict(exclusions),
        "windows": windows,
        "note": "Only recorded commands; variable host timing and unknown exposure delay remain. One group cannot provide an independent session test.",
    }


def check_intent_sampling(rows, start, stop, stride):
    """Reject a rate that skips a gripper transition, such as close before hold.

    Surviving transitions move to the next sampled boundary, by at most stride-1
    recording ticks. This timing change must be checked through physical replay.
    """

    if "gripper_intent" not in rows[start]:
        return

    def transitions(indices):
        values = []

        for i in indices:
            intent = rows[i]["gripper_intent"]

            if not values or intent != values[-1]:
                values.append(intent)

        return values

    if transitions(range(start, stop)) != transitions(range(start, stop, stride)):
        raise ValueError("Sample stride skips a gripper transition; use a smaller stride")


def write_index(path, index):
    """Save a new index without replacing another experiment's selection."""

    with Path(path).open("x") as stream:
        json.dump(index, stream, indent=2, allow_nan=False)
        stream.write("\n")


def validate_windows(index, episodes):
    """Reject edited/stale indexes that would bridge gaps or leak split groups."""

    horizon, gap = index["horizon"], index["max_gap_s"]
    if {ep.get("feedback_contract") for ep in episodes.values()} != {index.get("feedback_contract")}:
        raise ValueError("Index wrist feedback contract differs from episodes")
    stride = index.get("sample_stride", 1)
    scope = index.get('control_scope', 'transfer')
    release_handoff = index.get('release_handoff', False)
    if type(release_handoff) is not bool or (release_handoff and scope != 'place'):
        raise ValueError('Invalid release handoff target contract')

    if type(stride) is not int or stride < 1:
        raise ValueError("Invalid sample stride")

    if type(horizon) is not int or horizon < 1 or not finite_number(gap) or gap <= 0:
        raise ValueError("Invalid action window configuration")

    if index["mode"] not in ("preview", "training"):
        raise ValueError("Unknown index mode")

    signatures = {
        (
            ep["domain"],
            ep["units"]["arm"],
            ep["units"]["gripper"],
            ep["coordinate_system"],
        )
        for ep in episodes.values()
    }

    if signatures != {tuple(index["coordinate_system"])}:
        raise ValueError("Index coordinate system does not match the episodes")

    groups = split_groups(episodes, index["split_groups"])
    run_origins = {}
    selected_episodes = {window["episode_id"] for window in index["windows"]}
    release_stops = {}

    for key in selected_episodes:
        episode = episodes[key]
        if release_handoff:
            release_stops[key] = place_release_stop(episode['samples'])

        for start, stop in contiguous_runs(episode["samples"], gap):
            check_intent_sampling(episode["samples"], start, stop, stride)

            for i in range(start, stop):
                run_origins[key, i] = start

    for window in index["windows"]:
        episode = episodes[window["episode_id"]]
        start, stop = window["start"], window["stop"]

        if (
            type(start) is not int
            or type(stop) is not int
            or not 0 <= start < stop <= len(episode["samples"])
            or stop - start > horizon * stride
        ):
            raise ValueError("Invalid action chunk bounds")

        if episode.get("command_stride", stride) != stride:
            raise ValueError("Index sample stride must match the recorded command stride")

        rows = episode["samples"][start:stop]
        scope = index.get("control_scope", "transfer")

        if release_handoff and stop > release_stops[window['episode_id']]:
            raise ValueError('Action chunk continues after supervisor release handoff')

        if scope != "transfer" and list(target_runs(rows, gap, scope)) != [(0, len(rows))]:
            raise ValueError("Action chunk crosses its local control stage")

        # Inspect every raw row, including skipped ones, before downsampling.

        if not episode["imitation_candidate"] or list(contiguous_runs(rows, gap)) != [
            (0, len(rows))
        ]:
            raise ValueError(
                "Action chunk crosses an excluded sample or a time/index gap"
            )

        if (start - run_origins[window["episode_id"], start]) % stride:
            raise ValueError("Window does not start on its run's policy sampling grid")

        split = (
            "preview" if index["mode"] == "preview" else groups[episode["split_group"]]
        )

        if window["split"] != split:
            raise ValueError("An episode was moved outside its session/game split")

        if index["mode"] == "training":
            goal = index["goals"].get(episode["episode_id"], {})

            if (
                not isinstance(goal.get("reviewer"), str)
                or not goal["reviewer"].strip()
                or not is_square(goal.get("source_square"))
                or not is_square(goal.get("destination_square"))
                or goal["source_square"] == goal["destination_square"]
            ):
                raise ValueError("Training requires a reviewed transfer goal")

            if episode.get("observation_type") == "structured_v1" and any(
                goal[name] != episode["task"][name]
                for name in ("source_square", "destination_square")
            ):
                raise ValueError("Index goal conflicts with structured task context")


class EpisodeDataset:
    """
    A small map-style dataset usable by a future PyTorch DataLoader.

    Numeric fields remain lists; RGB images are float32 CHW arrays in [0, 1].
    Padding repeats the last action, with action_valid=False so its loss is masked.
    The current observation never includes future images or outcome labels.
    """

    def __init__(
        self,
        root,
        index,
        split=None,
        include_images=None,
        cache_dir=None,
        image_size=(320, 180),
    ):
        self.root = Path(root)
        self.index = read_json(Path(index)) if isinstance(index, (str, Path)) else index

        if self.index["collection_sha256"] != sha256(self.root / "manifest.json"):
            raise ValueError("Index belongs to another collection")

        _, self.episodes = load_collection(root)

        validate_windows(self.index, self.episodes)

        self.windows = [
            w for w in self.index["windows"] if split is None or w["split"] == split
        ]

        if not self.windows:
            raise ValueError(
                "No examples selected. Review missing goals, or build an explicit preview index."
            )

        kinds = {
            ep.get("observation_type", "images_v1") for ep in self.episodes.values()
        }

        if len(kinds) != 1:
            raise ValueError(
                "Do not mix structured and image observations in one dataset"
            )

        if include_images is None:
            include_images = kinds == {"images_v1"}

        if include_images and any(not ep["videos"] for ep in self.episodes.values()):
            raise ValueError(
                "This collection has no images; collect with --record-images for previews"
            )

        if len({ep["action_type"] for ep in self.episodes.values()}) != 1:
            raise ValueError("Do not mix action contracts")

        self.include_images = include_images
        self.cache_dir = Path(cache_dir) if cache_dir else None

        if include_images and self.cache_dir is None:
            raise ValueError("Specify a derived image cache directory")

        if len(image_size) != 2 or any(
            type(x) is not int or x <= 0 for x in image_size
        ):
            raise ValueError(
                "Image size must contain positive integer width and height"
            )

        self.image_size = tuple(image_size)
        self.checked_videos = set()

    def __len__(self):
        return len(self.windows)

    def _image(self, video, frame_index):
        """Decode an exact AVI frame once and cache its resized RGB pixels."""
        import numpy as np
        from PIL import Image

        path = Path(video["path"])
        stat = path.stat()
        identity = (str(path), stat.st_size, stat.st_mtime_ns, video["sha256"])

        if identity not in self.checked_videos:
            if sha256(path) != video["sha256"]:
                raise ValueError(f"Video changed: {path}")

            self.checked_videos.add(identity)

        width, height = self.image_size

        self.cache_dir.mkdir(parents=True, exist_ok=True)

        cached = (
            self.cache_dir / f"{video['sha256']}_{frame_index}_{width}x{height}.png"
        )

        if not cached.exists():
            # ponytail: decode on first access for this pilot; use sequential batch
            # extraction when profiling shows video seeks dominate large training runs.
            result = subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    str(path),
                    "-vf",
                    f"select=eq(n\\,{frame_index})",
                    "-frames:v",
                    "1",
                    "-f",
                    "image2pipe",
                    "-vcodec",
                    "png",
                    "pipe:1",
                ],
                check=True,
                capture_output=True,
            )

            with Image.open(BytesIO(result.stdout)) as image:
                rgb = image.convert("RGB").resize(
                    (width, height), Image.Resampling.BILINEAR
                )

                # Atomic publication prevents workers from reading a partial cache image.
                with tempfile.NamedTemporaryFile(
                    dir=self.cache_dir, suffix=".png", delete=False
                ) as temp:
                    temporary = Path(temp.name)

                try:
                    rgb.save(temporary)
                    temporary.replace(cached)
                finally:
                    temporary.unlink(missing_ok=True)

        with Image.open(cached) as image:
            return (
                np.asarray(image.convert("RGB"), dtype=np.float32).transpose(2, 0, 1)
                / 255.0
            )

    def __getitem__(self, index):
        window = self.windows[index]
        episode = self.episodes[window["episode_id"]]
        stride = self.index.get("sample_stride", 1)
        rows = episode["samples"][window["start"] : window["stop"] : stride]
        current, horizon = rows[0], self.index["horizon"]
        padding = horizon - len(rows)
        goal = self.index["goals"].get(episode["episode_id"])

        def square_index(square):
            return (int(square[1]) - 1) * 8 + ord(square[0]) - ord("a")

        observation = {
            "state": list(current["state"]),
            "goal_known": goal is not None,
            "goal": (
                [square_index(goal[k]) for k in ("source_square", "destination_square")]
                if goal
                else [-1, -1]
            ),
        }

        if episode.get("observation_type") == "structured_v1":
            import copy

            observation["task_context"] = copy.deepcopy(episode["task_context"])

            if episode.get("feedback_contract") is not None:
                observation["time_s"] = current["time_s"]
                observation["wrist_feedback"] = copy.deepcopy(current["wrist_feedback"])

        if self.include_images:
            observation["images"] = {
                view: self._image(
                    episode["videos"][view], current["frames"][view]["frame"]
                )
                for view in VIEWS
            }

        result = {
            "observation": observation,
            "action": [list(r["action"]) for r in rows]
            + [list(rows[-1]["action"]) for _ in range(padding)],
            "action_valid": [True] * len(rows) + [False] * padding,
            "action_offset_s": [
                r["command_interval_s"][0] - current["time_s"] for r in rows
            ]
            + [0.0] * padding,
            "episode_id": episode["episode_id"],
            "source_sample": current["source_sample"],
            "time_s": current["time_s"],
            "mode": self.index["mode"],
        }

        if episode["action_type"] == ACTION_TYPE:
            intents = [INTENTS.index(row["gripper_intent"]) for row in rows]
            result["gripper_intent"] = intents + [intents[-1]] * padding
            result["gripper_intent_classes"] = list(INTENTS)

        return result


def compute_statistics(dataset):
    """Calculate means/stds from unique training rows, never padding or held-out data."""

    if dataset.index["mode"] != "training":
        raise ValueError("Preview data cannot define training statistics")

    selected = {
        (w["episode_id"], i)
        for w in dataset.windows
        if w["split"] == "train"
        for i in range(w["start"], w["stop"])
    }

    if not selected:
        raise ValueError("No training rows")

    result = {
        "rows": len(selected),
        "collection_sha256": dataset.index["collection_sha256"],
    }

    for field in ("state", "action"):
        columns = list(
            zip(
                *(
                    dataset.episodes[key]["samples"][i][field]
                    for key, i in sorted(selected)
                )
            )
        )
        result[field] = {
            "mean": [statistics.mean(c) for c in columns],
            "std": [max(statistics.pstdev(c), 1e-6) for c in columns],
        }

    return result


def preview(dataset, output, count=6):
    """Render one example per selected episode, explicitly labelling unknown goals."""
    import numpy as np
    from PIL import Image, ImageDraw

    if Path(output).exists():
        raise FileExistsError(output)

    if count < 1 or not dataset.include_images:
        raise ValueError("Preview needs images and a positive count")

    grouped = {}

    for i, window in enumerate(dataset.windows):
        grouped.setdefault(window["episode_id"], []).append(i)

    indices = [items[len(items) // 2] for items in list(grouped.values())[:count]]
    width, height = dataset.image_size
    panel = Image.new("RGB", (2 * width, len(indices) * (height + 55)), "white")
    draw = ImageDraw.Draw(panel)

    for position, index in enumerate(indices):
        example = dataset[index]
        y = position * (height + 55)
        goal = dataset.index["goals"].get(example["episode_id"])
        label = (
            f"{goal['source_square']} -> {goal['destination_square']}"
            if goal
            else "UNKNOWN GOAL - preview only"
        )

        draw.text(
            (8, y + 5),
            f"{example['episode_id']} | sample {example['source_sample']} | {label}",
            fill="black",
        )
        draw.text(
            (8, y + 23),
            f"fixed / wrist | valid actions {sum(example['action_valid'])}/{dataset.index['horizon']}",
            fill="black",
        )

        for column, view in enumerate(VIEWS):
            pixels = (
                (example["observation"]["images"][view].transpose(1, 2, 0) * 255)
                .round()
                .astype(np.uint8)
            )

            panel.paste(Image.fromarray(pixels), (column * width, y + 50))

    panel.save(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("index")

    build.add_argument("--episodes", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--goals", type=Path)
    build.add_argument("--splits", type=Path)
    build.add_argument("--horizon", type=int, default=10)
    build.add_argument("--control-scope", choices=("transfer", "grasp", "place"), default="transfer")
    build.add_argument("--sample-stride", type=int, default=1)
    build.add_argument("--max-gap-s", type=float, default=0.15)
    build.add_argument("--preview-unlabelled", action="store_true")

    show = commands.add_parser("preview")

    show.add_argument("--episodes", type=Path, required=True)
    show.add_argument("--index", type=Path, required=True)
    show.add_argument("--cache", type=Path, required=True)
    show.add_argument("--output", type=Path, required=True)
    show.add_argument("--count", type=int, default=6)

    args = parser.parse_args()

    if args.command == "index":
        result = build_index(
            args.episodes,
            args.goals,
            read_json(args.splits) if args.splits else None,
            args.horizon,
            args.max_gap_s,
            args.preview_unlabelled,
            sample_stride=args.sample_stride,
            control_scope=args.control_scope,
        )

        write_index(args.output, result)
        print(
            json.dumps(
                {
                    "mode": result["mode"],
                    "windows": len(result["windows"]),
                    "exclusions": result["exclusions"],
                },
                indent=2,
            )
        )
    else:
        dataset = EpisodeDataset(
            args.episodes, args.index, cache_dir=args.cache, include_images=True
        )

        preview(dataset, args.output, args.count)
        print(f"Preview: {args.output}")
