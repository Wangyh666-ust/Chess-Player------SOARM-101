"""
Import reviewed recording segments into explicit, self-contained episode JSON.

An imported episode is a source segment, not necessarily a complete transfer.
Videos remain external and are referenced by path and hash. No goals, forces,
physical outcomes or missing commands are inferred during import.
"""

import argparse
import copy
import json
import math
from pathlib import Path

from robot_calibration.records import (
    ARM,
    read_json,
    read_rows,
    sha256,
    write_json,
)

from manipulation.gripper import ACTION_TYPE, INTENTS

JOINTS = [*ARM, "gripper"]
VIEWS = ("fixed", "wrist")
REAL_UNITS = {"arm": "calibration_centred_deg", "gripper": "normalized_0_100"}


def is_square(value):
    """Recognize algebraic board coordinates, such as e6."""

    return (
        isinstance(value, str)
        and len(value) == 2
        and value[0] in "abcdefgh"
        and value[1] in "12345678"
    )


def finite_number(value):
    """Reject booleans as well as NaN/infinity in numerical measurements."""

    return type(value) in (int, float) and math.isfinite(value)


def validate_episode(episode):
    """Return structural/timing errors, without certifying physical success.

    Image episodes require fresh causal frames for eligible samples. Structured
    episodes may omit images entirely. Actions must stay inside the segment.
    """

    errors = []

    try:
        if episode["schema_version"] != 1 or episode["joint_order"] != JOINTS:
            errors.append("Unsupported schema or joint order")

        if episode["domain"] not in ("real", "simulation"):
            errors.append("Unknown data domain")

        intent_actions = episode["action_type"] == ACTION_TYPE

        if episode["action_type"] not in ("joint_position_targets", ACTION_TYPE):
            errors.append("Unsupported action type")

        allowed_units = [REAL_UNITS, {"arm": "model_rad", "gripper": "model_rad"}]

        if episode["units"] not in allowed_units:
            errors.append("Unknown position units")

        if (
            not episode["episode_id"]
            or not episode["split_group"]
            or not episode["coordinate_system"]
        ):
            errors.append("Missing identity, split group or coordinate system")

        for key in ("source_square", "destination_square"):
            square = episode["task"][key]

            if square is not None and not is_square(square):
                errors.append(f"Invalid {key}")

        start, end = episode["interval_s"]

        if not all(finite_number(x) for x in (start, end)) or not 0 <= start < end:
            errors.append("Invalid segment interval")

        max_age = episode["max_frame_age_s"]

        if not finite_number(max_age) or max_age <= 0:
            errors.append("Invalid frame age bound")

        structured = episode.get("observation_type", "images_v1") == "structured_v1"

        if not structured and episode.get("feedback_contract") is not None:
            raise ValueError("Wrist feedback requires structured observations")

        if episode.get("observation_type", "images_v1") not in (
            "images_v1",
            "structured_v1",
        ):
            errors.append("Unknown observation type")

        if structured:
            from manipulation.observations import validate_context
            from manipulation.wrist_feedback import CONTRACT, feedback_features

            validate_context(episode["task_context"], episode["task"])

            if episode.get("feedback_contract") not in (None, CONTRACT):
                errors.append("Unknown wrist feedback contract")

        if set(episode["videos"]) != set(VIEWS) and not (
            structured and not episode["videos"]
        ):
            errors.append("Expected fixed and wrist video references")

        previous_time, previous_sample = -1, -1

        if not episode["samples"]:
            errors.append("Empty segment")

        for index, row in enumerate(episode["samples"]):
            label = f"sample {index}"
            t = row["time_s"]
            source_index = row["source_sample"]

            if not finite_number(t) or not start <= t < end or t <= previous_time:
                errors.append(f"{label}: nonmonotonic or out-of-segment time")

            if type(source_index) is not int or source_index <= previous_sample:
                errors.append(f"{label}: invalid source sample index")

            previous_time, previous_sample = t, source_index

            if episode.get("feedback_contract") is not None:
                feedback_features(row["wrist_feedback"], t)
            elif "wrist_feedback" in row:
                errors.append(f"{label}: wrist feedback needs an explicit episode contract")

            for name in ("state", "action"):
                values = row[name]

                expected = 5 if intent_actions and name == "action" else 6

                if len(values) != expected or not all(finite_number(x) for x in values):
                    errors.append(f"{label}: invalid {name} vector")
                elif (
                    expected == 6
                    and episode["units"] == REAL_UNITS
                    and not 0 <= values[-1] <= 100
                ):
                    errors.append(f"{label}: invalid normalized gripper {name}")

            if intent_actions and row.get("gripper_intent") not in INTENTS:
                errors.append(f"{label}: invalid gripper intent")

            obs_start, obs_end = row["observation_interval_s"]
            cmd_start, cmd_end = row["command_interval_s"]

            if (
                not all(
                    finite_number(x) for x in (obs_start, obs_end, cmd_start, cmd_end)
                )
                or not obs_start == t <= obs_end <= cmd_start <= cmd_end
            ):
                errors.append(f"{label}: observation must precede its command")

            if type(row["eligible"]) is not bool or not isinstance(
                row["exclusion_reasons"], list
            ):
                errors.append(f"{label}: invalid eligibility fields")

            if row["eligible"] and (
                row["exclusion_reasons"] or not episode["imitation_candidate"]
            ):
                errors.append(f"{label}: contradictory eligibility")

            if row["eligible"] and cmd_end >= end:
                errors.append(f"{label}: action crosses segment boundary")

            if set(row["frames"]) != set(episode["videos"]):
                errors.append(f"{label}: frames and video references disagree")

            for view in episode["videos"]:
                frame = row["frames"][view]

                if frame is None:
                    if row["eligible"]:
                        errors.append(f"{label}: missing {view} frame")

                    continue

                fs, fe = frame["read_start_s"], frame["read_end_s"]

                if (
                    type(frame["frame"]) is not int
                    or frame["frame"] < 0
                    or not all(finite_number(x) for x in (fs, fe))
                    or not 0 <= fs <= fe <= t
                ):
                    errors.append(f"{label}: invalid or future {view} frame")

                if row["eligible"] and (
                    not frame["fresh"] or fs < start or t - fe > max_age
                ):
                    errors.append(f"{label}: stale or boundary-crossing {view} frame")
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        errors.append(f"Malformed episode: {exc}")

    return errors


def write_episode(path, episode):
    """Validate and save one episode, refusing to replace an existing file."""

    errors = validate_episode(episode)

    if errors:
        raise ValueError("; ".join(errors[:5]))

    with Path(path).open("x") as stream:
        json.dump(episode, stream, indent=2, allow_nan=False)
        stream.write("\n")


def read_episode(path):
    """Load an episode and reject inconsistent measurements before use."""

    episode = read_json(Path(path))
    errors = validate_episode(episode)

    if errors:
        raise ValueError(f"{path}: {'; '.join(errors[:5])}")

    return episode


def load_collection(root):
    """Read a completed collection, checking each episode against its hash."""

    root = Path(root).resolve()
    manifest = read_json(root / "manifest.json")

    if manifest["status"] != "completed":
        raise ValueError("Episode import is incomplete")

    episodes = {}

    for item in manifest["episodes"]:
        path = (root / item["file"]).resolve()

        if not path.is_relative_to(root) or sha256(path) != item["sha256"]:
            raise ValueError(f"Invalid episode path or hash: {item['file']}")

        episode = read_episode(path)
        key = episode["episode_id"]

        if key in episodes or key != item["episode_id"]:
            raise ValueError("Duplicate or mismatched episode ID")

        episodes[key] = episode

    return manifest, episodes


def import_prepared_segments(prepared, output):
    """Preserve every prepared sample and exclusion in one episode per segment."""

    prepared, output = Path(prepared).resolve(), Path(output).resolve()
    source_manifest = read_json(prepared / "manifest.json")

    if source_manifest["status"] != "completed":
        raise ValueError("Preparation must complete before import")

    if any(source_manifest["units"][key] != value for key, value in REAL_UNITS.items()):
        raise ValueError("Unexpected prepared units")

    output.mkdir(parents=True, exist_ok=False)

    manifest = {
        "schema_version": 1,
        "status": "running",
        "episodes": [],
        "prepared_root": str(prepared),
        "prepared_manifest_sha256": sha256(prepared / "manifest.json"),
        "importer_sha256": sha256(Path(__file__)),
    }

    write_json(output / "manifest.json", manifest)

    video_hashes = {}

    try:
        for meta_path in sorted(
            prepared.glob("manual-recordings/*/trial-*/metadata.json")
        ):
            meta = read_json(meta_path)
            samples_path = meta_path.with_name("samples.jsonl")
            rows = read_rows(samples_path)

            for segment in meta["segments"]:
                selected = [
                    row for row in rows if row["segment_id"] == segment["segment_id"]
                ]

                if [row["source_sample"] for row in selected] != segment[
                    "source_sample_indices"
                ]:
                    raise ValueError(
                        "Prepared segment index does not match its samples"
                    )

                videos = {}

                for view in VIEWS:
                    path = Path(meta["video_paths"][view]).resolve()

                    if path not in video_hashes:
                        video_hashes[path] = sha256(path)

                    videos[view] = {"path": str(path), "sha256": video_hashes[path]}

                episode_id = f"episode_{len(manifest['episodes']):03d}"
                calibration_hash = meta["inputs_sha256"][
                    meta["trial"] + "/calibration.json"
                ]
                episode = {
                    "schema_version": 1,
                    "episode_id": episode_id,
                    "domain": "real",
                    "split_group": meta["split_group"],
                    "joint_order": JOINTS,
                    "units": REAL_UNITS,
                    "action_type": "joint_position_targets",
                    "coordinate_system": "lerobot-calibration:" + calibration_hash,
                    "task": {
                        "piece_id": Path(meta["trial"]).parts[-2],
                        "source_square": meta["source_square"],
                        "destination_square": None,
                    },
                    "interval_s": [segment["start_s"], segment["end_s"]],
                    "segment_kind": segment["kind"],
                    "reported_outcome": segment["outcome"],
                    "physical_outcome_verified": False,
                    "imitation_candidate": segment["imitation_candidate"],
                    "max_frame_age_s": source_manifest["max_frame_age_s"],
                    "videos": videos,
                    "provenance": {
                        "trial": meta["trial"],
                        "segment_id": segment["segment_id"],
                        "metadata_sha256": sha256(meta_path),
                        "samples_sha256": sha256(samples_path),
                        "limitations": source_manifest["limitations"],
                    },
                    "samples": [
                        {
                            "source_sample": row["source_sample"],
                            "time_s": row["time_s"],
                            "observation_interval_s": row["observation_interval_s"],
                            "command_interval_s": row["command_interval_s"],
                            "state": [row["arm_position_deg"][j] for j in ARM]
                            + [row["gripper_position_norm"]],
                            "action": [row["arm_command_deg"][j] for j in ARM]
                            + [row["gripper_command_norm"]],
                            "frames": row["frames"],
                            "eligible": row["imitation_candidate"],
                            "exclusion_reasons": row["exclusion_reasons"],
                        }
                        for row in selected
                    ],
                }
                path = output / f"{episode_id}.json"

                write_episode(path, episode)
                manifest["episodes"].append(
                    {
                        "episode_id": episode_id,
                        "file": path.name,
                        "sha256": sha256(path),
                        "samples": len(selected),
                        "eligible_samples": sum(
                            row["eligible"] for row in episode["samples"]
                        ),
                    }
                )

        if not manifest["episodes"]:
            raise ValueError("No prepared segments found")

        manifest["status"] = "completed"
    except BaseException as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(output / "manifest.json", manifest)

    return manifest


def merge_collections(roots, output):
    """Copy structured episodes with unique IDs; preserve source split groups/goals."""

    roots = [Path(root).resolve() for root in roots]

    if not roots or len(set(roots)) != len(roots):
        raise ValueError("Provide distinct source collections")

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(status="running", episodes=[], sources=[])
    goals = {}

    try:
        for source_index, root in enumerate(roots):
            _, episodes = load_collection(root)
            labels = read_json(root / "goals.json")
            source_hash = sha256(root / "manifest.json")

            if labels["collection_sha256"] != source_hash:
                raise ValueError("Source goal review is stale")

            manifest["sources"].append(dict(path=str(root), sha256=source_hash))

            for old_id, source in episodes.items():
                if source.get("observation_type") != "structured_v1" or source["videos"]:
                    raise ValueError("Merge currently supports structured, image-free episodes")

                episode = copy.deepcopy(source)
                key = f"source{source_index:03d}_episode{len(manifest['episodes']):03d}"
                episode["episode_id"] = key
                path = output / f"{key}.json"
                write_episode(path, episode)
                manifest["episodes"].append(dict(episode_id=key, file=path.name, sha256=sha256(path)))

                if old_id in labels["goals"]:
                    goals[key] = labels["goals"][old_id]

        manifest["status"] = "completed"
    except BaseException as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(output / "manifest.json", manifest)

    write_json(output / "goals.json", dict(
        collection_sha256=sha256(output / "manifest.json"), goals=goals,
        instructions="Inherited source reviews; split groups intentionally unchanged.",
    ))

    return manifest


def write_goals_template(root, output):
    """Write an editable goal-review file; unknown destinations stay null."""

    _, episodes = load_collection(root)
    value = {
        "collection_sha256": sha256(Path(root) / "manifest.json"),
        "instructions": "Review each candidate's actual requested transfer. Fill both squares and reviewer. Leave unknown goals null.",
        "goals": {
            key: {
                "source_square": ep["task"]["source_square"],
                "destination_square": None,
                "reviewer": None,
            }
            for key, ep in episodes.items()
            if ep["imitation_candidate"]
        },
    }

    with Path(output).open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    convert = commands.add_parser(
        "import", help="Import prepared segments into a new directory"
    )

    convert.add_argument("--prepared", type=Path, required=True)
    convert.add_argument("--output", type=Path, required=True)

    goals = commands.add_parser(
        "goals", help="Write a goal-review template without guessing labels"
    )

    goals.add_argument("--episodes", type=Path, required=True)
    goals.add_argument("--output", type=Path, required=True)

    merge = commands.add_parser("merge", help="Combine structured collections without splitting source groups")
    merge.add_argument("--collection", type=Path, action="append", required=True)
    merge.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()

    if args.command == "import":
        result = import_prepared_segments(args.prepared, args.output)

        print(f"Imported {len(result['episodes'])} segments into {args.output}")
    elif args.command == "merge":
        result = merge_collections(args.collection, args.output)
        print(f"Merged {len(result['episodes'])} episodes into {args.output}")
    else:
        write_goals_template(args.episodes, args.output)
        print(f"Goal review template: {args.output}")
