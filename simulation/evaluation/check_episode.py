"""
Check episode data integrity without accepting reported success as evidence.

Real imported segments still have no independent physical evidence and remain
unscored. Simulated episodes can reference hashed per-tick evidence; score it
again rather than trusting the expert or a previously saved report.
"""

import argparse
import gzip
import json
import math
from pathlib import Path

from manipulation.episodes import load_collection, validate_episode
from robot_calibration.records import sha256
from simulation.evaluation.physical import score_transfer


def check_episode(episode):
    """Report data errors, eligibility and unknown goals separately from outcomes."""

    errors = validate_episode(episode)

    report = {
        "episode_id": episode.get("episode_id"),
        "data_status": "invalid" if errors else "valid",
        "errors": errors,
        "samples": len(episode.get("samples", [])),
        "eligible_samples": sum(
            row.get("eligible") is True for row in episode.get("samples", [])
        ),
        "missing_goal_fields": [
            k
            for k in ("source_square", "destination_square")
            if episode.get("task", {}).get(k) is None
        ],
        "reported_outcome": episode.get("reported_outcome"),
        "placement_success": None,
        "complete_transfer_success": None,
        "physical_result": "not_evaluated",
        "reason": "No independent physical outcome scorer is connected; source labels are not proof.",
    }

    reference = episode.get("evaluation_evidence")

    if reference is not None and not errors:
        try:
            path = Path(reference["path"])

            if episode["domain"] != "simulation" or sha256(path) != reference["sha256"]:
                raise ValueError("Invalid simulation evidence domain/hash")

            with gzip.open(path, "rt") as stream:
                evidence = json.load(stream)

            warmup = reference.get("warmup_steps", 0)

            if type(warmup) is not int or warmup < 0:
                raise ValueError("Invalid evidence warm-up offset")

            if evidence["task"] != episode["task"] or len(evidence["rows"]) != (
                len(episode["samples"]) + warmup
            ):
                raise ValueError("Evidence belongs to another task or sample sequence")

            if warmup:
                if any(row["phase"] != "home" for row in evidence["rows"][:warmup]):
                    raise ValueError("Evidence warm-up contains active transfer phases")

                # Replay evidence is post-step; sample states precede each command.
                dt = evidence["dt_s"]

                for sample, row in zip(episode["samples"], evidence["rows"][warmup:]):
                    expected = sample["time_s"] + (warmup + 1) * dt

                    if not math.isclose(row["time_s"], expected, abs_tol=1e-7, rel_tol=0):
                        raise ValueError("Evidence timing does not match replay samples")

            report.update(score_transfer(evidence, reference["criteria"]))

            if report["physical_result"] == "evaluated":
                report.pop("reason", None)
        except (OSError, KeyError, ValueError, TypeError) as exc:
            report.update(physical_result="inconclusive", reason=str(exc))

    return report


def check_collection(root, verify_videos=False):
    """Check episode hashes/records and optionally hash every distinct video."""

    _, episodes = load_collection(root)
    checked = set()

    for episode in episodes.values():
        if verify_videos:
            for video in episode["videos"].values():
                identity = (video["path"], video["sha256"])

                if identity not in checked:
                    if sha256(Path(video["path"])) != video["sha256"]:
                        raise ValueError(f"Video changed: {video['path']}")

                    checked.add(identity)

    reports = [check_episode(ep) for ep in episodes.values()]

    return {
        "data_status": (
            "valid" if all(r["data_status"] == "valid" for r in reports) else "invalid"
        ),
        "episodes": reports,
        "samples": sum(r["samples"] for r in reports),
        "eligible_samples": sum(r["eligible_samples"] for r in reports),
        "verified_videos": len(checked),
        "physical_result": "see_episode_reports",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--verify-videos", action="store_true")
    parser.add_argument("--output", type=Path)

    args = parser.parse_args()
    report = check_collection(args.episodes, args.verify_videos)

    if args.output:
        with args.output.open("x") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")

    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "episodes"}, indent=2
        )
    )
    raise SystemExit(0 if report["data_status"] == "valid" else 1)
