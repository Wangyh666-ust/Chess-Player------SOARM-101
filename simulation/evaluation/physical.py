"""
Score recorded simulation measurements independently of the expert's success flag.

This is a development scorer for the supported non-capture transfers. A release
can pass placement while withdrawal fails. Missing or corrupt evidence is never
a success. Simulation contact tests do not measure real magnetic pickup force.
"""

import math


def tilt_degrees(quaternion):
    """Tilt of the piece's local vertical axis, independent of its yaw."""

    x, y, z, w = quaternion

    if abs(sum(v * v for v in quaternion) - 1) > 1e-5:
        raise ValueError("Invalid orientation quaternion")

    return math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y)))))


def score_transfer(evidence, criteria):
    """Evaluate complete per-tick evidence; return null scores if it is invalid."""

    unknown = {
        "physical_result": "inconclusive",
        "placement_success": None,
        "complete_transfer_success": None,
    }

    try:
        return _score(evidence, criteria)
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        return {**unknown, "reason": f"Missing or invalid physical evidence: {exc}"}


def _score(evidence, criteria):
    """Validate continuity first, then compute placement and whole-transfer checks."""

    if evidence.get("schema_version", 1) != 1:
        raise ValueError("Unsupported physical evidence version")

    for name, value in criteria.items():
        if name not in ("schema_version", "note") and (
            type(value) not in (int, float) or not math.isfinite(value) or value <= 0
        ):
            raise ValueError(f"Invalid criterion: {name}")

    for name, size in (("home_q", 5), ("source_xyz", 3), ("destination_xyz", 3)):
        values = evidence[name]

        if len(values) != size or not all(
            type(v) in (int, float) and math.isfinite(v) for v in values
        ):
            raise ValueError(f"Invalid {name}")

    rows = evidence["rows"]
    task = evidence["task"]
    target = task["piece_id"]
    dt = evidence["dt_s"]

    if not rows or type(dt) not in (int, float) or not math.isfinite(dt) or dt <= 0:
        raise ValueError("Empty trace or invalid timestep")

    if evidence["execution_error"] or evidence["reset_events"]:
        raise ValueError("Execution fault or forbidden reset")

    keys = set(rows[0]["pieces"])

    if target not in keys or task["source_square"] == task["destination_square"]:
        raise ValueError("Invalid target or transfer")

    for index, row in enumerate(rows):
        values = [
            row[name]
            for name in (
                "time_s",
                "support_N",
                "forbidden_contact_N",
                "tcp_z_m",
                "robot_target_gap_m",
            )
        ]
        values += row["state"] + row["jaw_forces_N"] + row["jaw_gaps_m"]

        if (
            len(row["state"]) != 6
            or len(row["jaw_gaps_m"]) != 2
            or len(row["jaw_forces_N"]) != 2
        ):
            raise ValueError("Invalid measurement dimensions")

        if set(row["pieces"]) != keys:
            raise ValueError("Piece identity set changed")

        for pose in row["pieces"].values():
            if len(pose["pos"]) != 3 or len(pose["quat"]) != 4:
                raise ValueError("Invalid pose dimensions")

            values += pose["pos"] + pose["quat"]

            tilt_degrees(pose["quat"])

        if not all(
            type(value) in (int, float) and math.isfinite(value) for value in values
        ):
            raise ValueError("Non-finite measurements")

        if row["step"] != index + 1 or abs(row["time_s"] - (index + 1) * dt) > 1e-7:
            raise ValueError("Missing, duplicated or mistimed physics tick")

    # Let initial resting contact settle before measuring neighbour displacement.
    baseline = next(
        (r for r in rows if r["phase"] == "home" and r["time_s"] >= 0.2), None
    )

    if baseline is None:
        raise ValueError("Missing settled initial scene")

    if (
        math.dist(baseline["pieces"][target]["pos"][:2], evidence["source_xyz"][:2])
        > criteria["xy_error_m"]
    ):
        raise ValueError("Target does not start on the requested source square")

    initial_z = baseline["pieces"][target]["pos"][2]
    maximum_rise = 0.0
    drop = False
    neighbour_shift = 0.0
    neighbour_tilt = 0.0
    released = False

    for index, row in enumerate(rows):
        pose = row["pieces"][target]
        maximum_rise = max(maximum_rise, pose["pos"][2] - initial_z)
        released = released or row["phase"] == "open"

        if not released and maximum_rise > criteria["lift_m"]:
            if (
                row["phase"] not in ("lower", "support")
                and row["support_N"] > criteria["support_N"]
            ):
                drop = True

            if (
                index
                and max(row["jaw_forces_N"]) < 0.001
                and min(row["jaw_gaps_m"]) > 0.0002
            ):
                previous = rows[index - 1]
                relative_z = pose["pos"][2] - row["tcp_z_m"]
                old_relative_z = (
                    previous["pieces"][target]["pos"][2] - previous["tcp_z_m"]
                )
                drop = drop or (relative_z - old_relative_z) / dt < -0.02

        if row["time_s"] >= baseline["time_s"]:
            for key in keys - {target}:
                neighbour_shift = max(
                    neighbour_shift,
                    math.dist(
                        row["pieces"][key]["pos"], baseline["pieces"][key]["pos"]
                    ),
                )
                neighbour_tilt = max(
                    neighbour_tilt, tilt_degrees(row["pieces"][key]["quat"])
                )

    opening = next((i for i, row in enumerate(rows) if row["phase"] == "open"), None)
    supported_ticks = 0

    if opening is not None:
        for row in reversed(rows[:opening]):
            if row["support_N"] <= criteria["support_N"]:
                break

            supported_ticks += 1

    settle = [r for r in rows if r["phase"] == "settle_board"]

    if settle and (
        opening is None
        or settle[0]["step"] <= rows[opening]["step"]
        or any(b["step"] != a["step"] + 1 for a, b in zip(settle, settle[1:]))
    ):
        raise ValueError("Settle must follow opening and be contiguous")

    aim = evidence["destination_xyz"]

    def placed(row):
        pose = row["pieces"][target]

        return (
            math.dist(pose["pos"][:2], aim[:2]) <= criteria["xy_error_m"]
            and tilt_degrees(pose["quat"]) <= criteria["tilt_deg"]
            and row["support_N"] > criteria["support_N"]
        )

    checks = {
        "lifted": maximum_rise > criteria["lift_m"],
        "supported_before_open": supported_ticks * dt + 1e-9
        >= criteria["support_before_open_s"],
        "settled_placement": len(settle) * dt + 1e-9 >= criteria["settle_s"]
        and all(placed(r) for r in settle),
        "no_drop": not drop,
        "no_prohibited_contact": max(r["forbidden_contact_N"] for r in rows)
        <= criteria["forbidden_contact_N"],
        "neighbours_preserved": neighbour_shift <= criteria["neighbour_displacement_m"]
        and neighbour_tilt <= criteria["tilt_deg"],
    }
    placement = all(checks.values())
    last = rows[-1]
    home_error = max(
        abs(math.degrees(a - b)) for a, b in zip(last["state"][:5], evidence["home_q"])
    )
    checks["final_placement"] = placed(last)
    checks["placement_preserved_after_settle"] = bool(settle) and all(
        placed(row) for row in rows[settle[-1]["step"] - 1 :]
    )
    checks["returned_home"] = (
        last["phase"] == "ready"
        and home_error <= criteria["home_error_deg"]
        and last["robot_target_gap_m"] >= criteria["target_clearance_m"]
    )

    return {
        "physical_result": "evaluated",
        "placement_success": placement,
        "complete_transfer_success": all(checks.values()),
        "checks": checks,
        "failed_checks": [name for name, passed in checks.items() if not passed],
        "final_xy_error_m": math.dist(last["pieces"][target]["pos"][:2], aim[:2]),
        "final_tilt_deg": tilt_degrees(last["pieces"][target]["quat"]),
        "home_error_deg": home_error,
        "max_neighbour_displacement_m": neighbour_shift,
        "support_before_open_s": supported_ticks * dt,
        "settle_s": len(settle) * dt,
    }
