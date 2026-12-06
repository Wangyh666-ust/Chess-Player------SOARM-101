"""Optional simulated free approach followed by bounded fixed-finger engagement.

The fixed jaw does not retract when the gripper opens. Descend at a separate
arm pose, then approach the established contact pose laterally before closing.
The ACT action contract and pressure controller stay unchanged. No hardware
mapping, tape model, calibration approval or frozen runtime edits are implied.
"""

from contextlib import contextmanager
import importlib
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from manipulation.approach import check_approach
from manipulation.approach_geometry import scene_from_query
from robot_calibration.records import read_json


def validate_config(config):
    """Keep a small explicit search; distances are metres and angles radians."""
    for key in ("clearance_margin_m", "contact_entry_max_m", "joint_sample_deg",
                "minimum_hover_m", "withdrawal_rise_m"):
        value = config[key]

        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be finite and positive")

    for key in ("retreat_offsets_m", "opening_increments_rad"):
        values = config[key]

        if not isinstance(values, list) or not 1 <= len(values) <= 4:
            raise ValueError(f"{key} needs one to four candidates")

        if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError(f"{key} must contain finite positive values")

    if max(config["retreat_offsets_m"]) > config["contact_entry_max_m"] or config["joint_sample_deg"] > 0.25:
        raise ValueError("Retreat exceeds contact-entry bound or joint sampling exceeds 0.25 degrees")

    if config["minimum_hover_m"] > 0.04:
        raise ValueError("Minimum hover exceeds the existing planner's 40 mm search ceiling")

    if math.hypot(max(config["retreat_offsets_m"]), config["withdrawal_rise_m"]) > config["contact_entry_max_m"]:
        raise ValueError("Diagonal withdrawal exceeds the contact-entry displacement bound")


def joint_samples(first, last, step_deg):
    """Include both endpoints; sample the same joint interpolation used in execution."""
    first, last = np.asarray(first, dtype=float), np.asarray(last, dtype=float)
    count = max(1, math.ceil(float(np.max(np.abs(last - first))) / math.radians(step_deg)))
    return np.linspace(first, last, count + 1).tolist()


def contact_frame(planner, q, g):
    """Derive horizontal fixed-to-moving direction from native contact points."""
    fixed = planner.geo.jaw(q, g, "fixed")
    moving = planner.geo.jaw(q, g, "moving")

    if fixed is None or moving is None:
        raise RuntimeError("approach: missing contact points")

    direction = np.asarray(moving[6]) - fixed[6]
    direction[2] = 0

    if np.linalg.norm(direction) < 0.001:
        raise RuntimeError("approach: contact direction is ambiguous")

    direction /= np.linalg.norm(direction)
    frame = np.eye(4)
    frame[:3, 0] = direction
    frame[:3, 1] = np.cross([0, 0, 1], direction)
    frame[:3, 3] = planner.w.bottom_pose(planner.w.case["target_key"])[0]
    return frame


def checked_edge(planner, first, last, opening, snapshot, config, *, engaging=False):
    """Check actual joint samples with the existing full-robot geometry guard.

    Free travel also requires the target margin. During explicit contact entry,
    only intended finger contact may consume that margin; penetration beyond
    the frozen geometry's 0.05 mm hard tolerance is still rejected. Neighbours,
    board, table and self-collision checks are never disabled.
    """
    world = planner.w
    target = snapshot[world.case["target_key"]]
    nodes = []
    start_position = planner._pose_fk(planner.kin, first)[:3, 3]
    links = {world.link_index["gripper_link"]}
    parents = {i: planner.p.getJointInfo(world.robot, i, physicsClientId=world.client)[16]
               for i in range(planner.p.getNumJoints(world.robot, physicsClientId=world.client))}

    while any(parent in links and child not in links for child, parent in parents.items()):
        links.update(child for child, parent in parents.items() if parent in links)

    fingers = {world.link_index[name] for name in ("fixed_jaw_collision", "moving_jaw_so101_v1_link")}
    bodies = {"board": world.board, "table": world.table, **world.bodies}

    for q in joint_samples(first, last, config["joint_sample_deg"]):
        verdict = planner.geo.check(q, opening, "close" if engaging else "descend", target)

        if not verdict["ok"]:
            raise RuntimeError(f"approach: full-robot check: {verdict.get('reason')}")

        planner._base._table_check(world, q)
        position = planner._pose_fk(planner.kin, q)[:3, 3]

        # Check the actual changing link poses, not only the endpoint boxes.
        # Contact entry consumes target clearance at the two fingers only.
        for name, body in bodies.items():
            checked_links = links - fingers if engaging and name == world.case["target_key"] else links
            points = planner.p.getClosestPoints(world.robot, body, distance=config["clearance_margin_m"],
                                                physicsClientId=world.client)

            if any(point[3] in checked_links and point[8] < config["clearance_margin_m"] for point in points):
                raise RuntimeError(f"approach: gripper clearance to {name} below configured margin")

        if engaging and np.linalg.norm(position - start_position) > config["contact_entry_max_m"]:
            raise RuntimeError("approach: contact entry exceeds its displacement bound")

        for which in ("fixed", "moving"):
            point = planner.geo.jaw(q, opening, which)
            gap = 0.05 if point is None else point[8]
            required = -0.00005 if engaging else max(0.002, config["clearance_margin_m"])

            if gap < required:
                raise RuntimeError(f"approach: {which} gap {gap:.6f} below {required:.6f}")

        nodes.append(dict(phase="source" if engaging else "descend", q=q, g=opening))

    return nodes


def plan(planner, action, center, config):
    """Produce the frozen runner's existing plan schema, or explicit diagnostics."""
    if action["hover_m"] < config["minimum_hover_m"]:
        return dict(ok=False, reason="approach: hover below configured minimum")

    if center.get("blocked") is not False or center.get("check_close", {}).get("ok") is not True:
        return dict(ok=False, reason="approach: invalid contact centre")

    query = read_json(Path(action["query"]))
    query["placement_yaw_deg"] = action.get("placement_yaw_deg", query.get("placement_yaw_deg", 0))
    planner._check_compat(query)
    q, contact_g = center["q_contact"], center["gcontact_rad"]
    snapshot = center["source_snapshot"]
    world = planner._acquire(query, q, contact_g)
    world.cfg = query
    planner.geo.reset(query["case"], snapshot, q, contact_g)
    frame = contact_frame(planner, q, contact_g)
    contact = planner._pose_fk(planner.kin, q)
    attempts = []

    for offset in config["retreat_offsets_m"]:
        goal = contact.copy()
        goal[:3, 3] -= offset * frame[:3, 0]
        solution = planner._solve(planner.kin, goal[:3, 3], Rotation.from_matrix(goal[:3, :3]).as_quat(), q)

        if not solution.get("pass"):
            attempts.append(dict(offset_m=offset, reason="approach: IK failed", solution=solution))
            continue

        open_q = solution["q"]

        for increment in config["opening_increments_rad"]:
            opening = contact_g + increment
            record = dict(offset_m=offset, opening_rad=opening, open_q=open_q)
            attempts.append(record)

            if not planner.geo.lo <= contact_g < opening <= planner.geo.hi:
                record["reason"] = "approach: opening outside URDF limits"
                continue

            planner.geo.reset(query["case"], snapshot, open_q, opening)
            scene = scene_from_query(world, planner.p, frame, float(action["hover_m"]))
            screen = check_approach(scene, config)
            record.update(screen_status=screen["status"], opening_m=screen["actual_opening_m"],
                          minimum_clearance_m=screen["current"]["minimum_clearance_m"],
                          limiting_pair=screen["current"]["limiting_pair"])

            if screen["status"] != "enough_clearance":
                record["reason"] = "approach: clearance margin"
                continue

            try:
                record["stage"] = "free_approach"
                approach = planner._pose_fk(planner.kin, open_q)
                hover = approach.copy()
                hover[2, 3] += float(action["hover_m"])
                home = planner._solve(planner.kin, hover[:3, 3], Rotation.from_matrix(hover[:3, :3]).as_quat(), open_q)

                if not home.get("pass"):
                    raise RuntimeError("approach: hover IK failed")

                target = snapshot[world.case["target_key"]]
                route = planner._routes.route(world, planner.geo, planner.kin, hover, approach,
                                               home["q"], opening, "descend", stationary=target)
                prefix = []
                previous = home["q"]

                for node in [*route, dict(q=open_q)]:
                    prefix.extend(checked_edge(planner, previous, node["q"], opening, snapshot, config))
                    previous = node["q"]

                record["stage"] = "contact_entry"
                prefix.extend(checked_edge(planner, open_q, q, opening, snapshot, config, engaging=True))
                record["prefix_nodes"] = len(prefix)
                record["stage"] = "closure"
                limit = max(planner.geo.lo, contact_g - math.radians(5))

                # Keep the original nominal closure sweep before dynamic pressure control.
                for g in np.linspace(opening, limit, math.ceil((opening - limit) / math.radians(0.5)) + 1):
                    verdict = planner.geo.check(q, float(g), "close", target)

                    if not verdict["ok"]:
                        raise RuntimeError(f"approach: closure sweep: {verdict.get('reason')}")

                    planner._base._table_check(world, q)

                record["stage"] = "lift_transfer_place_release"
                nominal = planner._routes.rebuild(world, planner.geo, planner.kin, snapshot,
                                                   q, contact_g, home["q"], opening, action["hover_m"], True)
                record["reason"] = "complete_geometric_plan"
                return dict(ok=True, case=query["case"], home_q=home["q"], contact_q=q,
                            g_open=opening, g_contact=contact_g, g_limit=limit,
                            source_snapshot=snapshot, prefix=prefix, nominal=nominal,
                            physics_steps=0, approach_attempts=attempts,
                            approach_config=config, hardware_validated=False)
            except RuntimeError as error:
                if not str(error).startswith("approach:") and planner._route_reason(error) is None:
                    raise

                record["reason"] = str(error)

    return dict(ok=False, reason="approach: bounded search exhausted", approach_attempts=attempts)


def withdrawal(planner, start, end, q, opening, snapshot, route, config):
    """Leave fixed-finger contact diagonally before the remaining vertical exit.

    The original exit planner still checks the opening sweep and return home.
    Only its vertical route is replaced; the target stays on the board.
    """
    failures = []

    for offset in config["retreat_offsets_m"]:
        planner.geo.reset(planner.w.case, snapshot, q, opening)
        frame = contact_frame(planner, q, opening)
        goal = start.copy()
        goal[:3, 3] -= offset * frame[:3, 0]
        goal[2, 3] += config["withdrawal_rise_m"]
        solution = planner._solve(planner.kin, goal[:3, 3], Rotation.from_matrix(goal[:3, :3]).as_quat(), q)

        if not solution.get("pass"):
            failures.append("withdrawal IK failed")
            continue

        try:
            retreat_q = solution["q"]
            nodes = checked_edge(planner, q, retreat_q, opening, snapshot, config, engaging=True)
            retreat = planner._pose_fk(planner.kin, retreat_q)
            hover = retreat.copy()
            hover[2, 3] = end[2, 3]
            vertical = route(planner.w, planner.geo, planner.kin, retreat, hover, retreat_q,
                             opening, "empty_exit", stationary=snapshot[planner.w.case["target_key"]])
            previous = retreat_q

            for node in vertical:
                nodes.extend(checked_edge(planner, previous, node["q"], opening, snapshot, config))
                previous = node["q"]

            return [dict(node, phase="empty_exit") for node in nodes]
        except RuntimeError as error:
            failures.append(str(error))

    raise RuntimeError(f"approach: withdrawal search exhausted: {failures}")


@contextmanager
def installed(config):
    """Temporarily adapt approach/exit construction; restore every alias on exit."""
    validate_config(config)
    from resident_planner_staged_v2 import ResidentPlanner

    original = ResidentPlanner._plan_impl
    modules = [importlib.import_module(name) for name in
               ("release_planner_bound_v1", "stage_routes_bound_v3", "staged_runner_v2")]
    original_exits = [module.plan_exit for module in modules]
    ik = importlib.import_module("tilt_ik_v1")
    base = importlib.import_module("tilt_route_base_v1")
    physics = importlib.import_module("pybullet")

    def adapted(planner, action, center, created_before):
        result = plan(planner, action, center, config)
        planner._stat(stage="separate_approach", hover_m=action["hover_m"],
                      placement_yaw_deg=action.get("placement_yaw_deg", 0),
                      ok=result["ok"], attempts=result.get("approach_attempts", []))
        return result

    ResidentPlanner._plan_impl = adapted

    def separate_exit(world, geo, kin, snapshot, q, g_start, gopen, home, route):
        planner = SimpleNamespace(w=world, geo=geo, kin=kin, p=physics,
                                  _solve=ik.solve_pose, _pose_fk=ik.pose_fk, _base=base)

        def exit_route(w, geometry, robot, start, end, seed, opening, phase, **kwargs):
            if phase != "empty_exit":
                return route(w, geometry, robot, start, end, seed, opening, phase, **kwargs)

            return withdrawal(planner, start, end, seed, opening, snapshot, route, config)

        return original_exits[0](world, geo, kin, snapshot, q, g_start, gopen, home, exit_route)

    for module in modules:
        module.plan_exit = separate_exit

    try:
        yield
    finally:
        ResidentPlanner._plan_impl = original

        for module, original_exit in zip(modules, original_exits):
            module.plan_exit = original_exit
