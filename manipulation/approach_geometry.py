"""Read collision meshes at a static query pose; never move an execution world.

The resulting enclosing boxes are conservative, not a replacement for the
runtime's exact full-arm collision checker. No hardware or new IK is used.
"""

import argparse
import importlib.util
import itertools
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from manipulation.approach import DEFAULT_CONFIG, check_approach, projected_bounds
from manipulation.observations import rigid_transform
from robot_calibration.records import read_json, sha256, write_json


def mesh_vertices(path):
    """Read the OBJ/binary-STL formats used by the frozen collision assets."""
    path = Path(path)

    if path.suffix.lower() == ".obj":
        vertices = [list(map(float, line.split()[1:4]))
                    for line in path.read_text().splitlines() if line.startswith("v ")]
    elif path.suffix.lower() == ".stl":
        raw = path.read_bytes()
        count = int.from_bytes(raw[80:84], "little")

        if len(raw) != 84 + 50 * count or count == 0:
            raise ValueError(f"Expected a nonempty binary STL: {path}")

        triangles = np.frombuffer(raw, offset=84, dtype=[
            ("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2"),
        ])
        vertices = triangles["vertices"].reshape(-1, 3)
    else:
        raise ValueError(f"Unsupported collision mesh format: {path}")

    vertices = np.asarray(vertices, dtype=float)

    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4 or not np.isfinite(vertices).all():
        raise ValueError(f"Invalid collision vertices: {path}")

    return vertices


def pose_matrix(p, position, quaternion):
    """Build a rigid metre-valued transform from PyBullet pose values."""
    transform = np.eye(4)
    transform[:3, :3] = np.asarray(p.getMatrixFromQuaternion(quaternion)).reshape(3, 3)
    transform[:3, 3] = position
    return rigid_transform(transform)


def collision_boxes(urdf, link, approach_from_link, p, hashes):
    """Project each collision hull separately, preserving URDF origin and scale."""
    hashes[str(urdf)] = sha256(urdf)
    boxes = []

    for collision in link.findall("collision"):
        mesh = collision.find("geometry/mesh")

        if mesh is None:
            raise ValueError("This adapter requires mesh collision geometry")

        path = (urdf.parent / mesh.attrib["filename"]).resolve()
        hashes[str(path)] = sha256(path)
        scale = np.array(list(map(float, mesh.get("scale", "1 1 1").split())))
        origin = collision.find("origin")
        xyz = [0, 0, 0] if origin is None else list(map(float, origin.get("xyz", "0 0 0").split()))
        rpy = [0, 0, 0] if origin is None else list(map(float, origin.get("rpy", "0 0 0").split()))
        local = pose_matrix(p, xyz, p.getQuaternionFromEuler(rpy))
        boxes.append(np.array(projected_bounds(mesh_vertices(path) * scale, approach_from_link @ local)))

    return boxes


def scene_from_query(world, p, robot_from_approach, descent_m):
    """Read current simulated joints/poses; all transforms are model coordinates.

    X must point from fixed toward moving finger; Z is the straight retreat
    direction. The caller constructs a separate static QueryWorld at the
    candidate's final OPEN-jaw pose. No joints, bodies or physics are changed.
    """
    approach_from_robot = np.linalg.inv(rigid_transform(robot_from_approach))
    hashes = {}
    robot_urdf = Path(world.cfg["asset_dir"]) / "robot_windows.urdf"
    root = ET.parse(robot_urdf).getroot()
    links = {link.get("name"): link for link in root.findall("link")}
    descendants = {"gripper_link"}

    while True:
        children = {j.find("child").get("link") for j in root.findall("joint")
                    if j.find("parent").get("link") in descendants}

        if children <= descendants:
            break

        descendants.update(children)

    gripper = {}

    for name in sorted(descendants):
        state = p.getLinkState(world.robot, world.link_index[name],
                              computeForwardKinematics=True, physicsClientId=world.client)
        transform = approach_from_robot @ pose_matrix(p, state[4], state[5])
        gripper[name] = collision_boxes(robot_urdf, links[name], transform, p, hashes)

    pieces = {}

    for piece in world.case["pieces"]:
        key = piece["key"]
        urdf = Path(world.geometry[piece["type"]]["urdf"])
        link = ET.parse(urdf).getroot().find("link")
        transform = approach_from_robot @ pose_matrix(p, *world.bottom_pose(key))
        pieces[key] = collision_boxes(urdf, link, transform, p, hashes)

    target_boxes = pieces.pop(world.case["target_key"])
    target = np.array([np.min([b[0] for b in target_boxes], axis=0),
                       np.max([b[1] for b in target_boxes], axis=0)])
    fingers = {}
    other = {}

    for name, boxes in gripper.items():
        tip_parts = []

        for index, box in enumerate(boxes):
            # Above the target, an enclosing mount can span across the jaw gap.
            # Keep it as an obstacle-tested gripper part, not an inner jaw face.
            if name in ("fixed_jaw_collision", "moving_jaw_so101_v1_link") and box[0, 2] < target[1, 2]:
                tip = box.copy()
                tip[1, 2] = min(tip[1, 2], target[1, 2])
                tip_parts.append(tip)

            other[f"{name}:{index}"] = box.tolist()

        if tip_parts:
            fingers[name] = [np.min([b[0] for b in tip_parts], axis=0).tolist(),
                             np.max([b[1] for b in tip_parts], axis=0).tolist()]

    if not {"fixed_jaw_collision", "moving_jaw_so101_v1_link"} <= fingers.keys():
        raise ValueError("Both model fingers must extend below the target top at the supplied end pose")

    fixed = fingers["fixed_jaw_collision"]
    moving = fingers["moving_jaw_so101_v1_link"]
    capture = target.copy()
    capture[0, 2] = max(target[0, 2], min(fixed[0][2], moving[0][2]))
    relevant = [b for b in target_boxes if b[1, 2] > capture[0, 2]]
    capture[:, :2] = [np.min([b[0, :2] for b in relevant], axis=0),
                      np.max([b[1, :2] for b in relevant], axis=0)]
    obstacles = {f"piece:{key}:{i}": box.tolist()
                 for key, boxes in pieces.items() for i, box in enumerate(boxes)}

    # Their world AABBs are deliberately conservative for rotated boards.
    for name, body in (("board", world.board), ("table", world.table)):
        low, high = p.getAABB(body, physicsClientId=world.client)
        corners = list(itertools.product(*zip(low, high)))
        obstacles[name] = projected_bounds(corners, approach_from_robot)

    # The engine may inflate convex hulls beyond their raw mesh vertices. Keep
    # its actual endpoint distances too; a wrist error budget cannot waive the
    # planner's existing 2 mm collision clearance. A centred alternative needs
    # fresh IK and a new query, so these distances apply ONLY to this end pose.
    indices = {world.link_index[name] for name, boxes in gripper.items() if boxes}
    engine_distances = {}
    bodies = {"board": world.board, "table": world.table,
              **{f"piece:{key}": body for key, body in world.bodies.items()}}

    for name, body in bodies.items():
        points = [point for point in p.getClosestPoints(world.robot, body, distance=0.05,
                                                       physicsClientId=world.client)
                  if point[3] in indices]
        label = "target" if name == f"piece:{world.case['target_key']}" else f"obstacle:{name}"
        engine_distances[label] = min((point[8] for point in points), default=0.05)

    return dict(
        scene_complete=True, descent_m=descent_m,
        fixed_finger=fixed, moving_finger=moving,
        target=target.tolist(), target_capture=capture.tolist(),
        target_parts={str(i): b.tolist() for i, b in enumerate(target_boxes)},
        other_gripper=other, obstacles=obstacles,
        engine_endpoint=dict(clearances_m=engine_distances, minimum_required_m=0.002,
                             query_distance_m=0.05),
        provenance=dict(source="static_simulation_collision_meshes", mesh_sha256=hashes,
                        robot_from_approach=np.asarray(robot_from_approach).tolist(),
                        note="Raw collision-mesh boxes; engine collision margins and full-arm checks remain separate. Not a measured hardware opening."),
    )


def extract(workspace, query_path, candidate):
    """Create a separate static query world, extract geometry, and disconnect.

    The candidate supplies five model joint radians, gripper radians, the
    robot_from_approach transform and descent_m. This does not solve IK or
    execute the proposed Cartesian descent. Use one frozen runtime per process.
    """
    from manipulation.board_model import install
    from simulation.tools.check_environment import ENTRY_REL

    workspace = Path(workspace).resolve()
    query_path = Path(query_path).resolve()
    state = np.asarray([*candidate["arm_q_rad"], candidate["gripper_q_rad"]], dtype=float)

    if state.shape != (6,) or not np.isfinite(state).all():
        raise ValueError("Candidate needs five arm and one gripper model-radian values")

    if not (workspace / "materialization.json").is_file():
        raise ValueError("Prepare a portable simulation workspace first")

    spec = importlib.util.spec_from_file_location("approach_runtime", workspace / ENTRY_REL)
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    install()

    runtime = entry.recorder.S.E
    p = runtime.p
    cfg = read_json(query_path)
    cfg["diagnostic_threshold"] = 0.002
    factory = entry.build_factory(p, runtime.QueryWorld, [])
    world = factory(cfg, cfg.get("case", cfg), state[:5].tolist(), float(state[5]))

    try:
        for joint, value in zip([*world.arm_joints, world.gripper_joint], state):
            info = p.getJointInfo(world.robot, joint, physicsClientId=world.client)

            if not info[8] <= value <= info[9]:
                raise ValueError(f"Candidate outside model joint limits: {info[1].decode()}")

        scene = scene_from_query(world, p, candidate["robot_from_approach"], candidate["descent_m"])
        scene["provenance"].update(
            query_sha256=sha256(query_path), candidate=candidate,
            materialization_sha256=sha256(workspace / "materialization.json"),
            physics_steps=world.steps,
        )
        return scene
    finally:
        world.close()


def main():
    """Write model geometry and its offline screen to a new output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(args.output)

    scene = extract(args.workspace, args.query, read_json(args.candidate))
    report = check_approach(scene, read_json(args.config))
    args.output.mkdir(parents=True)
    write_json(args.output / "scene.json", scene)
    write_json(args.output / "report.json", report)
    print(json.dumps({k: report[k] for k in ("status", "actual_opening_m", "target_width_m")}, indent=2))


if __name__ == "__main__":
    main()
