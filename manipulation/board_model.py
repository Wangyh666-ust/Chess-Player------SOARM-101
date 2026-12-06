"""Use the measured Blender board in new simulation queries and expert sessions.

The frozen runtime stays untouched. Its world classes receive two conditional
method adapters: legacy queries keep their original geometry. Exported meshes
and complete dimensions are pinned inside each new query's output directory.
"""

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / "assets/chess/board"


def digest(path):
    """Fingerprint the exact asset used, including manual Blender edits."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cell_geometry(dimensions, file, rank):
    """Return local cell centre and usable size in metres, excluding the slit."""
    sx = dimensions["grid_width_mm"] / 8000
    sy = dimensions["grid_depth_mm"] / 8000
    x, y = (file - 3.5) * sx, (rank - 3.5) * sy
    gap = dimensions["seam_mm"] / 1000

    if rank in (3, 4):
        y += (-1 if rank == 3 else 1) * gap / 4
        sy -= gap / 2

    return x, y, sx, sy


def surface_height(model):
    """Use the exported grid datum; preserve the convention of older snapshots."""
    dimensions = model["dimensions"]
    height = model.get("surface_height_m", (
        dimensions["thickness_mm"] + dimensions["feet_height_mm"]
    ) / 1000)

    if type(height) not in (int, float) or not math.isfinite(height) or height <= 0:
        raise ValueError("Board surface height must be a positive finite metre value")

    return height


def nearest_body_gap(p, client, body, obstacle):
    """Find the nearest surface without requesting distant mesh-triangle pairs.

    Large mesh queries can return malformed records in the current Bullet build.
    The first nonempty radius contains the global minimum: omitted points are
    farther away. Reject malformed records rather than silently discarding them.
    """
    for radius in (0.002, 0.005, 0.01, 0.02, 0.05, 0.1):
        points = p.getClosestPoints(body, obstacle, distance=radius, physicsClientId=client)

        if any(point[1] != body or point[2] != obstacle or not math.isfinite(point[8]) for point in points):
            raise RuntimeError("Invalid Bullet board-distance records; no clearance established")

        if points:
            return min(point[8] for point in points)

    raise ValueError("No board surface within the 100 mm query radius")


def export_mesh(output):
    """Blender-only: bake evaluated geometry, excluding the studio and lighting."""
    import bpy

    scene = bpy.data.scenes["Board • photo reference"]
    bpy.context.window.scene = scene
    controls = scene.objects["Board controls"]
    dimensions = json.loads((ASSET / "dimensions.json").read_text())

    # Refuse to pair a manually resized mesh with stale square coordinates.
    for key, value in dimensions.items():
        if type(value) in (int, float) and key in controls:
            if not math.isclose(float(controls[key]), value, abs_tol=1e-5):
                raise ValueError(f"Update dimensions.json to match Blender control {key}")

    graph = bpy.context.evaluated_depsgraph_get()
    baked = []
    square_tops = {}

    for obj in list(scene.objects):
        if obj.type not in ("MESH", "FONT", "CURVE") or obj.name == "Board studio floor":
            continue
        if obj.hide_render:
            continue

        evaluated = obj.evaluated_get(graph)
        mesh = bpy.data.meshes.new_from_object(evaluated, depsgraph=graph)
        mesh.transform(evaluated.matrix_world)
        mesh.calc_loop_triangles()
        baked.append(mesh)

        # Stickers also carry a square tag, but sit above the playing surface.
        if obj.get("square") == obj.name:
            square_tops[obj["square"]] = max(v.co.z for v in mesh.vertices)

    expected_squares = {f"{file}{rank}" for file in "abcdefgh" for rank in range(1, 9)}

    if set(square_tops) != expected_squares:
        raise ValueError("Board needs all 64 labelled squares to establish playing height")

    if max(square_tops.values()) - min(square_tops.values()) > 1e-6:
        raise ValueError("Grid is not planar; the current simulation expects one playing height")

    playing_height = sum(square_tops.values()) / 64

    # Plain OBJ with a colour atlas works in TinyRenderer without Blender.
    # Collision and visual geometry use the same triangles, in metre units.
    vertices = [v.co for mesh in baked for v in mesh.vertices]
    low = [min(v[i] for v in vertices) for i in range(3)]
    high = [max(v[i] for v in vertices) for i in range(3)]

    for i, key in enumerate(("width_mm", "depth_mm")):
        if abs(high[i] - low[i] - dimensions[key] / 1000) > 0.0001:
            raise ValueError(f"Evaluated board extent disagrees with {key}")

    materials = {}
    lines = ["mtllib board.mtl"]
    offset = 1

    for mesh in baked:
        lines.extend(f"v {v.co.x:.9f} {v.co.y:.9f} {v.co.z:.9f}" for v in mesh.vertices)

        for triangle in mesh.loop_triangles:
            material = mesh.materials[triangle.material_index] if mesh.materials else None
            name = f"material_{len(materials)}"

            if material not in materials:
                colour = tuple(material.diffuse_color[:3]) if material else (0.4, 0.4, 0.4)
                if material and material.use_nodes:
                    node = next((n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
                    if node:
                        colour = tuple(node.inputs["Base Color"].default_value[:3])
                materials[material] = (name, colour, len(materials) + 1)

            lines.append("usemtl " + materials[material][0])
            uv = materials[material][2]
            lines.append("f " + " ".join(f"{index + offset}/{uv}" for index in triangle.vertices))

        offset += len(mesh.vertices)

    output = Path(output)
    lines[1:1] = [f"vt {(index - 0.5) / len(materials)} 0.5"
                  for _, _, index in materials.values()]
    (output / "board.obj").write_text("\n".join(lines) + "\n")
    (output / "board.mtl").write_text("\n".join(
        f"newmtl {name}\nKd 1 1 1\nmap_Kd board.png\nKa 0 0 0\nKs 0 0 0"
        for name, _, _ in materials.values()
    ) + "\n")

    # TinyRenderer ignores per-face MTL diffuse colours; use one colour atlas.
    atlas = bpy.data.images.new("Board simulation colours", width=len(materials), height=1)
    atlas.pixels = [value for _, colour, _ in materials.values() for value in (*colour, 1)]
    atlas.filepath_raw = str(output / "board.png")
    atlas.file_format = "PNG"
    atlas.save()
    (output / "mesh-validation.json").write_text(json.dumps(dict(
        bounds_m=[low, high], vertices=len(vertices),
        surface_height_m=playing_height, square_tops_m=square_tops,
        triangles=sum(len(mesh.loop_triangles) for mesh in baked),
        scope="Evaluated board geometry only; no studio, cameras or lights",
    ), indent=2))


def prepare(query_path, output, session_path=None, blender=None):
    """Export a new board snapshot; retain robot pose but discard old piece poses."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    dimensions = json.loads((ASSET / "dimensions.json").read_text())
    binary = blender or ROOT / ".local-blender/blender-4.5.15-linux-x64/blender"
    with (output / "export.log").open("w") as log:
        subprocess.run([
            str(binary), "--background", str(ASSET / "model.blend"),
            "--python-exit-code", "1", "--python", str(Path(__file__).resolve()),
            "--", "--export", str(output),
        ], check=True, stdout=log, stderr=subprocess.STDOUT)

    query = json.loads(Path(query_path).read_text())
    query.pop("initial_snapshot", None)
    query["board_model"] = dict(
        dimensions=dimensions, mesh=str(output / "board.obj"),
        surface_height_m=json.loads((output / "mesh-validation.json").read_text())["surface_height_m"],
        mesh_sha256=digest(output / "board.obj"),
        material_sha256=digest(output / "board.mtl"),
        texture_sha256=digest(output / "board.png"),
        blend_sha256=digest(ASSET / "model.blend"),
        dimensions_sha256=digest(ASSET / "dimensions.json"),
        source="assets/chess/board/model.blend",
    )
    query["board_top_m"] = query["table_top_m"] + surface_height(query["board_model"])
    query["board_bottom_m"] = query["table_top_m"]
    query["board_half_xy_m"] = [dimensions[k] / 2000 for k in ("width_mm", "depth_mm")]
    query["cell_size_m"] = [dimensions[k] / 8000 for k in ("grid_width_mm", "grid_depth_mm")]

    (output / "query.json").write_text(json.dumps(query, indent=2) + "\n")

    if session_path:
        session = json.loads(Path(session_path).read_text())
        session["base_query"] = str(output / "query.json")
        # Keep split_group identity: a geometry variant is not an independent game.
        (output / "session.json").write_text(json.dumps(session, indent=2) + "\n")

    return query


def install():
    """Adapt shared world classes once, so planner and execution use the same board."""
    import pybullet as p
    import importlib
    import query_safety_bound_v1 as safety
    from query_world_snapshot_v1 import QueryWorld
    from resident_planner_staged_v2 import ResidentPlanner

    if getattr(QueryWorld, "_measured_board_adapter", False):
        return

    original_square, original_load = QueryWorld.square_xyz, QueryWorld._load_board

    def square_xyz(world, square):
        model = world.cfg.get("board_model")
        if model is None:
            return original_square(world, square)

        x, y, _, _ = cell_geometry(model["dimensions"], ord(square[0]) - ord("a"), int(square[1]) - 1)
        yaw = world.cfg["yaw_rad"]
        cx, cy = world.cfg["center_m"]
        c, s = math.cos(yaw), math.sin(yaw)
        return [cx + c*x - s*y, cy + s*x + c*y, world.cfg["board_top_m"]]

    def load_board(world):
        model = world.cfg.get("board_model")
        if model is None:
            return original_load(world)

        dimensions = model["dimensions"]
        expected_sizes = [dimensions[k] / 8000 for k in ("grid_width_mm", "grid_depth_mm")]
        expected_top = world.cfg["table_top_m"] + surface_height(model)

        if world.cfg["cell_size_m"] != expected_sizes or not math.isclose(
            world.cfg["board_top_m"], expected_top, abs_tol=1e-9
        ):
            raise ValueError("Query square targets disagree with the board mesh dimensions")

        mesh = Path(model["mesh"])
        for suffix, key in ((".obj", "mesh_sha256"), (".mtl", "material_sha256"), (".png", "texture_sha256")):
            if digest(mesh.with_suffix(suffix)) != model[key]:
                raise ValueError("Board asset changed; prepare a new board snapshot")

        # Retain the runtime's table, friction and single support-body convention.
        original_load(world)
        p.removeBody(world.board, physicsClientId=world.client)
        collision = p.createCollisionShape(
            p.GEOM_MESH, fileName=str(mesh), flags=p.GEOM_FORCE_CONCAVE_TRIMESH,
            physicsClientId=world.client,
        )
        visual = p.createVisualShape(p.GEOM_MESH, fileName=str(mesh), physicsClientId=world.client)
        world.board = p.createMultiBody(
            baseMass=0, baseCollisionShapeIndex=collision, baseVisualShapeIndex=visual,
            basePosition=[*world.cfg["center_m"], world.cfg["table_top_m"]],
            baseOrientation=p.getQuaternionFromEuler([0, 0, world.cfg["yaw_rad"]]),
            physicsClientId=world.client,
        )
        p.changeDynamics(world.board, -1, lateralFriction=world.friction,
                         restitution=0, collisionMargin=5e-5, physicsClientId=world.client)
        texture = p.loadTexture(str(mesh.with_suffix(".png")), physicsClientId=world.client)
        p.changeVisualShape(world.board, -1, textureUniqueId=texture, physicsClientId=world.client)

    QueryWorld.square_xyz = square_xyz
    QueryWorld._load_board = load_board
    QueryWorld._measured_board_adapter = True
    ResidentPlanner._LAYOUT_KEYS += ("board_model", "cell_size_m", "table_top_m")

    original_gap = safety.board_gap

    def board_gap(world, pose):
        if world.cfg.get("board_model") is None:
            return original_gap(world, pose)

        safety._set_piece(world, pose)
        return nearest_body_gap(p, world.client, world.bodies[world.case["target_key"]], world.board)

    # These modules imported the function by name; update every existing alias.
    for name in ("query_safety_bound_v1", "stage_routes_bound_v3",
                 "transfer_bridge_v2", "release_planner_bound_v1"):
        importlib.import_module(name).board_gap = board_gap


if __name__ == "__main__":
    if "--export" in sys.argv:
        export_mesh(sys.argv[sys.argv.index("--export") + 1])
    else:
        import argparse

        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--query", type=Path, required=True)
        parser.add_argument("--session", type=Path)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--blender", type=Path)
        args = parser.parse_args()
        prepare(args.query, args.output, args.session, args.blender)
        print(args.output / "query.json")
