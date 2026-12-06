"""Build the board asset from dimensions.json using Blender's Python.

Run this script through Blender, not system Python. Dimensions are in millimetres;
mesh coordinates are in metres. Geometry, live controls, studio setup, and
validation are built in that order. Saving overwrites model.blend.
"""

import bpy
import math
import sys
import numpy as np
import json
from pathlib import Path
from mathutils import Vector

# Keep asset inputs and outputs beside this script.
OUT = Path(__file__).resolve().parent
OUT.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.data.scenes.new("Board • photo reference")
bpy.context.window.scene = scene
scene.unit_settings.system = "METRIC"
scene.unit_settings.length_unit = "MILLIMETERS"
root = bpy.data.objects.new("Board controls", None)
scene.collection.objects.link(root)
root.empty_display_size = 0.03
PARAMS = json.loads((OUT / "dimensions.json").read_text())
for k, v in PARAMS.items():
    if type(v) not in (int, float):
        continue
    root[k] = float(v)
    root.id_properties_ui(k).update(
        min=0.01,
        max=1000,
        description="Millimetres; see dimensions.json for measured values and modeling assumptions.",
    )
root["notes"] = PARAMS["measurement_note"]
root["orientation"] = "Files +X, ranks +Y, a1 dark. Table Z=0; grid top = feet_height_mm + thickness_mm."
names = {
    "W": "width_mm",
    "D": "depth_mm",
    "T": "thickness_mm",
    "X": "grid_width_mm",
    "Y": "grid_depth_mm",
    "H": "grid_height_above_border_mm",
    "E": "feet_height_mm",
    "A": "foot_width_mm",
    "I": "foot_inset_mm",
    "F": "frame_mm",
    "G": "seam_mm",
    "R": "rim_height_mm",
    "C": "corner_radius_mm",
    "L": "label_size_mm",
    "B": "label_stroke_mm",
    "Q": "slit_depth_mm",
    "O": "grid_outline_mm",
}


def drive(obj, path, index, expression):
    """Drive a Blender property from the editable dimension controls."""
    f = obj.driver_add(path, index) if index is not None else obj.driver_add(path)
    d = f.driver
    d.type = "SCRIPTED"
    for symbol, prop in names.items():
        if symbol in expression:
            v = d.variables.new()
            v.name = symbol
            v.type = "SINGLE_PROP"
            v.targets[0].id = root
            v.targets[0].data_path = '["' + prop + '"]'
    d.expression = "(" + expression + ")/1000"


def material(name, color, roughness, coat=0):
    """Create a Principled shader; colors are linear RGB, roughness is unitless."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    shader = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    shader.inputs["Base Color"].default_value = (*color, 1)
    shader.inputs["Roughness"].default_value = roughness
    shader.inputs["Coat Weight"].default_value = coat
    shader.inputs["Coat Roughness"].default_value = 0.16
    m.diffuse_color = (*color, 1)
    return m


black = material("Board • glossy black squares", (0.008, 0.009, 0.011), 0.24, 0.02)
white = material("Board • warm white laminate", (0.82, 0.81, 0.77), 0.27, 0.02)
frame = material("Board • molded charcoal frame", (0.008, 0.009, 0.011), 0.18, 0.25)
ink = material("Board • printed dark coordinates", (0.002, 0.002, 0.002), 0.48)
edge = material("Board • inset trim", (0.006, 0.007, 0.009), 0.14, 0.3)

surround = material("Board • gray coordinate surround", (0.38, 0.39, 0.39), 0.32)
slit = material("Board • black slit interior", (0.001, 0.001, 0.001), 0.65)
# Ink and the cavity should not acquire a gray specular veil from the studio.
for matte_material in [ink, slit]:
    shader = next(n for n in matte_material.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    shader.inputs["Specular IOR Level"].default_value = 0


def box(name, dims, loc, mat):
    """Create a box from the supplied dimensions and location."""
    bpy.ops.mesh.primitive_cube_add(size=1)
    obj = bpy.context.object
    obj.name = name
    obj.parent = root
    for i, e in enumerate(dims):
        drive(obj, "scale", i, e)
    for i, e in enumerate(loc):
        drive(obj, "location", i, e)
    obj.data.materials.append(mat)
    return obj


# Apply driver-controlled dimensions through mesh geometry nodes before bevel,
# preserving physically meaningful bevel radii while dimensions remain editable.
def rounded_box(name, dims, loc, mat, radius):
    """Scale geometry before beveling so the edge radius stays physically sized."""
    obj = box(name, ["1", "1", "1"], loc, mat)
    for i in range(3):
        obj.driver_remove("scale", i)
    obj.scale = (1, 1, 1)
    group = bpy.data.node_groups.new(name + " dimensions", "GeometryNodeTree")
    group.interface.new_socket(
        name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry"
    )
    group.interface.new_socket(
        name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry"
    )
    inp = group.nodes.new("NodeGroupInput")
    out = group.nodes.new("NodeGroupOutput")
    trans = group.nodes.new("GeometryNodeTransform")
    group.links.new(inp.outputs["Geometry"], trans.inputs["Geometry"])
    group.links.new(trans.outputs["Geometry"], out.inputs["Geometry"])
    for i, e in enumerate(dims):
        drive(trans.inputs["Scale"], "default_value", i, e)
    mod = obj.modifiers.new("Editable dimensions", "NODES")
    mod.node_group = group
    bevel = obj.modifiers.new("Rounded molded edges", "BEVEL")
    bevel.segments = 5
    drive(bevel, "width", None, radius)
    obj.modifiers.new("Face normals", "WEIGHTED_NORMAL")
    return obj


for sign in [-1, 1]:
    rounded_box(
        "Case half " + str(sign),
        ["W", "(D-G)/2", "T-R"],
        ["0", f"{sign}*(D+G)/4", "E+(T-R)/2"],
        frame,
        "C",
    )
    # Printed laminate: flat coplanar surfaces, no artificial bevels around squares.
    box(
        "Laminate half " + str(sign),
        ["W-2*F", "(D-2*F-G)/2", "H+R-.02"],
        ["0", f"{sign}*(D-2*F+G)/4", "E+T-R+(H+R-.02)/2"],
        surround,
    )
    # Three ledges rise outward; the highest is H below the playing grid.
    # Front/back bars span the width; side bars meet them without overlapping.
    # Each outer tier occupies one third of the total frame width.
    for tier in range(3):
        inset = f"{2-tier}*F/3"
        height = f".06+{tier}*R/2"
        width = "F/3"
        rounded_box(
            f"Frame step {tier} end {sign}",
            [f"W-2*({inset})", width, height],
            ["0", f"{sign}*(D/2-({inset})-F/6)", f"E+T-R-.06+({height})/2"],
            edge, ".06",
        )
        for side in [-1, 1]:
            length = f"D/2-G/2-({inset})-F/3"
            rounded_box(
                f"Frame step {tier} side {side} half {sign}",
                [width, length, height],
                [f"{side}*(W/2-({inset})-F/6)",
                 f"{sign}*(G/2+({length})/2)", f"E+T-R-.06+({height})/2"],
                edge, ".06",
            )
# A recessed black floor keeps the fold slit dark instead of exposing the table.
box("Fold slit interior", ["W-.4", "G+.1", ".2"],
    ["0", "0", "E+T+H-Q-.1"], slit)
# Raised playing laminate and four feet; footprint/placement remain estimates.
for sign in [-1, 1]:
    # Grey printed surround meets the cells at the same height without
    # overlapping their top faces (avoids coplanar flicker in renders).
    box("Grey surround end", ["W-2*F", "(D-2*F-Y)/2", ".02"],
        ["0", f"{sign}*(D-2*F+Y)/4", "E+T+H-.01"], surround)
    for side in [-1, 1]:
        box("Grey surround side", ["(W-2*F-X)/2", "(Y-G)/2", ".02"],
            [f"{side}*(W-2*F+X)/4", f"{sign}*(Y+G)/4", "E+T+H-.01"], surround)
    for side in [-1, 1]:
        rounded_box("Support foot", ["A", "A", "E"],
                    [f"{side}*(W/2-I)", f"{sign}*(D/2-I)", "E/2"], slit, ".5")
squares = []
for rank in range(8):
    for file in range(8):
        y = f"({rank}-3.5)*Y/8"
        sy = "Y/8"
        if rank == 3:
            y += "-G/4"
            sy = "Y/8-G/2"
        if rank == 4:
            y += "+G/4"
            sy = "Y/8-G/2"
        sq = box(
            chr(97 + file) + str(rank + 1),
            ["X/8", sy, ".02"],
            [f"({file}-3.5)*X/8", y, "E+T+H-.01"],
            white if (rank + file) % 2 else black,
        )
        sq["square"] = chr(97 + file) + str(rank + 1)
        squares.append(sq)
# Fine printed boundary around the checker pattern.
for sign in [-1, 1]:
    box(
        "Grid outline",
        ["X+2*O", "O", ".022"],
        ["0", f"{sign}*(Y/2+O/2)", "E+T+H-.009"],
        ink,
    )
    box(
        "Grid outline",
        ["O", "Y", ".022"],
        [f"{sign}*(X/2+O/2)", "0", "E+T+H-.009"],
        ink,
    )


# Pack a readable sans-serif font into the .blend; use Blender's built-in font
# if regenerating on a machine without this Linux font installation.
font_path = Path("/usr/share/fonts/liberation-sans-fonts/LiberationSans-Regular.ttf")
coordinate_font = bpy.data.fonts.load(str(font_path)) if font_path.exists() else None
if coordinate_font:
    coordinate_font.pack()


def label(text, x, y, angle):
    """Place printed coordinate text using board dimension expressions."""
    c = bpy.data.curves.new("Printed " + text, "FONT")
    c.body = text
    if coordinate_font:
        c.font = coordinate_font
    drive(c, "offset", None, "B")
    c.align_x = "CENTER"
    c.align_y = "CENTER"
    c.extrude = 0
    c.resolution_u = 8
    obj = bpy.data.objects.new("Coordinate " + text, c)
    scene.collection.objects.link(obj)
    obj.parent = root
    drive(c, "size", None, "L")
    drive(obj, "location", 0, x)
    drive(obj, "location", 1, y)
    drive(obj, "location", 2, "E+T+H+.015")
    obj.rotation_euler.z = angle
    c.materials.append(ink)


for i in range(8):
    label(chr(97 + i), f"({i}-3.5)*X/8", "-(Y/2+D/2-F)/2", 0)
    label(chr(97 + i), f"({i}-3.5)*X/8", "(Y/2+D/2-F)/2", math.pi)
    label(str(i + 1), "-(X/2+W/2-F)/2", f"({i}-3.5)*Y/8", 0)
    label(str(i + 1), "(X/2+W/2-F)/2", f"({i}-3.5)*Y/8", math.pi)
def add_aruco_markers(scene, root, settings):
    """Add independently hideable, vector-sharp marker stickers above the board.

    Patterns include the black border: 1 means black, 0 means white. Their rows
    run down the printed marker, whereas Blender's local +Y runs up the marker.
    No external image textures or OpenCV installation are needed for rendering.
    """
    root['aruco_enabled'] = bool(settings.get('enabled', True))
    root.id_properties_ui('aruco_enabled').update(
        description='Show marker stickers in viewport and renders'
    )
    collection = bpy.data.collections.new('ArUco markers')
    scene.collection.children.link(collection)
    materials = []
    for name, color in [
        ('Marker paper', (0.86, 0.85, 0.81, 1)),
        ('Marker ink', (0.004, 0.004, 0.004, 1)),
    ]:
        material = bpy.data.materials.new(name)
        material.use_nodes = True
        shader = next(
            node for node in material.node_tree.nodes
            if node.type == 'BSDF_PRINCIPLED'
        )
        shader.inputs['Base Color'].default_value = color
        shader.inputs['Roughness'].default_value = 0.65
        material.diffuse_color = color
        materials.append(material)

    def control(obj, path, index, property_name, expression):
        curve = obj.driver_add(path) if index is None else obj.driver_add(path, index)
        curve.driver.type = 'SCRIPTED'
        variable = curve.driver.variables.new()
        variable.name = 'value'
        variable.type = 'SINGLE_PROP'
        variable.targets[0].id = root
        variable.targets[0].data_path = '["' + property_name + '"]'
        curve.driver.expression = expression

    for marker in settings['markers']:
        rows = marker['pattern_rows']
        assert len(rows) == 6 and all(
            len(row) == 6 and set(row) <= {'0', '1'} for row in rows
        )
        # Map the canonical marker square onto the measured black quadrilateral.
        # UV runs right/down in the decoded marker; world X/Y follows the board.
        corners = np.asarray(marker['corners_mm'], dtype=float)
        assert marker['corner_order_verified'] and corners.shape == (4, 3)
        assert np.all(np.isfinite(corners)) and np.all(corners[:, 2] == 0)
        uv_corners = [(0, 0), (1, 0), (1, 1), (0, 1)]
        equations, values = [], []
        for (u, v), (x, y, _) in zip(uv_corners, corners):
            equations.extend([[u, v, 1, 0, 0, 0, -u*x, -v*x],
                              [0, 0, 0, u, v, 1, -u*y, -v*y]])
            values.extend([x, y])
        homography = np.append(np.linalg.solve(equations, values), 1).reshape(3, 3)

        def mapped(u, v, z=0):
            point = homography @ [u, v, 1]
            assert abs(point[2]) > 1e-9
            return (point[0]/point[2]/1000, point[1]/point[2]/1000, z)

        assert np.allclose(np.array([mapped(*uv) for uv in uv_corners])*1000,
                           corners, atol=1e-8)
        # Only the black boundary was measured. Extrapolate an approximate paper
        # margin; never square, centre or rotate the measured black boundary.
        side = np.mean(np.linalg.norm(np.roll(corners[:, :2], -1, axis=0)-corners[:, :2], axis=1))
        margin = settings['white_border_mm'] / side
        vertices = [mapped(-margin, -margin), mapped(-margin, 1+margin),
                    mapped(1+margin, 1+margin), mapped(1+margin, -margin)]
        faces = [(0, 1, 2, 3)]
        for row, bits in enumerate(rows):
            for column, bit in enumerate(bits):
                if bit == '0':
                    continue
                u, v = column/6, row/6
                first = len(vertices)
                # One micron keeps the ink above the paper without depth fighting.
                vertices.extend([mapped(u, v, .000001), mapped(u, v+1/6, .000001),
                                 mapped(u+1/6, v+1/6, .000001), mapped(u+1/6, v, .000001)])
                faces.append(tuple(range(first, first+4)))
        mesh = bpy.data.meshes.new('ArUco ' + str(marker['id']) + ' pattern')
        mesh.from_pydata(vertices, [], faces)
        mesh.update()
        for material in materials:
            mesh.materials.append(material)
        for polygon in mesh.polygons:
            polygon.material_index = 0 if polygon.index == 0 else 1
        obj = bpy.data.objects.new('ArUco %02d — %s' % (marker['id'], marker['square']), mesh)
        collection.objects.link(obj)
        obj.parent = root
        obj['aruco_marker'] = True
        obj['aruco_id'] = marker['id']
        obj['square'] = marker['square']
        obj['dictionary'] = settings['dictionary']
        obj['measured_corners_mm'] = corners.reshape(-1).tolist()
        obj['measurement_precision_mm'] = marker['measurement_precision_mm']
        # Measurements start at a1; the asset origin is the board centre. Keep
        # physical measured distances fixed when changing the grid controls.
        drive(obj, 'location', 0, '-X/2')
        drive(obj, 'location', 1, '-Y/2')
        offset = settings['surface_offset_mm']
        drive(obj, 'location', 2, f'E+T+H+{offset}')
        control(obj, 'hide_render', None, 'aruco_enabled', 'not value')
        control(obj, 'hide_viewport', None, 'aruco_enabled', 'not value')
    return collection


if "aruco" in PARAMS:
    add_aruco_markers(scene, root, PARAMS["aruco"])

# The fold opening has real depth and a recessed black floor.
# A neutral studio keeps the actual board material easy to inspect.
bpy.ops.mesh.primitive_plane_add(size=200, location=(0, 0, -0.0001))
floor = bpy.context.object
floor.name = "Board studio floor"
floor.data.materials.append(
    material("Board studio • warm gray", (0.12, 0.135, 0.15), 0.75)
)


def aim(obj, point):
    """Point a camera or light toward a world-space target using Blender axes."""
    obj.rotation_euler = (
        (Vector(point) - obj.location).to_track_quat("-Z", "Y").to_euler()
    )


for name, loc, power, size in [
    ("Board LED left", (-1.6, 1.4, 2.4), 65, 1.2),
    ("Board LED right", (1.6, 1.4, 2.4), 65, 1.2),
]:
    l = bpy.data.lights.new(name, "AREA")
    l.energy = power
    l.shape = "RECTANGLE"
    l.size_y = 0.15
    l.size = size
    obj = bpy.data.objects.new(name, l)
    scene.collection.objects.link(obj)
    obj.location = loc
    aim(obj, (0, 0, 0))
world = bpy.data.worlds.new("Board studio ambient")
world.use_nodes = True
next(n for n in world.node_tree.nodes if n.type == "BACKGROUND").inputs[
    "Strength"
].default_value = 0.015
scene.world = world
scene.view_settings.exposure = 0.15
data = bpy.data.cameras.new("Board camera")
camera = bpy.data.objects.new("Board camera", data)
scene.collection.objects.link(camera)
camera.location = (0.24, 0.35, 0.39)
aim(camera, (0, 0, 0.006))
data.type = "ORTHO"
data.ortho_scale = 0.365
data.clip_start = 0.001
scene.camera = camera
scene.render.engine = "CYCLES"
scene.cycles.samples = 48
scene.cycles.use_denoising = True
scene.render.resolution_x = 1100
scene.render.resolution_y = 1000
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.filepath = str(OUT / "preview.png")
bpy.context.view_layer.update()
assert len(squares) == 64
assert squares[0].data.materials[0] == black and squares[7].data.materials[0] == white
assert root["grid_width_mm"] + 2*root["grid_outline_mm"] < root["width_mm"] - 2*root["frame_mm"]
assert root["grid_depth_mm"] + 2*root["grid_outline_mm"] < root["depth_mm"] - 2*root["frame_mm"]
assert 0 < root["seam_mm"] < root["grid_depth_mm"]/8
assert root["thickness_mm"] > root["grid_height_above_border_mm"] + root["rim_height_mm"]


# Check evaluated outer dimensions across the two shells.
def case_bounds():
    """Measure evaluated shell bounds, including geometry nodes and drivers."""
    deps = bpy.context.evaluated_depsgraph_get()
    pts = []
    for obj in scene.objects:
        if obj.name.startswith("Case half"):
            e = obj.evaluated_get(deps)
            pts.extend(e.matrix_world @ Vector(v) for v in e.bound_box)
    return [max(v[i] for v in pts) - min(v[i] for v in pts) for i in range(3)]


assert all(
    abs(a - b) < 1e-6
    for a, b in zip(
        case_bounds(),
        (PARAMS["width_mm"]/1000, PARAMS["depth_mm"]/1000, (PARAMS["thickness_mm"]-PARAMS["rim_height_mm"])/1000),
    )
), case_bounds()
root["width_mm"] = PARAMS["width_mm"] + 2
root.update_tag()
bpy.context.view_layer.update()
assert abs(case_bounds()[0] - (PARAMS["width_mm"] + 2) / 1000) < 1e-6
root["width_mm"] = PARAMS["width_mm"]
root.update_tag()
bpy.context.view_layer.update()
bpy.ops.object.select_all(action="DESELECT")
root.select_set(True)
bpy.context.view_layer.objects.active = root
# Set a useful opening view; these UI settings do not affect the mesh.
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type == "VIEW_3D":
            area.spaces.active.clip_start = 0.001
            area.spaces.active.region_3d.view_perspective = "CAMERA"
        if area.type == "PROPERTIES":
            area.spaces.active.context = "OBJECT"
# Check printing and markers as well as dimensions before saving the asset.
coordinates = [o for o in scene.objects if o.type == "FONT"]
assert len(coordinates) == 32
for obj in coordinates:
    if obj.data.body.isdigit():
        expected = 0 if obj.location.x < 0 else math.pi
        assert abs(obj.rotation_euler.z - expected) < 1e-5
markers = [o for o in scene.objects if o.get("aruco_marker")]
assert len(markers) == len(PARAMS.get("aruco", {}).get("markers", []))
# Check actual evaluated top planes and foot contact, not only input parameters.
def bounds(objects):
    deps = bpy.context.evaluated_depsgraph_get()
    points = []
    for obj in objects:
        evaluated = obj.evaluated_get(deps)
        points.extend(evaluated.matrix_world @ Vector(v) for v in evaluated.bound_box)
    return ([min(v[i] for v in points)*1000 for i in range(3)],
            [max(v[i] for v in points)*1000 for i in range(3)])

grid_min, grid_max = bounds(squares)
assert abs(grid_max[0]-grid_min[0]-PARAMS["grid_width_mm"]) < .001
assert abs(grid_max[1]-grid_min[1]-PARAMS["grid_depth_mm"]) < .001
for prefix in ("Frame step 2",):
    _, border_max = bounds([o for o in scene.objects if o.name.startswith(prefix)])
    assert abs(grid_max[2]-border_max[2]-PARAMS["grid_height_above_border_mm"]) < .001
_, surround_max = bounds([o for o in scene.objects if o.name.startswith("Grey surround")])
assert abs(grid_max[2]-surround_max[2]) < .001
assert abs(grid_max[2]-(PARAMS["feet_height_mm"]+PARAMS["thickness_mm"]+PARAMS["grid_height_above_border_mm"])) < .001
feet_min, feet_max = bounds([o for o in scene.objects if o.name.startswith("Support foot")])
assert abs(feet_min[2]) < .001 and abs(feet_max[2]-PARAMS["feet_height_mm"]) < .001
_, lower = bounds([o for o in squares if o.name.endswith("4")])
upper, _ = bounds([o for o in squares if o.name.endswith("5")])
assert abs(upper[1]-lower[1]-PARAMS["seam_mm"]) < .001
# Save the editable asset after geometry and driver checks have passed.
# Embed the rebuild inputs alongside the editable geometry.
for filename in ["create.py", "dimensions.json", "README.md"]:
    block = bpy.data.texts.get(filename) or bpy.data.texts.new(filename)
    block.clear()
    block.write((OUT / filename).read_text())
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=str(OUT / "model.blend"), compress=True)
report = {
    "outer_case_mm": [round(x * 1000, 3) for x in case_bounds()],
    "square_count": len(squares),
    "cell_pitch_xy_mm": [root["grid_width_mm"]/8, root["grid_depth_mm"]/8],
    "grid_dimensions_mm": [root["grid_width_mm"], root["grid_depth_mm"]],
    "feet_height_mm": root["feet_height_mm"],
    "grid_height_above_border_mm": root["grid_height_above_border_mm"],
    "playing_surface_height_mm": grid_max[2],
    "border_top_height_mm": border_max[2],
    "surround_height_mm": surround_max[2],
    "measurement_note": PARAMS["measurement_note"],
    "frame_steps": 3,
    "frame_width_mm": root["frame_mm"],
    "rim_above_grid_mm": -root["grid_height_above_border_mm"],
    "slit_depth_mm": root["slit_depth_mm"],
    "coordinate_count": len(coordinates),
    "aruco_count": sum(bool(o.get("aruco_marker")) for o in scene.objects),
    "measured": ["width_mm", "depth_mm", "thickness_mm", "grid_width_mm", "grid_depth_mm", "feet_height_mm", "grid_height_above_border_mm", "seam_mm"],
}


# Reopening rebuilds dependency relations for newly created visibility drivers.
bpy.ops.wm.open_mainfile(filepath=str(OUT / "model.blend"))
scene = bpy.data.scenes["Board • photo reference"]
bpy.context.window.scene = scene
root = scene.objects["Board controls"]
markers = [o for o in scene.objects if o.get("aruco_marker")]
# Visibility drivers need a frame evaluation after their controls are created.
for enabled in (False, True, PARAMS.get("aruco", {}).get("enabled", True)):
    root["aruco_enabled"] = enabled
    root.update_tag()
    scene.frame_set(scene.frame_current)
    bpy.context.view_layer.update()
    assert all(obj.hide_render == (not enabled) for obj in markers)

# Check the generated ink vertices against all 40 supplied corners in board space.
marker_checks = []
for obj in markers:
    measured = np.array(obj['measured_corners_mm']).reshape(4, 3)
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    ink_indices = {i for polygon in evaluated.data.polygons if polygon.material_index == 1
                   for i in polygon.vertices}
    ink_xy = np.array([(evaluated.matrix_world @ evaluated.data.vertices[i].co)[:2]
                       for i in ink_indices])*1000
    expected = measured[:, :2] - [PARAMS['grid_width_mm']/2, PARAMS['grid_depth_mm']/2]
    error = max(np.linalg.norm(ink_xy - point, axis=1).min() for point in expected)
    assert error < .001, (obj.name, error)
    marker_checks.append({'id': obj['aruco_id'], 'max_corner_error_mm': float(error)})
report["measured_marker_corners"] = marker_checks
(OUT / "validation.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report))

if "--render-preview" in sys.argv:
    bpy.ops.render.render(write_still=True)
