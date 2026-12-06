"""Persistent Blender worker for rank-4 Bullet snapshots.

Assets and projection follow the f4-sim-blender-descent-r1 pilot.
"""
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.samples = 2
scene.cycles.use_denoising = True
scene.render.resolution_x = 640
scene.render.resolution_y = 360
scene.render.resolution_percentage = 100
scene.render.use_persistent_data = True
scene.world = bpy.data.worlds.new('room')
scene.world.color = (.25, .25, .25)


def material(name, color):
    result = bpy.data.materials.new(name)
    result.diffuse_color = (*color, 1)
    result.use_nodes = True
    result.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (*color, 1)
    return result


def mesh(path, surface):
    if path.suffix == '.obj':
        bpy.ops.wm.obj_import(filepath=str(path), forward_axis='Y', up_axis='Z')
    else:
        bpy.ops.wm.stl_import(filepath=str(path), forward_axis='Y', up_axis='Z')
    obj = bpy.context.selected_objects[0]
    obj.data.materials.clear()
    obj.data.materials.append(surface)
    return obj


def origin(element):
    xyz = tuple(map(float, element.get('xyz', '0 0 0').split()))
    rpy = tuple(map(float, element.get('rpy', '0 0 0').split()))
    return Matrix.Translation(Vector(xyz)) @ Euler(rpy, 'XYZ').to_matrix().to_4x4()


ivory = material('light polymer', (.56, .55, .46))
black = material('servo', (.013, .016, .018))
red = material('red tape', (.38, .012, .022))
with bpy.data.libraries.load(str(Path('assets/chess/board/model.blend').resolve())) as (src, dst):
    dst.objects = [n for n in src.objects if n not in ('Board camera', 'Board studio floor')
                   and not n.startswith('Board LED')]
for obj in dst.objects:
    scene.collection.objects.link(obj)
bpy.data.objects['Board controls'].location = (.101, .099, -.019)

piece_library = Path('datasets/synthetic/creation_preview/data/scene.blend').resolve()
piece_cells = {'knight': ('b1','g8'), 'pawn': ('e2','e7'), 'rook': ('a1','a8'),
               'bishop': ('c1','c8'), 'queen': ('d1','d8'), 'king': ('e1','e8')}
piece_names = {(kind,color):f'{color} {kind} {cell}'
               for kind,cells in piece_cells.items() for color,cell in zip(('white','black'),cells,strict=True)}
with bpy.data.libraries.load(str(piece_library)) as (src, dst):
    dst.objects = [n for n in src.objects if n in (*piece_names.values(), 'Randomized tabletop')]
for obj in dst.objects:
    scene.collection.objects.link(obj)
bpy.data.objects['Randomized tabletop'].location = (.10, .10, -.019)
knight = bpy.data.objects['white knight b1']
pieces = {kind:bpy.data.objects[name] for kind,name in piece_names.items()}

urdf = Path('simulation/runtime/reachability_eval/model/so101_new_calib.urdf').resolve()
robot = ET.parse(urdf)
joints = {joint.get('name'): joint for joint in robot.findall('joint')}
parts = []
fingers = {}
for link in robot.findall('link'):
    for visual in link.findall('visual'):
        element = visual.find('geometry/mesh')
        if element is None:
            continue
        surface = visual.find('material')
        color = black if surface is not None and surface.get('name') == 'sts3215' else ivory
        source = urdf.parent / element.get('filename')
        local = origin(visual.find('origin'))
        obj = mesh(source, color)
        parts.append((link.get('name'), local, obj))
        if source.stem in ('wrist_roll_follower_so101_v1', 'moving_jaw_so101_v1'):
            fingers[link.get('name')] = local, obj
pads = {}
pad_links = {'fixed': 'gripper_link', 'moving': 'moving_jaw_so101_v1_link'}
for name, link in pad_links.items():
    path = Path(f'manipulation/assets/taped_jaws/{name}_tape.obj').resolve()
    pads[name] = mesh(path, red)
    parts.append((link, Matrix.Identity(4), pads[name]))
for _, _, obj in parts:
    obj.pass_index = 3


class TapeSurface:
    """Compress the loaded tape toward its plastic backing within the layer thickness."""

    def __init__(self):
        self.knight_surface = BVHTree.FromPolygons(
            [v.co for v in knight.data.vertices], [p.vertices for p in knight.data.polygons])
        self.rest = {}
        self.faces = {}
        self.backing = {}
        for name, pad in pads.items():
            self.rest[name] = [v.co.copy() for v in pad.data.vertices]
            self.faces[name] = [tuple(p.vertices) for p in pad.data.polygons]
            local, finger = fingers[pad_links[name]]
            backing = BVHTree.FromPolygons([local @ v.co for v in finger.data.vertices],
                                           [p.vertices for p in finger.data.polygons])
            self.backing[name] = []
            for rest in self.rest[name]:
                surface, normal, _, _ = backing.find_nearest(rest)
                depth = (rest - surface).dot(normal)
                self.backing[name].append((-normal, min(.0002, max(0., depth - .00005))))

    @staticmethod
    def gaps(rest, loaded, faces, rays):
        if not rays:
            return []
        surfaces = [BVHTree.FromPolygons(points, faces) for points in (rest, loaded)]
        gaps = []
        for start, normal, knight_distance in rays:
            distances = [surface.ray_cast(start, normal, .008)[3] for surface in surfaces]
            if all(distance is not None for distance in distances):
                gaps.append([1000 * (distance - knight_distance) for distance in distances])
        return gaps

    def update(self, contacts, active):
        knight_inverse = active.matrix_world.inverted()
        stats = {}
        for name, pad in pads.items():
            to_knight = knight_inverse @ pad.matrix_world
            direction_to_knight = to_knight.to_3x3()
            anchors = [(knight_inverse @ Vector(c['pad']),
                        (knight_inverse.to_3x3() @ Vector(c['normal'])).normalized())
                       for c in contacts[name]]
            compression = 0.
            for vertex, rest, (toward_finger, travel) in zip(
                    pad.data.vertices, self.rest[name], self.backing[name], strict=True):
                vertex.co = rest
                if not anchors or not travel:
                    continue
                pos = to_knight @ rest
                anchor, normal = min(anchors, key=lambda pair: (pos - pair[0]).length_squared)
                radius = (pos - anchor).length
                weight = min(1., max(0., (.004 - radius) / .003))
                direction = (direction_to_knight @ toward_finger).normalized()
                if not weight or direction.dot(normal) < .5:
                    continue
                hit, face_normal, _, _ = self.knight_surface.ray_cast(
                    pos - .0025 * direction, direction, .005)
                if hit is None or face_normal.dot(direction) < .5:
                    continue
                shift = min(travel, weight * max(0., (hit - pos).dot(direction)))
                vertex.co = rest + shift * toward_finger
                compression = max(compression, shift)
            pad.data.update()
            rays = []
            for contact, (_, normal) in zip(contacts[name], anchors, strict=True):
                start = knight_inverse @ Vector(contact['knight']) - .0025 * normal
                _, face_normal, _, distance = self.knight_surface.ray_cast(start, normal, .005)
                if distance is not None and face_normal.dot(normal) >= .5:
                    rays.append((start, normal, distance))
            stats[name] = dict(contacts=len(anchors), compression_mm=1000 * compression,
                               gap_correction_mm=0., contact_gaps_mm=self.gaps(
                                   [to_knight @ v for v in self.rest[name]],
                                   [to_knight @ v.co for v in pad.data.vertices],
                                   self.faces[name], rays))
        return stats

bpy.ops.object.camera_add()
cam = bpy.context.object
scene.camera = cam
cam.data.clip_start = .002
cam.data.sensor_fit = 'HORIZONTAL'
bpy.ops.object.light_add(type='AREA', location=(-.11, .06, .32))
lamp = bpy.context.object
lamp.data.shape = 'DISK'
lamp.data.size = .20
lamp.data.energy = 3
lamp.rotation_euler = (Vector((.10, .10, 0)) - lamp.location).to_track_quat('-Z', 'Y').to_euler()

lens_dir = Path('runs/remote/f4-sim-blender-descent-r1')
views = ('fixed', 'wrist')
fovs = {view: float(np.load(lens_dir / f'{view}-lens.npz')['fov']) for view in views}

# Object-index images use the same optical projection and occlusion as RGB.
# Keep the pass off for ACT renders.
knight.pass_index = 1
layer = bpy.context.view_layer
layer.use_pass_object_index = True
layer.use_pass_material_index = False
scene.use_nodes = True
nodes = scene.node_tree.nodes
nodes.clear()
layers = nodes.new('CompositorNodeRLayers')
mask = nodes.new('CompositorNodeIDMask')
mask.index = 1
output = nodes.new('CompositorNodeOutputFile')
output.format.color_mode = 'BW'
scene.node_tree.links.new(layers.outputs['IndexOB'], mask.inputs[0])
scene.node_tree.links.new(mask.outputs[0], output.inputs[0])

tape_surface = None
tagged_rims = set()
for line in sys.stdin:
    s = json.loads(line)
    active = pieces[s.get('piece_kind', 'knight'),s.get('piece_color', 'white')]
    for obj in pieces.values():
        obj.hide_render = s.get('empty_reference',False) or obj != active
    active.pass_index = 1
    scene.render.resolution_percentage = s.get('resolution_percentage', 100)
    rim = bool(s.get('rim_mask'))
    if rim and active.name not in tagged_rims:
        active.data = active.data.copy()
        slots = {}
        for face in active.data.polygons:
            if not .00285 < face.center.z < .00465:
                continue
            idx = face.material_index
            if idx not in slots:
                surface = active.material_slots[idx].material.copy()
                surface.pass_index = 2
                slots[idx] = len(active.data.materials)
                active.data.materials.append(surface)
            face.material_index = slots[idx]
        tagged_rims.add(active.name)
    transforms = {'base_link': Matrix(s['board_from_base'])}
    for name, q in zip(('shoulder_pan', 'shoulder_lift', 'elbow_flex',
                        'wrist_flex', 'wrist_roll', 'gripper'), s['joints'], strict=True):
        joint = joints[name]
        transforms[joint.find('child').get('link')] = (
            transforms[joint.find('parent').get('link')]
            @ origin(joint.find('origin')) @ Matrix.Rotation(q, 4, 'Z')
        )
    for link, local, obj in parts:
        obj.matrix_world = transforms[link] @ local
    active.matrix_world = Matrix(s['board_from_piece'])
    if 'pad_contacts' in s and not s.get('empty_reference',False):
        if tape_surface is None:
            tape_surface = TapeSurface()
        stats = tape_surface.update(s['pad_contacts'], active)
        Path(s['prefix'] + '-tape.json').write_text(json.dumps(stats) + '\n')
    scene.render.use_compositing = bool(s.get('piece_mask') or s.get('empty_reference'))
    layer.use_pass_object_index = scene.render.use_compositing and not rim
    layer.use_pass_material_index = scene.render.use_compositing and rim
    if scene.render.use_compositing:
        mask.index = 3 if s.get('empty_reference') else 2 if rim else 1
        scene.node_tree.links.new(layers.outputs['IndexMA' if rim else 'IndexOB'],mask.inputs[0])
    for view in views:
        cam.matrix_world = Matrix(s[view]) @ Matrix.Diagonal(Vector([1, -1, -1, 1]))
        cam.data.lens = cam.data.sensor_width * (360 / 640) / (2 * math.tan(math.radians(fovs[view]) / 2))
        scene.render.filepath = f"{s['prefix']}-{view}.png"
        if s.get('piece_mask') or s.get('empty_reference'):
            prefix = Path(s['prefix'])
            output.base_path = str(prefix.parent)
            output.file_slots[0].path = f'{prefix.name}-{view}-mask-'
        bpy.ops.render.render(write_still=True)
    print('RANK4_FRAME_DONE', flush=True)
