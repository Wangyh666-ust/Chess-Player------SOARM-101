"""Rebuild the tape OBJ assets with Blender's background Python."""

from pathlib import Path
import xml.etree.ElementTree as ET

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

DIRECTORY = Path(__file__).resolve().parent
URDF = DIRECTORY.parents[2] / 'simulation/runtime/reachability_eval/model/so101_new_calib.urdf'
WRAPS = (
    ('fixed', 'gripper_link', 'wrist_roll_follower_so101_v1.stl', 2, -.1035, -.0952),
    ('moving', 'moving_jaw_so101_v1_link', 'moving_jaw_so101_v1.stl', 1, -.081, -.0747),
)
OUTER_M = .00025
EMBED_M = .00004


def build():
    model = ET.parse(URDF)
    for side, link, filename, axis, low, high in WRAPS:
        visual = next(v for v in model.findall(f"./link[@name='{link}']/visual")
                      if v.find('geometry/mesh').get('filename').endswith('/' + filename))
        source = URDF.parent / visual.find('geometry/mesh').get('filename')
        bpy.ops.wm.stl_import(filepath=str(source), forward_axis='Y', up_axis='Z')
        finger = bpy.context.selected_objects[0]
        pose = visual.find('origin')
        finger.data.transform(Matrix.Translation(Vector(tuple(map(float, pose.get('xyz').split()))))
                              @ Euler(tuple(map(float, pose.get('rpy').split())), 'XYZ').to_matrix().to_4x4())
        band = bmesh.new()
        band.from_mesh(finger.data)
        direction = Vector(tuple(float(i == axis) for i in range(3)))
        for distance, keep_above in ((low, True), (high, False)):
            bmesh.ops.bisect_plane(
                band, geom=[*band.verts, *band.edges, *band.faces], dist=1e-7,
                plane_co=direction * distance, plane_no=direction,
                clear_inner=keep_above, clear_outer=not keep_above,
            )
        bmesh.ops.remove_doubles(band, verts=list(band.verts), dist=1e-7)
        band.to_mesh(finger.data)
        finger.name = f'{side}_tape'
        solidify = finger.modifiers.new('Tape thickness', 'SOLIDIFY')
        solidify.thickness = OUTER_M + EMBED_M
        solidify.offset = (OUTER_M - EMBED_M) / solidify.thickness
        bpy.context.view_layer.objects.active = finger
        bpy.ops.object.modifier_apply(modifier=solidify.name)
        for face in finger.data.polygons:
            face.use_smooth = True
        finger.data.set_sharp_from_angle(angle=.65)

        band.clear()
        band.from_mesh(finger.data)
        assert band.faces and all(edge.is_manifold for edge in band.edges), side
        band.free()
        bpy.ops.wm.obj_export(filepath=str(DIRECTORY / f'{side}_tape.obj'),
                              forward_axis='Y', up_axis='Z', export_materials=False,
                              export_selected_objects=True)
        bpy.data.objects.remove(finger, do_unlink=True)


if __name__ == '__main__':
    build()
