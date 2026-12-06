"""Export the Blender board, six piece types and taped jaws for Bullet."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

if "--" in sys.argv:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from manipulation.board_model import ASSET, ROOT, digest, export_mesh

BLENDER = ROOT / '.local-blender/blender-4.5.15-linux-x64/blender'
PIECE_SCENE = ROOT / 'datasets/synthetic/creation_preview/data/scene.blend'
FROZEN = ROOT / 'simulation/runtime/calibration/manipulation_20261109_v1/assets'
ARM_MODEL = ROOT / 'simulation/runtime/reachability_eval/model/so101_new_calib.urdf'
TAPE = ROOT / 'manipulation/assets/taped_jaws'
PIECES = dict(pawn='e2', knight='b1', bishop='c1', rook='a1', queen='d1', king='e1')
JAWS = {
    'fixed': ('gripper_link', 'wrist_roll_follower_so101_v1.stl', 'fixed_jaw_collision', 2),
    'moving': ('moving_jaw_so101_v1_link', 'moving_jaw_so101_v1.stl', 'moving_jaw_so101_v1_link', 1),
}


def vertices_and_faces(mesh):
    import numpy as np

    mesh.calc_loop_triangles()
    return (np.asarray([tuple(v.co) for v in mesh.vertices]),
            np.asarray([tuple(t.vertices) for t in mesh.loop_triangles]))


def export_in_blender(output):
    import bpy
    import numpy as np
    from mathutils import Euler, Matrix

    bpy.ops.wm.open_mainfile(filepath=str(ASSET / 'model.blend'))
    export_mesh(output)

    names = {f'white {kind} {cell}': kind for kind, cell in PIECES.items()}
    with bpy.data.libraries.load(str(PIECE_SCENE)) as (_, dst):
        dst.objects = list(names)
    for obj in dst.objects:
        bpy.context.scene.collection.objects.link(obj)
    graph = bpy.context.evaluated_depsgraph_get()
    for obj in dst.objects:
        evaluated = obj.evaluated_get(graph)
        mesh = bpy.data.meshes.new_from_object(evaluated, depsgraph=graph)
        mesh.transform(Matrix.Diagonal((*obj.scale, 1)))
        v, f = vertices_and_faces(mesh)
        np.savez_compressed(output / f'{names[obj.name]}.npz', v=v, f=f)

    model = ET.parse(ARM_MODEL)

    def export_arm_part(name, source_link, filename):
        link = model.find(f"link[@name='{source_link}']")
        visual = next(item for item in link.findall('visual')
                      if item.find('geometry/mesh').get('filename').endswith('/' + filename))
        origin = visual.find('origin')
        xyz = list(map(float, origin.get('xyz').split()))
        rpy = list(map(float, origin.get('rpy').split()))
        bpy.ops.wm.stl_import(filepath=str(ARM_MODEL.parent / visual.find('geometry/mesh').get('filename')),
                              forward_axis='Y', up_axis='Z')
        obj = bpy.context.selected_objects[0]
        obj.data.transform(Matrix.Translation(xyz) @ Euler(rpy, 'XYZ').to_matrix().to_4x4())
        v, f = vertices_and_faces(obj.data)
        np.savez_compressed(output / f'{name}.npz', v=v, f=f)

    for side, (source_link, filename, _, _) in JAWS.items():
        export_arm_part(f'{side}-plastic', source_link, filename)
        bpy.ops.wm.obj_import(filepath=str(TAPE / f'{side}_tape.obj'), forward_axis='Y', up_axis='Z')
        obj = bpy.context.selected_objects[0]
        v, f = vertices_and_faces(obj.data)
        np.savez_compressed(output / f'{side}-tape.npz', v=v, f=f)


def write_obj(path, vertices, faces):
    with path.open('w') as stream:
        stream.writelines('v %.9f %.9f %.9f\n' % tuple(v) for v in vertices)
        stream.writelines('f %d %d %d\n' % tuple(f) for f in faces + 1)


def hulls(output, name, vertices, faces, axis, thickness, inset=0.):
    """Clip source triangles at slab boundaries and convexify each section."""
    import numpy as np
    extent = vertices[:, axis]
    edges = np.unique(np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape((-1, 2)), axis=1), axis=0)
    start, end = vertices[edges].transpose((1, 0, 2))
    za, zb = start[:, axis], end[:, axis]
    cuts = np.linspace(extent.min(), extent.max(), int(np.ceil(np.ptp(extent) / thickness)) + 1)

    def intersections(z):
        crosses = (np.minimum(za, zb) < z) & (np.maximum(za, zb) > z)
        return start[crosses] + ((z - za[crosses]) / (zb[crosses] - za[crosses]))[:, None] * (
            end[crosses] - start[crosses])

    sections = [intersections(z) for z in cuts]
    paths = []
    for i, (low, high) in enumerate(zip(cuts[:-1], cuts[1:])):
        points = np.unique(np.round(np.concatenate((vertices[(extent >= low) & (extent <= high)],
                                                     sections[i], sections[i + 1])), decimals=9), axis=0)
        paths.append(write_hull(output / f'{name}-{i:02d}.obj', points, inset))
    return paths


def write_hull(path, points, inset=0.):
    import numpy as np
    from scipy.optimize import linprog
    from scipy.spatial import ConvexHull, HalfspaceIntersection

    hull = ConvexHull(points)
    if inset:
        # Work in millimetres for the half-space solver. Leave the Bullet skin
        # in place and offset the solid so its inflated surface matches the mesh.
        equations = ConvexHull(points * 1000).equations
        normals, offsets = equations[:, :3], equations[:, 3]
        center = linprog([0, 0, 0, -1], A_ub=np.c_[normals, np.ones(len(normals))],
                         b_ub=-offsets, bounds=[(None, None)] * 4)
        if not center.success or center.x[3] <= inset * 1000:
            raise ValueError(f'{path.name} is too thin for a {inset * 1000:g} mm hull inset')
        equations[:, 3] += inset * 1000
        points = HalfspaceIntersection(equations, center.x[:3]).intersections / 1000
        hull = ConvexHull(points)
    triangles = hull.simplices.copy()
    # Orient the hull mesh outward for consumers that use face winding.
    normal = np.cross(points[triangles[:, 1]] - points[triangles[:, 0]],
                      points[triangles[:, 2]] - points[triangles[:, 0]])
    reverse = np.einsum('ij,ij->i', normal, hull.equations[:, :3]) < 0
    triangles[reverse] = triangles[reverse][:, [0, 2, 1]]
    keep = np.unique(triangles)
    write_obj(path, points[keep], np.searchsorted(keep, triangles))
    return path


def mesh_element(link, tag, filename, xyz=None):
    element = ET.SubElement(link, tag)
    if xyz is not None:
        ET.SubElement(element, 'origin', xyz=xyz, rpy='0 0 0')
    ET.SubElement(ET.SubElement(element, 'geometry'), 'mesh', filename=str(filename))
    return element


def write_xml(path, root):
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding='utf-8', xml_declaration=True)


def collision_link(model, name, parent, shapes):
    link = ET.SubElement(model, 'link', name=name)
    inertial = ET.SubElement(link, 'inertial')
    ET.SubElement(inertial, 'mass', value='1e-6')
    ET.SubElement(inertial, 'inertia', ixx='1e-10', iyy='1e-10', izz='1e-10',
                  ixy='0', ixz='0', iyz='0')
    for shape in shapes:
        mesh_element(link, 'collision', shape)
    joint = ET.SubElement(model, 'joint', name=f'{name}_joint', type='fixed')
    ET.SubElement(joint, 'parent', link=parent)
    ET.SubElement(joint, 'child', link=name)


def legacy_robot_with_tape(assets, output, *, inset=0., contact_slab_m=.003):
    """Keep the frozen plastic geometry and attach separately tunable pad links."""
    model = ET.parse(FROZEN / 'robot_windows.urdf').getroot()
    for mesh in model.iter('mesh'):
        mesh.set('filename', str((FROZEN / mesh.get('filename')).resolve()))
    for side, (_, _, parent, axis) in JAWS.items():
        shapes = sorted((assets / 'hulls').glob(f'{side}-tape-*.obj'))
        if inset:
            import numpy as np

            with np.load(assets / f'{side}-tape.npz') as data:
                shapes = hulls(output.parent, f'{side}-tape-contact', data['v'], data['f'],
                               axis, contact_slab_m, inset)
        if not shapes:
            raise ValueError(f'Missing {side} tape hulls in {assets}')
        name = f'{side}_tape_collision'
        collision_link(model, name, parent, [shape.resolve() for shape in shapes])
    write_xml(output, model)
    return output


def knight_with_contact_hulls(assets, output, inset, contact_slab_m=.003):
    import numpy as np

    model = ET.parse(assets / 'knight.urdf').getroot()
    for mesh in model.iter('mesh'):
        mesh.set('filename', str((assets / mesh.get('filename')).resolve()))
    root = model.find('link')
    for shape in root.findall('collision'):
        root.remove(shape)
    with np.load(assets / 'knight.npz') as data:
        for shape in hulls(output.parent, 'knight-contact', data['v'], data['f'], 2, contact_slab_m, inset):
            mesh_element(root, 'collision', shape.resolve())
    write_xml(output, model)
    return output


def build_urdfs(output):
    import numpy as np

    board_info = json.loads((output / 'mesh-validation.json').read_text())
    top = board_info['surface_height_m']
    board = ET.Element('robot', name='blender_board')
    link = ET.SubElement(board, 'link', name='board')
    inertial = ET.SubElement(link, 'inertial')
    ET.SubElement(inertial, 'mass', value='0')
    ET.SubElement(inertial, 'inertia', **dict.fromkeys(('ixx', 'ixy', 'ixz', 'iyy', 'iyz', 'izz'), '0'))
    for tag in ('visual', 'collision'):
        mesh_element(link, tag, 'board.obj', f'.101 .099 {-top:.9f}')
    link.find('collision').set('concave', 'yes')
    write_xml(output / 'board.urdf', board)

    parts = {}
    meshes = output / 'hulls'
    meshes.mkdir()
    for kind in PIECES:
        with np.load(output / f'{kind}.npz') as data:
            v, f = data['v'], data['f']
        model = ET.parse(FROZEN / f'{kind}.urdf').getroot()
        link = model.find('link')
        for element in list(link):
            if element.tag in ('visual', 'collision'):
                link.remove(element)
        write_obj(output / f'{kind}.obj', v, f)
        mesh_element(link, 'visual', f'{kind}.obj')
        paths = hulls(meshes, kind, v, f, axis=2, thickness=.0015)
        for shape in paths:
            mesh_element(link, 'collision', shape.relative_to(output))
        write_xml(output / f'{kind}.urdf', model)
        parts[kind] = dict(vertices=len(v), triangles=len(f), hulls=len(paths),
                           bounds_m=[v.min(0).tolist(), v.max(0).tolist()])

    model = ET.parse(FROZEN / 'robot_windows.urdf').getroot()
    for mesh in model.iter('mesh'):
        source = (FROZEN / mesh.get('filename')).resolve()
        mesh.set('filename', os.path.relpath(source, output))
    for side, (_, _, collision_link, axis) in JAWS.items():
        link = model.find(f"link[@name='{collision_link}']")
        for old in link.findall('collision'):
            link.remove(old)
        parts[side] = {}
        for surface, thickness in [('plastic', .005), ('tape', .003)]:
            name = f'{side}-{surface}'
            with np.load(output / f'{name}.npz') as data:
                v, f = data['v'], data['f']
            paths = hulls(meshes, name, v, f, axis, thickness)
            for path in paths:
                mesh_element(link, 'collision', path.relative_to(output))
            parts[side][surface] = len(paths)
        # Retain the plastic visual already referenced by the source URDF.
        mesh_element(link, 'visual', os.path.relpath(TAPE / f'{side}_tape.obj', output))

    write_xml(output / 'robot.urdf', model)
    source_paths = [PIECE_SCENE, ASSET / 'model.blend', ARM_MODEL, FROZEN / 'robot_windows.urdf',
                    *[TAPE / f'{side}_tape.obj' for side in JAWS]]
    (output / 'collision-manifest.json').write_text(json.dumps(dict(
        board=board_info, parts=parts,
        source_sha256={str(path.relative_to(ROOT)): digest(path) for path in source_paths},
        urdf_sha256={path.name: digest(path) for path in sorted(output.glob('*.urdf'))},
    ), indent=2) + '\n')


def validate(output):
    """Verify the URDF importer kept the seam, all supports, and the tape hulls."""
    import pybullet as p

    manifest = json.loads((output / 'collision-manifest.json').read_text())
    client = p.connect(p.DIRECT)
    options = dict(physicsClientId=client)
    flags = p.URDF_USE_INERTIA_FROM_FILE | p.URDF_IGNORE_VISUAL_SHAPES
    try:
        p.setGravity(0, 0, -9.81, **options)
        board = p.loadURDF(str(output / 'board.urdf'), useFixedBase=True, flags=flags, **options)
        ys = (.087, .099, .111)
        hits = p.rayTestBatch([[.110, y, .03] for y in ys], [[.110, y, -.03] for y in ys], **options)
        surface = [hit[3][2] for hit in hits]
        if any(hit[0] != board for hit in hits) or not (
            abs(surface[0]) < .0001 and -.0014 < surface[1] < -.001 and abs(surface[2]) < .0001
        ):
            raise ValueError(f'Board must preserve the grid surface and fold seam, got {surface}')
        bodies = {
            kind: p.loadURDF(str(output / f'{kind}.urdf'), [.041 + i * .025, .061, .007], flags=flags, **options)
            for i, kind in enumerate(PIECES)
        }
        for _ in range(120):
            p.stepSimulation(**options)
        supported = {}
        for kind, body in bodies.items():
            count = len(p.getCollisionShapeData(body, -1, **options))
            _, quat = p.getBasePositionAndOrientation(body, **options)
            if (count != manifest['parts'][kind]['hulls'] or not p.getContactPoints(body, board, **options)
                    or p.getMatrixFromQuaternion(quat)[8] < .98):
                raise ValueError(f'{kind} did not import and settle upright on the board')
            supported[kind] = count
        arm = p.loadURDF(str(output / 'robot.urdf'), [0, -.2, .15], useFixedBase=True, flags=flags, **options)
        links = {p.getJointInfo(arm, j, **options)[12].decode(): j
                 for j in range(p.getNumJoints(arm, **options))}
        jaws = {}
        for side, (_, _, name, _) in JAWS.items():
            count = len(p.getCollisionShapeData(arm, links[name], **options))
            if count != sum(manifest['parts'][side].values()):
                raise ValueError(f'{side} jaw imported {count} collision shapes')
            jaws[side] = count
        return dict(board_ray_heights_m=surface, upright_pieces=supported, jaw_hulls=jaws)
    finally:
        p.disconnect(client)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=lambda value: Path(value).resolve())
    parser.add_argument('--blender', type=Path, default=BLENDER)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / 'blender-export.log').open('w') as log:
        subprocess.run([str(args.blender.resolve()), '-b', '-t', '4', '--python-exit-code', '1',
                        '--python', str(Path(__file__).resolve()), '--', str(args.output)],
                       cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    build_urdfs(args.output)
    (args.output / 'bullet-validation.json').write_text(json.dumps(validate(args.output), indent=2) + '\n')


if __name__ == '__main__':
    if '--' in sys.argv:
        export_in_blender(Path(sys.argv[sys.argv.index('--') + 1]))
    else:
        main()
