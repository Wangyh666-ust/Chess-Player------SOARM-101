"""Collision asset transforms, using tiny synthetic files rather than live robots."""

import itertools
from pathlib import Path
import struct
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from manipulation.approach_geometry import collision_boxes, mesh_vertices


class QuaternionMath:
    """Only the pure quaternion operations used by the asset reader."""

    def getQuaternionFromEuler(self, rpy):
        return Rotation.from_euler("xyz", rpy).as_quat()

    def getMatrixFromQuaternion(self, quaternion):
        return Rotation.from_quat(quaternion).as_matrix().ravel()


class ApproachGeometryTests(unittest.TestCase):
    def test_mesh_scale_collision_origin_and_frame_rotation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vertices = list(itertools.product((-1, 1), (-2, 2), (0, 3)))
            mesh = root / "box.obj"
            mesh.write_text("\n".join("v " + " ".join(map(str, p)) for p in vertices))
            urdf = root / "part.urdf"
            urdf.write_text('<robot><link><collision><origin xyz="0.01 0 0"/>'
                            '<geometry><mesh filename="box.obj" scale="0.001 0.001 0.001"/>'
                            '</geometry></collision></link></robot>')
            link = ET.parse(urdf).getroot().find("link")
            transform = np.array([[0, -1, 0, 0], [1, 0, 0, .02], [0, 0, 1, 0], [0, 0, 0, 1]])
            hashes = {}
            boxes = collision_boxes(urdf, link, transform, QuaternionMath(), hashes)

            np.testing.assert_allclose(boxes[0], [[-.002, .029, 0], [.002, .031, .003]])
            self.assertEqual(set(hashes), {str(mesh), str(urdf)})

    def test_binary_stl_and_corrupt_asset(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "part.stl"
            # Two triangles provide six vertices; normals are ignored.
            triangle = struct.pack("<12fH", 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0)
            path.write_bytes(b"\0" * 80 + struct.pack("<I", 2) + triangle * 2)
            self.assertEqual(mesh_vertices(path).shape, (6, 3))

            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, "binary STL"):
                mesh_vertices(path)
