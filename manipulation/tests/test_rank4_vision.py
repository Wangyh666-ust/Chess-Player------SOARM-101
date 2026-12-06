import unittest

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull

from manipulation.rank4_vision import KnightLocalizer


class KnightLocalizerTests(unittest.TestCase):
    def test_calibrated_masks_recover_off_center_pose(self):
        vertices = np.array([[-.007, -.006, 0], [.007, -.006, 0], [.007, .006, 0],
                             [-.007, .006, 0], [-.006, -.003, .023], [.002, -.003, .027],
                             [-.006, .003, .023], [.002, .003, .027]])
        views = ('fixed', 'wrist')
        fovs = dict.fromkeys(views, 50)
        poses = {view: np.diag([1., -1, -1, 1]) for view in views}
        poses['fixed'][:3, 3] = [.16, .11, .34]
        poses['wrist'][:3, 3] = [.12, .079, .105]
        expected = np.array([.137, .084])
        yaw = np.deg2rad(77)
        rotation = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        localizer = KnightLocalizer(vertices, views, fovs)
        for z, held_z in ((.00104, None), (.0045, .0042)):
            with self.subTest(held=held_z is not None):
                points = vertices @ rotation.T + [*expected, z]
                masks = {}
                for view, camera in poses.items():
                    cv = (points - camera[:3, 3]) @ camera[:3, :3]
                    pixel = cv[:, :2] / cv[:, 2:] * (180 / np.tan(np.deg2rad(25))) + [319.5, 179.5]
                    mask = Image.new('1', (640, 360))
                    ImageDraw.Draw(mask).polygon([tuple(p) for p in pixel[ConvexHull(pixel).vertices]], fill=1)
                    masks[view] = np.asarray(mask)
                actual = localizer.estimate(masks, poses, [.138875, .086625], held_z_m=held_z)
                np.testing.assert_allclose(actual['xy_m'], expected, atol=.00055)
                self.assertEqual(set(actual['views']), set(views))
                if held_z is not None:
                    self.assertAlmostEqual(actual['z_m'], z, delta=.002)
        with self.assertRaisesRegex(ValueError, 'No usable'):
            localizer.estimate({view: np.zeros((360, 640)) for view in views}, poses, expected)
