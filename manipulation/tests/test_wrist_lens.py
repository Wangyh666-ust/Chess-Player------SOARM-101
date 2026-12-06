"""The cropped ACT image and the synthetic visibility check must share rays."""
import json
from pathlib import Path
import unittest

import numpy as np

from manipulation.wrist_lens import render_map, video_pixels


class WristLensTests(unittest.TestCase):
    def test_inverse_map_agrees_with_forward_visibility_at_corners_and_centre(self):
        cameras = json.loads((Path(__file__).parents[1]/"configs/cameras.json").read_text())
        lens = cameras["wrist"]["lens"]
        for width, height in [(320, 180), (160, 120), (1, 1)]:
            w, h, fov, lower, wx, wy = render_map(lens, width, height)
            focal = h / (2*np.tan(np.deg2rad(fov/2)))
            for x, y in [(0, 0), (width-1, height-1), (width//2, height//2)]:
                u, v = lower[y, x]
                self.assertTrue(0 <= u < w-1 and 0 <= v < h-1)
                ray = [(u+float(wx[y,x,0])-w/2)/focal,
                       (v+float(wy[y,x,0])-h/2+1)/focal, 1]
                expected = (np.array([x+.5,y+.5])*lens["video_size"]/[width,height])-.5
                np.testing.assert_allclose(video_pixels(lens, ray), expected, atol=1e-4)

    def test_fixed_brown_map_round_trip(self):
        cameras = json.loads((Path(__file__).parents[1]/"configs/cameras.json").read_text())
        lens = cameras["fixed"]["lens"]
        k1, k2, p1, p2, k3 = lens["brown_coefficients"]
        fx, fy, cx, cy = lens["fx_fy_cx_cy"]
        width, height = 320, 180
        w, h, fov, lower, wx, wy = render_map(lens, width, height)
        focal = h/(2*np.tan(np.deg2rad(fov/2)))
        x = (lower[...,0]+wx[...,0]-w/2)/focal
        y = (lower[...,1]+wy[...,0]-h/2+1)/focal
        r2 = x*x+y*y
        radial = 1+k1*r2+k2*r2**2+k3*r2**3
        u = fx*(x*radial+2*p1*x*y+p2*(r2+2*x*x))+cx
        v = fy*(y*radial+p1*(r2+2*y*y)+2*p2*x*y)+cy
        j, i = np.indices((height, width))
        np.testing.assert_allclose((u+.5)*width/lens["video_size"][0]-.5, i, atol=1e-4)
        np.testing.assert_allclose((v+.5)*height/lens["video_size"][1]-.5, j, atol=1e-4)
