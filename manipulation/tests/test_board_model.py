"""Keep measured square targets, the seam and structured observations aligned."""

import json
import math
from types import SimpleNamespace
import unittest

import numpy as np

from manipulation.board_model import ASSET, cell_geometry, nearest_body_gap, surface_height
from manipulation.observations import simulation_context, validate_context


class BoardModelTests(unittest.TestCase):
    def test_nearest_gap_expands_only_until_a_valid_nearest_surface(self):
        radii = []

        def closest(body, obstacle, distance, **kwargs):
            radii.append(distance)
            return [] if distance < .007 else [(0, body, obstacle, -1, -1, 0, 0, 0, .007)]

        physics = SimpleNamespace(getClosestPoints=closest)
        self.assertEqual(nearest_body_gap(physics, 0, 10, 1), .007)
        self.assertEqual(radii, [.002, .005, .01])

        physics.getClosestPoints = lambda *args, **kwargs: [(0, 10, 1, -1, -1, 0, 0, 0, -.001)]
        self.assertEqual(nearest_body_gap(physics, 0, 10, 1), -.001)

        physics.getClosestPoints = lambda *args, **kwargs: [(0,) * 9]
        with self.assertRaisesRegex(RuntimeError, "Invalid Bullet"):
            nearest_body_gap(physics, 0, 10, 1)

        physics.getClosestPoints = lambda *args, **kwargs: []
        with self.assertRaises(ValueError):
            nearest_body_gap(physics, 0, 10, 1)

    def test_exported_height_and_legacy_snapshot_convention(self):
        dimensions = json.loads((ASSET / "dimensions.json").read_text())
        legacy = dict(dimensions=dimensions)
        calibrated = dict(dimensions=dimensions, surface_height_m=0.019)

        self.assertAlmostEqual(surface_height(legacy), 0.018)
        self.assertAlmostEqual(surface_height(calibrated), 0.019)

        for value in (float("nan"), -0.019, 0, True):
            with self.assertRaises(ValueError):
                surface_height(dict(dimensions=dimensions, surface_height_m=value))

    def test_all_square_centres_and_seam_survive_context_validation(self):
        dimensions = json.loads((ASSET / "dimensions.json").read_text())
        sizes = [dimensions[k] / 8000 for k in ("grid_width_mm", "grid_depth_mm")]
        yaw = 0.7
        rotation = np.array([[math.cos(yaw), -math.sin(yaw)],
                             [math.sin(yaw), math.cos(yaw)]])
        centre = np.array([0.27, 0.03])

        def square_xyz(square):
            file, rank = ord(square[0]) - ord("a"), int(square[1]) - 1
            x, y, _, _ = cell_geometry(dimensions, file, rank)
            return [*(centre + rotation @ [x, y]), 0.019]

        world = SimpleNamespace(
            square_xyz=square_xyz,
            cfg=dict(square_m=0.025, cell_size_m=sizes,
                     board_model=dict(dimensions=dimensions)),
            case=dict(source="a1", dest="h8", pieces=[
                dict(square="a1", type="pawn", color=True),
            ]),
        )

        for index in range(1, 64):
            square = chr(ord("a") + index % 8) + str(index // 8 + 1)
            world.case["dest"] = square
            context = simulation_context(world)
            validate_context(context, context)
            np.testing.assert_allclose(context["destination_xyz_m"], square_xyz(square), atol=1e-10)

        lower = cell_geometry(dimensions, 0, 3)
        upper = cell_geometry(dimensions, 0, 4)
        gap = (upper[1] - upper[3] / 2) - (lower[1] + lower[3] / 2)
        self.assertAlmostEqual(gap, dimensions["seam_mm"] / 1000)
        self.assertEqual(sizes, [0.02525, 0.02475])

        context["seam_width_m"] = -0.001
        with self.assertRaises(ValueError):
            validate_context(context, context)
