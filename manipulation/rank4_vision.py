"""Fit a knight silhouette in calibrated, undistorted Blender images."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull


# Support functions in pixel directions capture more shape than the image box.
ANGLES = np.arange(12) * np.pi / 6
DIRECTIONS = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))
RESTING_MESH_ORIGIN_Z_M = .00104


class KnightLocalizer:
    def __init__(self, vertices, views, fovs):
        self.vertices = vertices[ConvexHull(vertices).vertices]
        self.views = views
        self.fovs = fovs

    def estimate(self, masks, camera_poses, expected_xy, *, held_z_m=None):
        observations = []
        for view in self.views:
            mask = masks[view]
            row, col = np.nonzero(mask)
            if len(row) < 15 or (row.min() == 0 or col.min() == 0 or
                                 row.max() == mask.shape[0] - 1 or col.max() == mask.shape[1] - 1):
                continue
            height, width = mask.shape
            focal = height / (2 * np.tan(np.deg2rad(self.fovs[view]) / 2))
            camera = np.linalg.inv(camera_poses[view])
            pixel_support = (np.column_stack((col, row)) @ DIRECTIONS.T).max(axis=0)
            observations.append((view, camera, focal, np.array([width, height]) / 2 - .5,
                                 pixel_support, len(row)))
        if not observations:
            raise ValueError('No usable untruncated knight silhouette')

        def residual(params):
            x, y, yaw, *height = params
            z = height[0] / 1000 if height else RESTING_MESH_ORIGIN_Z_M
            cosine, sine = np.cos(yaw), np.sin(yaw)
            rotation = [[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]]
            points = self.vertices @ np.asarray(rotation).T + [x / 1000, y / 1000, z]
            errors = []
            for _, camera, focal, center, observed, _ in observations:
                xyz = points @ camera[:3, :3].T + camera[:3, 3]
                uv = xyz[:, :2] / xyz[:, 2, None] * focal + center
                errors.append((uv @ DIRECTIONS.T).max(axis=0) - observed)
            return np.concatenate(errors)

        xy = np.asarray(expected_xy) * 1000
        lower, upper = np.r_[xy - 12, -2 * np.pi], np.r_[xy + 12, 3 * np.pi]
        height = [] if held_z_m is None else [held_z_m * 1000]
        scale = [3, 3, .5]
        if height:
            lower, upper = np.r_[lower, max(0., height[0] - 3)], np.r_[upper, height[0] + 3]
            scale.append(2)
        fits = [least_squares(residual, [*xy, yaw, *height], bounds=(lower, upper), loss='soft_l1',
                              x_scale=scale, max_nfev=100)
                for yaw in np.linspace(0, 2*np.pi, 8, endpoint=False)]
        fit = min(fits, key=lambda item: item.cost)
        rms = float(np.sqrt(np.mean(fit.fun ** 2)))
        # A held piece is partially occluded by the fingers.
        if rms > (7 if height else 4) or np.any(np.abs(fit.x[:2] - xy) >= 11.9):
            raise ValueError(f'Knight silhouette fit rejected ({rms:.2f} px RMS)')
        result = dict(xy_m=(fit.x[:2] / 1000).tolist(), yaw_deg=float(np.rad2deg(fit.x[2]) % 360),
                    rms_px=rms, views={view: pixels for view, *_, pixels in observations})
        if height:
            result['z_m'] = float(fit.x[3] / 1000)
        return result
