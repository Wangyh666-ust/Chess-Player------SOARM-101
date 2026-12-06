"""Map between wrist-camera rays and cropped recording pixels."""

import numpy as np


def video_pixels(lens, ray):
    """Project forward-facing OpenCV rays onto native recording pixels."""
    x, y = np.asarray(ray, dtype=float)[:2] / ray[2]
    radius = np.hypot(x, y)
    theta = np.arctan(radius)
    k1, k2 = lens["fisheye_coefficients"]
    scale = theta * (1 + theta**2 * (k1 + k2 * theta**2)) / radius if radius else 1
    fx, fy, cx, cy = lens["fx_fy_cx_cy"]
    return np.asarray(lens["still_to_video"]) @ [fx*x*scale + cx, fy*y*scale + cy, 1]


def render_map(lens, width, height):
    """Inverse-map output pixel centres to a centred Bullet pinhole render."""
    vw, vh = lens["video_size"]
    y, x = np.indices((height, width))
    video = np.stack(((x + 0.5)*vw/width - 0.5, (y + 0.5)*vh/height - 0.5), axis=-1)
    fx, fy, cx, cy = lens["fx_fy_cx_cy"]
    if "brown_coefficients" in lens:
        # Invert OpenCV's five-coefficient radial/tangential distortion.
        distorted = (video - [cx, cy]) / [fx, fy]
        k1, k2, p1, p2, k3 = lens["brown_coefficients"]
        rays = distorted.copy()
        for _ in range(12):
            x, y = np.moveaxis(rays, -1, 0)
            r2 = x*x + y*y
            radial = 1 + r2*(k1 + r2*(k2 + r2*k3))
            tangential = np.stack((2*p1*x*y + p2*(r2 + 2*x*x),
                                   p1*(r2 + 2*y*y) + 2*p2*x*y), axis=-1)
            rays = (distorted - tangential) / radial[..., None]
    else:
        affine = np.asarray(lens["still_to_video"])
        still = (video - affine[:, 2]) @ np.linalg.inv(affine[:, :2]).T
        distorted = (still - [cx, cy]) / [fx, fy]
        rd = np.linalg.norm(distorted, axis=-1)
        theta = rd.copy()
        k1, k2 = lens["fisheye_coefficients"]
        for _ in range(8):
            theta -= (theta*(1 + k1*theta**2 + k2*theta**4) - rd) / (1 + 3*k1*theta**2 + 5*k2*theta**4)
        scale = np.divide(np.tan(theta), rd, out=np.ones_like(rd), where=rd > 0)
        rays = distorted * scale[..., None]
    # Supersample the pinhole buffer so that the final crop retains pad edges.
    w, h = max(4, 2*width), max(4, 2*height)
    focal = min((w/2-1.5)/np.max(abs(rays[..., 0])), (h/2-1.5)/np.max(abs(rays[..., 1])))
    # TinyRenderer raster coordinates have their origin at bottom left before readback.
    coords = rays*focal + [w/2, h/2-1]
    lower = np.floor(coords).astype(int)
    wx, wy = np.moveaxis((coords-lower).astype(np.float32), -1, 0)
    return w, h, float(np.rad2deg(2*np.arctan(h/(2*focal)))), lower, wx[..., None], wy[..., None]
