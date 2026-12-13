"""Find the right court boundary from the dark stripe in the raw frame."""

import cv2
import numpy as np

from .auto_arc import _smooth_path

# Visible row band, approximate horizontal origin and slope, search width.
# Camera 1 only sees the edge of the thick stripe at the bottom right.
WINDOWS = {
    "camera_1": (.875, .993, 1.000, -.19, .029),
    "camera_2": (.597, .971, .881, -1.61, .045),
}


def find_right_sideline(reference, camera, person_box=None, *, support=None):
    height, width = reference.shape[:2]
    top, bottom, origin, slope, fraction = WINDOWS[camera]
    count = 42
    ys = np.unique(np.rint(np.linspace(top * height, bottom * height, count)).astype(int))
    guide = origin * width + slope * (ys - top * height) * (width / height) / (1920 / 1080)
    radius = max(12, round(fraction * width))
    gray = cv2.GaussianBlur(cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    radius_scales = sorted(set(max(3, round(step * width / 1920))
                               for step in ((10, 14, 18) if camera == "camera_1" else (7, 11, 15))))
    xs = np.arange(max(radius_scales[-1], int(guide.min() - radius)),
                   min(width - radius_scales[-1], int(guide.max() + radius)))
    if len(xs) < 2 or len(ys) < 10:
        raise ValueError("Sideline search window is too small")
    center = gray[ys[:, None], xs[None, :]].astype(float)
    contrast = np.maximum.reduce([
        np.minimum(gray[ys[:, None], (xs - step)[None, :]],
                   gray[ys[:, None], (xs + step)[None, :]]) - center for step in radius_scales
    ])
    distance = xs[None, :] - guide[:, None]
    occluded = np.zeros_like(contrast, dtype=bool)
    if person_box is not None:
        x1, y1, x2, y2 = person_box
        occluded = ((xs[None, :] >= x1 - 6) & (xs[None, :] <= x2 + 6)
                    & (ys[:, None] >= y1 - 10) & (ys[:, None] <= y2 + 10))
    if support is not None:
        occluded |= ~support[ys[:, None], xs[None, :]]
    score = np.clip(contrast, 0, 125) - .008 * distance**2
    score[occluded] = 0
    score[np.abs(distance) > radius] = -1e6
    path = _smooth_path(score, guide)
    rows = np.arange(len(ys))
    seen = (contrast[rows, path] >= 28) & ~occluded[rows, path] & (center[rows, path] <= 145)
    points = np.column_stack((xs[path[seen]], ys[seen]))
    if len(points) < 10:
        raise ValueError("Too few independently observed dark sideline samples")

    # Retain only observations on the same straight stripe, independent of H.
    vx, vy, x0, y0 = cv2.fitLine(points.astype(np.float32), cv2.DIST_HUBER, 0, .01, .01).ravel()
    residual = np.abs(vy * (points[:, 0] - x0) - vx * (points[:, 1] - y0))
    points = points[residual <= max(4, width * .003)]
    if len(points) < 10 or np.ptp(points[:, 1]) < height * .067:
        raise ValueError("The sideline is too short or inconsistent for an independent check")
    return points
