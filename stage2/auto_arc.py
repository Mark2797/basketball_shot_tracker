"""Detect the outer painted arc directly in a fixed camera reference frame."""

import cv2
import numpy as np

# Search the visible foreground of each camera. The bands are intentionally
# wider than the paint and independent of the candidate H and court template.
ARC_WINDOWS = {
    "camera_1": (.10, .86, .54, .787, .46),
    "camera_2": (.09, .80, .48, .589, .54),
}
FREE_THROW_WINDOWS = {
    "camera_1": (.26, .38, .268, .757, 1.05),
    "camera_2": (.105, .286, .211, .530, 1.75),
}


def _smooth_path(emission, guide):
    """Find the strongest continuous stripe, allowing gaps at paint crossings."""
    columns, rows = emission.shape
    y = np.arange(rows)
    displacement = y[:, None] - y[None, :]
    parent = np.empty((columns, rows), dtype=int)
    score = emission[0].copy()
    for col in range(1, columns):
        delta = displacement - (guide[col] - guide[col - 1])
        transition = score[None, :] - .52 * delta**2
        parent[col] = transition.argmax(axis=1)
        score = emission[col] + transition[y, parent[col]]
    path = np.empty(columns, dtype=int)
    path[-1] = score.argmax()
    for col in range(columns - 1, 0, -1):
        path[col - 1] = parent[col, path[col]]
    return path


def find_outer_arc(reference, camera, person_box=None, *, support=None):
    """Return observed stripe pixels spread across the visible arc, or reject."""
    return _find_arc(reference, ARC_WINDOWS[camera], .051, person_box=person_box, support=support)


def find_free_throw_arc(reference, camera, outer_arc, support):
    """Find the independently painted semicircle and exclude the outer stripe."""
    return _find_arc(reference, FREE_THROW_WINDOWS[camera], .027,
                     excluded_line=np.asarray(outer_arc["image"]), support=support)


def _find_arc(reference, window, band, *, person_box=None, excluded_line=None, support=None):
    height, width = reference.shape[:2]
    left, right, apex_x, apex_y, curvature = window
    xs = np.unique(np.rint(np.linspace(width * left, width * right, 76)).astype(int))
    count = len(xs)
    guide = height * (apex_y - curvature * (xs / width - apex_x)**2)
    radius = max(12, round(band * height))
    gray = cv2.GaussianBlur(cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    rows = np.arange(max(12, int(guide.min() - radius)), min(height - 12, int(guide.max() + radius)))
    if not len(rows):
        raise ValueError("No visible arc search window")
    center = gray[rows[None, :], xs[:, None]].astype(float)
    contrast = np.maximum.reduce([
        np.minimum(gray[(rows + step)[None, :], xs[:, None]],
                   gray[(rows - step)[None, :], xs[:, None]]) - center
        for step in (4, 7, 10)
    ])
    distance = rows[None, :] - guide[:, None]
    emission = np.where(np.abs(distance) <= radius,
                        np.clip(contrast, 0, 65) - .003 * distance**2, -1e6)
    occluded = np.zeros_like(emission, dtype=bool)
    if person_box is not None:
        x1, y1, x2, y2 = person_box
        occluded = ((xs[:, None] >= x1 - 6) & (xs[:, None] <= x2 + 6)
                    & (rows[None, :] >= y1 - 10) & (rows[None, :] <= y2 + 10))
    if excluded_line is not None:
        outer_y = np.interp(xs, excluded_line[:, 0], excluded_line[:, 1], left=np.inf, right=np.inf)
        # The free-throw arc is the inner stripe in this window. Skip the
        # section where the stripes are too close to distinguish reliably.
        occluded |= rows[None, :] >= (outer_y[:, None] - 8 * height / 1080)
    if support is not None:
        occluded |= ~support[rows[None, :], xs[:, None]]
    # Keep a continuous path across gaps without turning them into samples.
    emission[occluded & (np.abs(distance) <= radius)] = 0
    path = _smooth_path(emission, guide)
    strength = contrast[np.arange(count), path]
    observed = (strength >= 10) & ~occluded[np.arange(count), path]
    regional_counts = [int(region.sum()) for region in np.array_split(observed, 3)]
    if observed.sum() < count * .55 or min(regional_counts) < 7:
        raise ValueError("The detected arc has insufficient painted support across the view")
    # Skip path positions that did not show actual dark paint.
    points = np.column_stack((xs[observed], rows[path[observed]]))
    return {"role": "check", "image": points.tolist()}, regional_counts
