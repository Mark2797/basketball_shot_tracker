"""Recover court markings from a reference image using the half-court layout."""

from itertools import combinations

import cv2
import numpy as np

from .geometry import transform
from .line_geometry import SEGMENTS, _resample, line_errors, projected_segments, refine_homography


FIT_LINES = ("baseline", "left_lane", "right_lane", "free_throw_line")
CHECK_MARKINGS = ("left_sideline", "right_sideline", "outer_arc")
WORK_SIZE = 1280
MAX_LINES = 54
MAX_FITS = 32
RIDGE_DIRECTIONS = 8
FIT_LIMIT = 4.0
ARC_FIT_LIMIT = 6.0
CHECK_LIMIT = 10.0
FOCAL_LENGTHS = WORK_SIZE * np.array([.40, .60, .85, 1.2, 1.8, 2.6])

LANE_CORNERS = np.float32([
    SEGMENTS["left_lane"][0], SEGMENTS["right_lane"][0],
    SEGMENTS["right_lane"][1], SEGMENTS["left_lane"][1],
])
PROBE_POINTS = np.vstack((LANE_CORNERS, SEGMENTS["baseline"], SEGMENTS["outer_arc"][::80]))
BASELINE_CENTER = LANE_CORNERS[:2].mean(axis=0)
LANE_DEPTH = LANE_CORNERS[2:].mean(axis=0) - BASELINE_CENTER
HOOP_GROUND_ZONE = BASELINE_CENTER + np.linspace(.10, .40, 5)[:, None] * LANE_DEPTH


def _between(a, b, count):
    return a + np.linspace(.06, .94, count)[:, None] * (b - a)


GUIDES = {
    name: _between(*SEGMENTS[name], 24) if len(SEGMENTS[name]) == 2 else SEGMENTS[name][::6]
    for name in (*FIT_LINES, "free_throw_arc", *CHECK_MARKINGS)
}
GUIDES["baseline"] = _between(*LANE_CORNERS[:2], 24)
GUIDES["baseline_left"] = _between(SEGMENTS["baseline"][0], LANE_CORNERS[0], 24)
GUIDES["baseline_right"] = _between(LANE_CORNERS[1], SEGMENTS["baseline"][1], 24)
GUIDE_POINTS = np.concatenate(list(GUIDES.values()))
GUIDE_TANGENTS = np.concatenate([np.gradient(points, axis=0) for points in GUIDES.values()])
GUIDE_STARTS = np.r_[0, np.cumsum([len(points) for points in GUIDES.values()])[:-1]]


def _working_image(reference, person_box):
    height, width = reference.shape[:2]
    ratio = WORK_SIZE / max(width, height)
    size = (max(1, round(width * ratio)), max(1, round(height * ratio)))
    scaled = cv2.resize(reference, size, interpolation=cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR)
    gray = cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY)
    usable = np.ones_like(gray, dtype=bool)
    sx, sy = size[0] / width, size[1] / height
    to_work = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1.]])
    if person_box is not None:
        corners = transform(to_work, np.asarray(person_box).reshape(2, 2))
        padding = 12
        x1, y1 = np.clip(np.floor(corners[0] - padding).astype(int), 0, size)
        x2, y2 = np.clip(np.ceil(corners[1] + padding).astype(int), 0, size)
        usable[y1:y2, x1:x2] = False
    return gray, usable, to_work


def _ridge_images(gray, usable):
    """Paint contrast on both sides of a stripe, for each stroke direction."""
    height, width = gray.shape
    pad = 8
    padded = np.pad(gray.astype(np.int16), pad, mode="edge")
    center = padded[pad:pad + height, pad:pad + width]
    result = []
    tolerance = np.ones((7, 7), np.uint8)
    for theta in np.arange(RIDGE_DIRECTIONS) * (np.pi / RIDGE_DIRECTIONS):
        normal = np.array([-np.sin(theta), np.cos(theta)])
        strength = np.zeros_like(center)
        for distance in (2, 4, 7):
            x, y = np.rint(normal * distance).astype(int)
            before = padded[pad - y:pad - y + height, pad - x:pad - x + width]
            after = padded[pad + y:pad + y + height, pad + x:pad + x + width]
            strength = np.maximum(strength, np.maximum(np.minimum(before, after) - center,
                                                        center - np.maximum(before, after)))
        response = cv2.dilate(strength.astype(np.uint8), tolerance)
        result.append(np.where(usable, response, 0))
    return np.stack(result)


def _line_candidates(gray, usable):
    """Merge nearby fragments in line coordinates, including vertical lines."""
    detector = cv2.createLineSegmentDetector()
    detected = detector.detect(gray)[0]
    if detected is None:
        return np.empty((0, 3)), np.empty((0, 2))
    segments = detected.reshape(-1, 2, 2).astype(float)
    lengths = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1)
    keep = np.flatnonzero(lengths >= 20)
    order = keep[np.argsort(-lengths[keep], kind="stable")[:450]]
    segments, lengths = segments[order], lengths[order]
    middle = np.rint(segments.mean(axis=1)).astype(int)
    middle = np.clip(middle, 0, np.array(gray.shape[::-1]) - 1)
    keep = usable[middle[:, 1], middle[:, 0]]
    segments, lengths = segments[keep], lengths[keep]
    directions = (segments[:, 1] - segments[:, 0]) / lengths[:, None]
    claimed = np.zeros(len(segments), dtype=bool)
    lines = []
    for i, (origin, direction) in enumerate(zip(segments[:, 0], directions)):
        if claimed[i]:
            continue
        normal = direction[::-1] * [-1, 1]
        along = (segments - origin) @ direction
        across = (segments - origin) @ normal
        members = (~claimed & (np.max(np.abs(across), axis=1) <= 5)
                   & (np.abs(directions @ direction) >= .998)
                   & (along.max(axis=1) >= -175) & (along.min(axis=1) <= lengths[i] + 175))
        claimed |= members
        points = segments[members].reshape(-1, 2)
        dx, dy, x, y = cv2.fitLine(points.astype(np.float32), cv2.DIST_HUBER, 0, .01, .01).ravel()
        direction = np.array([dx, dy], dtype=float)
        normal = direction[::-1] * [-1, 1]
        along = points @ direction
        interval = (along.min(), along.max())
        # Length matters more than the number of fragments from the same stripe.
        strength = min(np.sum(lengths[members]), (interval[1] - interval[0]) * 1.4)
        if strength >= 36:
            lines.append((strength, np.r_[normal, -normal @ [x, y]], interval))
    ranked = sorted(lines, key=lambda item: item[0], reverse=True)[:MAX_LINES]
    return (np.asarray([line for _, line, _ in ranked]).reshape(-1, 3),
            np.asarray([interval for _, _, interval in ranked]).reshape(-1, 2))


def _lane_quadrilaterals(lines, spans, size):
    """Four observed lines must form a well-spread, supported key outline."""
    crossings = np.cross(lines[:, None, :], lines[None, :, :])
    depth = crossings[..., 2]
    points = crossings[..., :2] / np.where(np.abs(depth) >= .14, depth, np.nan)[..., None]
    direction = lines[:, [1, 0]] * [1, -1]
    along = np.einsum("ijk,ik->ij", points, direction)
    # An edge fragment can end well short of an intersection on a worn line.
    # Later pixel checks require paint across the proposed side.
    near = (along >= spans[:, :1] - 205) & (along <= spans[:, 1:] + 205)
    inside = np.all((points >= 4) & (points < np.asarray(size) - 4), axis=2)
    minimum_area = .0035 * size[0] * size[1]
    adjacent = [set(np.flatnonzero(row)) for row in near & near.T & inside]
    for first, neighbors in enumerate(adjacent):
        for second, fourth in combinations(sorted(index for index in neighbors if index > first), 2):
            for third in sorted(adjacent[second] & adjacent[fourth]):
                if third <= first:
                    continue
                corners = np.float32([points[first, second], points[second, third],
                                      points[third, fourth], points[fourth, first]])
                sides = np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1)
                area = cv2.contourArea(corners, oriented=True)
                if (min(sides) < 28 or max(sides) > 12 * min(sides) or
                        abs(area) < minimum_area or not cv2.isContourConvex(corners)):
                    continue
                # Preserve the template winding for an ordinary, unmirrored
                # camera above the floor. The visible markings identify the end.
                yield corners if area > 0 else corners[::-1]


def _guide_support(court_to_image, ridges):
    homogeneous = GUIDE_POINTS @ court_to_image[:, :2].T + court_to_image[:, 2]
    depth = homogeneous[:, 2]
    if np.min(depth) <= 1e-6 and np.max(depth) >= -1e-6:
        return None
    points = homogeneous[:, :2] / depth[:, None]
    image_size = ridges.shape[2], ridges.shape[1]
    visible = np.all((points >= 0) & (points < image_size), axis=1)
    if np.count_nonzero(visible) < 65:
        return None
    derivative = GUIDE_TANGENTS[visible] @ court_to_image[:, :2].T
    tangent = derivative[:, :2] - points[visible] * derivative[:, 2, None]
    directions = np.rint(np.arctan2(tangent[:, 1], tangent[:, 0]) * (RIDGE_DIRECTIONS / np.pi))
    directions = directions.astype(int) % RIDGE_DIRECTIONS
    xy = points[visible].astype(int)
    strength = np.zeros(len(points))
    strength[visible] = np.clip((ridges[directions, xy[:, 1], xy[:, 0]].astype(float) - 8) / 30, 0, 1)
    counts = np.add.reduceat(visible, GUIDE_STARTS)
    coverage = np.add.reduceat(strength, GUIDE_STARTS) / np.maximum(counts, 1)
    support = dict(zip(GUIDES, np.where(counts >= 10, coverage, 0)))
    fit = [support[name] for name in FIT_LINES]
    wings = max(support["baseline_left"], support["baseline_right"])
    checks = sorted((support[name] for name in CHECK_MARKINGS), reverse=True)
    if min(fit) < .21 or checks[0] < .19 or wings < .22:
        return None
    return float(np.mean(fit) + .35 * min(fit) + .6 * wings + .7 * support["free_throw_arc"]
                 + .6 * checks[0] + .25 * checks[1])


def _hoop_support(court_to_image, corners, hoop):
    if hoop is None:
        return 0.
    ground = transform(court_to_image, HOOP_GROUND_ZONE)
    # The hoop is above the court, so its image point is useful for choosing
    # a lane but cannot be used as a correspondence in a floor homography.
    gap = min(abs(ground[:, 0] - hoop[0]))
    width = max(40., np.linalg.norm(corners[1] - corners[0]) * .45)
    below = float(np.mean(ground[:, 1]) - hoop[1])
    return float(1.25 * np.exp(-.5 * (gap / width) ** 2) * np.clip(below / 65, 0, 1))


def _perspective_error(court_to_image, image_center):
    """Prefer a projected court with roughly orthogonal axes and uniform scale."""
    axes = court_to_image[:, :2]
    xy = axes[:2] - image_center[:, None] * axes[2]
    depth = FOCAL_LENGTHS[:, None] * axes[2]
    lengths = np.sqrt(np.sum(xy ** 2, axis=0) + depth ** 2)
    cosine = np.abs(xy[:, 0] @ xy[:, 1] + depth[:, 0] * depth[:, 1]) / np.prod(lengths, axis=1)
    stretch = np.abs(np.log(lengths[:, 0] / lengths[:, 1]))
    # Allow a wide focal-length range and the sketch's approximate proportions.
    return float(np.min(stretch + .8 * cosine))


def _rank_candidates(gray, usable, hoop):
    lines, spans = _line_candidates(gray, usable)
    ridges = _ridge_images(gray, usable)
    center = np.array(gray.shape[::-1]) / 2
    candidates = []
    for lane in _lane_quadrilaterals(lines, spans, gray.shape[::-1]):
        for offset in range(4):
            corners = np.roll(lane, -offset, axis=0)
            court_to_image = cv2.getPerspectiveTransform(LANE_CORNERS, corners)
            score = _guide_support(court_to_image, ridges)
            if score is not None:
                error = _perspective_error(court_to_image, center)
                combined = score + _hoop_support(court_to_image, corners, hoop) - .7 * min(error, 1.25)
                candidates.append((combined, score, corners, court_to_image))
    unique = []
    # Reserve part of the shortlist for layouts supported by the paint alone,
    # since unusual crops and lenses can make the perspective prior less useful.
    for column, budget in ((0, MAX_FITS * 3 // 4), (1, MAX_FITS // 4)):
        cutoff = len(unique) + budget
        for combined, _, corners, court_to_image in sorted(
                candidates, key=lambda item: item[column], reverse=True):
            if any(np.max(np.linalg.norm(corners - previous[1], axis=1)) < 7 for previous in unique):
                continue
            unique.append((combined, corners, court_to_image))
            if len(unique) == cutoff:
                break
    return unique, len(lines), len(candidates)


def _sample_pixels(image, points):
    flat = np.float32(points.reshape(-1, 2))
    values = cv2.remap(image, flat[:, 0:1].copy(), flat[:, 1:2].copy(),
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return values.reshape(points.shape[:-1]).astype(float)


def _arc_bow(points):
    chord = points[-1] - points[0]
    middle = points[len(points) // 4:3 * len(points) // 4]
    normal = chord[::-1] * [-1, 1]
    return float(np.median((middle - points[0]) @ normal) / max(np.linalg.norm(chord), 1e-6))


def _trace(gray, usable, polyline, *, radius, min_coverage, min_span, curved=False):
    """Measure paint centers along a hypothesized marking, in image pixels."""
    length = np.linalg.norm(np.diff(polyline, axis=0), axis=1).sum()
    spacing = max(6., length / 320)
    samples = _resample(polyline, spacing)
    if len(samples) < 8:
        return None
    tangent = samples[2:] - samples[:-2]
    normal = tangent[:, ::-1] * [-1, 1] / np.linalg.norm(tangent, axis=1)[:, None]
    samples = samples[1:-1]
    inside = np.all((samples >= 9) & (samples < np.array(gray.shape[::-1]) - 9), axis=1)
    samples, normal = samples[inside], normal[inside]
    if len(samples) < 8:
        return None
    xy = np.rint(samples).astype(int)
    visible = usable[xy[:, 1], xy[:, 0]]
    if np.count_nonzero(visible) < 8:
        return None

    offsets = np.arange(-radius, radius + 1)
    search = samples[:, None, :] + offsets[None, :, None] * normal[:, None, :]
    valid = np.all((search >= 8) & (search < np.array(gray.shape[::-1]) - 8), axis=2)
    indices = np.clip(np.rint(search).astype(int), 0, np.array(gray.shape[::-1]) - 1)
    valid &= usable[indices[..., 1], indices[..., 0]] & visible[:, None]
    center = _sample_pixels(gray, search)
    dark, light = np.zeros_like(center), np.zeros_like(center)
    for half_width in (2, 4, 7):
        offset = half_width * normal[:, None, :]
        before = _sample_pixels(gray, search - offset)
        after = _sample_pixels(gray, search + offset)
        dark = np.maximum(dark, np.minimum(before, after) - center)
        light = np.maximum(light, center - np.maximum(before, after))

    traces = []
    rows = np.arange(len(samples))
    for polarity, contrast in (("dark", dark), ("light", light)):
        score = np.where(valid, np.minimum(contrast, 40) - 1.8 * np.abs(offsets), -np.inf)
        best = np.argmax(score, axis=1)
        found = valid[rows, best] & (contrast[rows, best] >= 7)
        if np.count_nonzero(found) < max(8, min_coverage * np.count_nonzero(visible)):
            continue
        indices = np.flatnonzero(found)
        if (indices[-1] - indices[0]) * spacing < min_span:
            continue
        # Markings should cover separated portions, not just a crossing or a
        # single coincidental run of texture close to the projected marking.
        bins = np.array_split(np.flatnonzero(visible), 3)
        if any(np.count_nonzero(found[group]) < len(group) * min_coverage / 2 for group in bins):
            continue
        points = search[rows[found], best[found]]
        if curved:
            expected_bow = _arc_bow(samples[found])
            measured_bow = _arc_bow(points)
            if (expected_bow * measured_bow <= 0 or
                    abs(measured_bow) < max(2.5, .38 * abs(expected_bow))):
                continue
        coverage = float(np.count_nonzero(found) / np.count_nonzero(visible))
        traces.append((float(np.sum(score[rows[found], best[found]])), points, coverage, polarity))
    if not traces:
        return None
    _, points, coverage, polarity = max(traces, key=lambda item: item[0])
    return {"image": points.tolist(), "coverage": coverage, "polarity": polarity}


def _lanes_continue_past_key(gray, usable, court_to_image):
    # If both lane stripes run straight through a proposed end, that end
    # may be a stripe from another sport painted across the key.
    for corners, direction in ((LANE_CORNERS[:2], -1), (LANE_CORNERS[2:], 1)):
        extension = np.array([[.14], [.48]]) * LANE_DEPTH * direction
        if all(_trace(gray, usable, transform(court_to_image, corner + extension),
                      radius=4, min_coverage=.74, min_span=26) is not None for corner in corners):
            return True
    return False


def _straight_layout_has_direction(gray, usable, court_to_image, fit, passing_checks):
    # With no readable arc, the long baseline and both sidelines
    # distinguish the end of the court from another rectangle on the floor.
    if not {"left_sideline", "right_sideline"} <= set(passing_checks):
        return False
    if len({observation["polarity"] for observation in fit.values()}) > 1:
        return False
    return all(_trace(gray, usable, transform(court_to_image, GUIDES[name]),
                      radius=8, min_coverage=.7, min_span=55) is not None
               for name in ("baseline_left", "baseline_right"))


def _measure_candidate(gray, usable, candidate):
    score, _, court_to_image = candidate
    seed = np.linalg.inv(court_to_image)
    projected = projected_segments(seed, (*FIT_LINES, "free_throw_arc", *CHECK_MARKINGS))
    # A visible baseline at the key is important even if the ends are cropped.
    projected["baseline"] = transform(court_to_image, _between(*LANE_CORNERS[:2], 2))
    straight = {}
    for name in FIT_LINES:
        observation = _trace(gray, usable, projected[name], radius=6, min_coverage=.52, min_span=30)
        if observation is None:
            return None
        straight[name] = {**observation, "role": "fit"}

    size = gray.shape[::-1]
    baseline_fit, loss = refine_homography(seed, straight, size)
    if _lanes_continue_past_key(gray, usable, np.linalg.inv(baseline_fit)):
        return None
    projected = projected_segments(baseline_fit, ("free_throw_arc",))
    arc = _trace(gray, usable, projected["free_throw_arc"], radius=13, min_coverage=.62,
                 min_span=42, curved=True)
    refinements = [(baseline_fit, straight, loss)]
    if arc is not None:
        with_arc = {**straight, "free_throw_arc": {**arc, "role": "fit"}}
        try:
            with_arc_fit, with_arc_loss = refine_homography(baseline_fit, with_arc, size)
            refinements.insert(0, (with_arc_fit, with_arc, with_arc_loss))
        except (ValueError, np.linalg.LinAlgError, cv2.error):
            pass

    for matrix, fit, loss in refinements:
        fit_errors = line_errors(matrix, fit)
        if any(error["p90_px"] > (ARC_FIT_LIMIT if name == "free_throw_arc" else FIT_LIMIT)
               for name, error in fit_errors.items()):
            continue
        checks = {}
        for name, polyline in projected_segments(matrix, CHECK_MARKINGS).items():
            observation = _trace(gray, usable, polyline, radius=18, min_coverage=.55, min_span=70,
                                 curved=name == "outer_arc")
            if observation is not None:
                checks[name] = {**observation, "role": "check"}
        errors = line_errors(matrix, checks)
        passing = [name for name in checks if errors[name]["p90_px"] <= CHECK_LIMIT]
        if not passing:
            continue
        if ("free_throw_arc" not in fit and "outer_arc" not in passing
                and not _straight_layout_has_direction(gray, usable, np.linalg.inv(matrix), fit, passing)):
            continue
        strongest = max(passing, key=lambda name: checks[name]["coverage"] - errors[name]["p90_px"] / 20)
        strength = score + .25 * ("free_throw_arc" in fit)
        strength += .3 * checks[strongest]["coverage"] - .035 * errors[strongest]["p90_px"]
        observations = {**fit, **{name: checks[name] for name in passing}}
        return strength, matrix, observations, strongest, loss
    return None


def calibrate(reference, person_box=None, hoop_box=None):
    """Fit and independently check a court mapping without a camera profile."""
    gray, usable, to_work = _working_image(reference, person_box)
    hoop = None if hoop_box is None else transform(to_work, np.asarray(hoop_box).reshape(2, 2)).mean(axis=0)
    candidates, line_count, layout_count = _rank_candidates(gray, usable, hoop)
    scale = float(to_work[0, 0])
    report = {
        "status": "detection_failed", "method": "automatic_court_geometry",
        "line_candidates": line_count, "layout_candidates": layout_count,
        "hoop_detected_in_reference": hoop is not None,
        "fit_threshold_image_px": FIT_LIMIT / scale,
        "arc_fit_threshold_image_px": ARC_FIT_LIMIT / scale,
        "check_threshold_image_px": CHECK_LIMIT / scale,
        "independent_validation": None,
    }
    accepted = []
    for candidate in candidates:
        try:
            result = _measure_candidate(gray, usable, candidate)
            if result is not None:
                accepted.append(result)
        except (ValueError, np.linalg.LinAlgError, cv2.error):
            continue
    if not accepted:
        report["reason"] = ("No supported four-line court layout" if not candidates else
                            "No court layout passed the fit and independent marking checks")
        return report, {}

    accepted.sort(key=lambda item: item[0], reverse=True)
    strength, matrix, observations, check, loss = accepted[0]
    best_probes = transform(np.linalg.inv(matrix), PROBE_POINTS)
    for alternative_strength, alternative, *_ in accepted[1:]:
        if alternative_strength < strength - .13:
            break
        other_probes = transform(np.linalg.inv(alternative), PROBE_POINTS)
        if np.median(np.linalg.norm(best_probes - other_probes, axis=1)) > 18:
            report.update(status="ambiguous_layout", reason="Multiple distinct court layouts passed validation")
            return report, {}

    to_image = np.linalg.inv(to_work)
    matrix = matrix @ to_work
    observations = {name: {**observation, "image": transform(to_image, observation["image"]).tolist()}
                    for name, observation in observations.items()}
    errors = line_errors(matrix, observations)
    report.update(status="court_check_passed", candidate_image_to_court=matrix.tolist(),
                  fit_features=[name for name in observations if observations[name]["role"] == "fit"],
                  fit_loss=loss, refined=errors, independent_validation={
                      "feature": check, "passed": True, "threshold_image_px": CHECK_LIMIT / scale,
                      "points_image": observations[check]["image"], "refined": errors[check],
                  })
    return report, observations
