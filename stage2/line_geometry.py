"""Fit a planar homography to named floor markings in original image pixels."""

import cv2
import numpy as np

from .custom_court import court_segments
from .geometry import transform

SEGMENTS = court_segments()
COURT_POINTS = np.vstack(list(SEGMENTS.values()))
HUBER_PX = 5.0


def offsets_to_polyline(points, polyline):
    """Vector from the nearest point on a finite polyline to each sample."""
    start = polyline[:-1]
    steps = np.diff(polyline, axis=0)
    length_squared = np.sum(steps ** 2, axis=1)
    if np.any(length_squared < 1e-12):
        raise ValueError("Projected segment collapsed")
    offsets = points[:, None, :] - start
    fraction = np.clip(np.sum(offsets * steps, axis=2) / length_squared, 0, 1)
    offsets -= fraction[..., None] * steps
    closest = np.argmin(np.sum(offsets ** 2, axis=2), axis=1)
    return offsets[np.arange(len(points)), closest]


def projected_segments(source_to_court, names):
    inverse = np.linalg.inv(source_to_court)
    depth = COURT_POINTS @ inverse[2, :2] + inverse[2, 2]
    if not (np.min(depth) > 0 or np.max(depth) < 0):
        raise ValueError("Projected court crosses the homography horizon")
    return {name: transform(inverse, SEGMENTS[name]) for name in names}


def line_errors(homography, observations):
    curves = projected_segments(homography, observations)
    result = {}
    for name, observation in observations.items():
        points = np.asarray(observation["image"], dtype=float)
        errors = np.linalg.norm(offsets_to_polyline(points, curves[name]), axis=1)
        result[name] = {"role": observation["role"], "samples": len(points),
                        "median_px": float(np.median(errors)),
                        "p90_px": float(np.percentile(errors, 90)),
                        "max_px": float(np.max(errors)), "errors_px": errors.tolist()}
    return result


def _resample(polyline, spacing):
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(polyline, axis=0), axis=1))]
    if distance[-1] < 2 * spacing:
        return np.empty((0, 2))
    ticks = np.linspace(0, distance[-1], max(3, int(distance[-1] / spacing) + 1))
    return np.column_stack([np.interp(ticks, distance, axis) for axis in polyline.T])


def suggest_samples(reference, source_to_court, radius=32):
    """Find dark paint center candidates near the seed, separately for each name."""
    curves = projected_segments(source_to_court, SEGMENTS)
    gray = cv2.GaussianBlur(cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    height, width = gray.shape
    offsets = np.arange(-radius, radius + 1, dtype=float)

    def intensity(points):
        x = np.clip(np.rint(points[..., 0]), 0, width - 1).astype(int)
        y = np.clip(np.rint(points[..., 1]), 0, height - 1).astype(int)
        return gray[y, x].astype(float)

    proposals = {}
    for name, curve in curves.items():
        # The drawing may extend outside the frame. Clip the resampling cost.
        length = np.linalg.norm(np.diff(curve, axis=0), axis=1).sum()
        points = _resample(curve, max(18, length / 120))
        if len(points) < 4:
            continue
        tangent = points[2:] - points[:-2]
        normals = tangent[:, ::-1] * [-1, 1]
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        search = points[1:-1, None, :] + offsets[None, :, None] * normals[:, None, :]
        inside = ((search[..., 0] >= 6) & (search[..., 0] < width - 6) &
                  (search[..., 1] >= 6) & (search[..., 1] < height - 6))
        center = intensity(search)
        normal = normals[:, None, :]
        # A paint stripe is darker than wood on both sides. Test two widths.
        contrast = np.maximum(*[
            np.minimum(intensity(search - side * normal), intensity(search + side * normal)) - center
            for side in (3, 6)
        ])
        score = np.where(inside, contrast - 0.24 * np.abs(offsets), -np.inf)
        best = np.argmax(score, axis=1)
        index = np.arange(len(search))
        found = inside[index, best] & (contrast[index, best] >= 8)
        if np.count_nonzero(found) >= 3:
            proposals[name] = search[index[found], best[found]].tolist()
    return proposals


def _matrix(parameters):
    return np.r_[parameters + np.array([1, 0, 0, 0, 1, 0, 0, 0]), 1].reshape(3, 3)


def _jacobian(residual, parameters):
    steps = np.eye(len(parameters)) * 1e-6
    return np.column_stack([(residual(parameters + step) - residual(parameters - step)) / 2e-6
                            for step in steps])


def _check_rank(jacobian):
    singular_values = np.linalg.svd(jacobian, compute_uv=False)
    if len(singular_values) < 8 or singular_values[-1] <= singular_values[0] * 1e-6:
        raise ValueError("Fit markings do not constrain all eight homography parameters")


def refine_homography(seed, observations, image_size, *, fit_curves=None):
    """Robust damped least squares. All input observations here are fit lines."""
    if any(observation["role"] != "fit" for observation in observations.values()):
        raise ValueError("Only fit markings may be passed to the optimizer")
    if len(observations) < 3:
        raise ValueError("Confirm at least three fit markings spread across the floor")
    samples = {name: np.asarray(observation["image"]) for name, observation in observations.items()}
    points = np.vstack(list(samples.values()))
    if cv2.contourArea(cv2.convexHull(points.astype(np.float32))) < 0.002 * np.prod(image_size):
        raise ValueError("Fit markings are clustered; confirm lines spread across the floor")

    scale = max(image_size)
    width, height = image_size
    normalize = np.array([[1 / scale, 0, -width / (2 * scale)],
                          [0, 1 / scale, -height / (2 * scale)], [0, 0, 1]])
    setup = normalize @ np.linalg.inv(seed)
    denormalize = np.linalg.inv(normalize)
    initial_curves = projected_segments(seed, observations)
    if fit_curves:
        if not fit_curves.keys() <= observations.keys():
            raise ValueError("A custom fit curve must have matching fit observations")
        initial_curves.update({name: transform(np.linalg.inv(seed), curve)
                               for name, curve in fit_curves.items()})
    probe = transform(setup, COURT_POINTS)

    def residual(parameters):
        correction = _matrix(parameters)
        depth = probe @ correction[2, :2] + correction[2, 2]
        if np.min(depth) <= 0.1 or np.linalg.det(correction) < 0.08:
            raise ValueError("Homography step flips or collapses the projected court")
        update = denormalize @ correction @ normalize
        groups = []
        for name, points in samples.items():
            vectors = offsets_to_polyline(points, transform(update, initial_curves[name]))
            distance = np.linalg.norm(vectors, axis=1)
            # Huber loss on the entire pixel displacement. Dividing by the
            # sample count makes each named marking equally influential.
            robust = np.ones(len(points))
            large = distance > HUBER_PX
            robust[large] = np.sqrt(2 * HUBER_PX * distance[large] - HUBER_PX ** 2) / distance[large]
            groups.append((vectors * robust[:, None] / np.sqrt(len(points))).ravel())
        return np.concatenate(groups)

    parameters = np.zeros(8)
    current = residual(parameters)
    cost = float(current @ current)
    initial_cost = cost
    damping = 1e-2
    for _ in range(65):
        jacobian = _jacobian(residual, parameters)
        normal = jacobian.T @ jacobian
        gradient = jacobian.T @ current
        penalty = np.diag(np.maximum(np.diag(normal), 1e-9))
        step = np.linalg.solve(normal + damping * penalty, -gradient)
        if np.linalg.norm(step) < 1e-9:
            break
        try:
            candidate = residual(parameters + step)
            new_cost = float(candidate @ candidate)
        except ValueError:
            new_cost = np.inf
        if new_cost < cost:
            parameters += step
            current = candidate
            if cost - new_cost < 1e-7:
                cost = new_cost
                break
            cost = new_cost
            damping = max(damping / 3, 1e-8)
        else:
            damping *= 5
            if damping > 1e7:
                break
    _check_rank(_jacobian(residual, parameters))
    refined = np.linalg.inv(denormalize @ _matrix(parameters) @ setup)
    projected_segments(refined, observations)
    return refined / np.linalg.norm(refined), {"initial_loss": initial_cost, "refined_loss": cost}
