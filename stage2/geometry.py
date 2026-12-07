"""Shared Stage 1 loading and planar projection geometry."""

import json
from pathlib import Path

import cv2
import numpy as np

def load_handoff(handoff):
    handoff = Path(handoff)
    with (handoff / "stage1_manifest.json").open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    if manifest.get("schema_version") != "1.0":
        raise ValueError("Expected Stage 1 manifest schema 1.0")
    width, height = manifest["metadata"]["width"], manifest["metadata"]["height"]
    reference_path = handoff / manifest["reference_frame"]["path"]
    image = cv2.imread(str(reference_path))
    if image is None or image.shape[:2] != (height, width):
        raise ValueError(f"Reference image missing or wrong size: {reference_path}")
    return manifest, image


def mark(image, xy, label, color):
    x, y = [int(round(float(value))) for value in xy]
    cv2.circle(image, (x, y), 7, color, -1, cv2.LINE_AA)
    cv2.putText(image, str(label), (x + 10, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


def transform(H, points):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    homogeneous = np.column_stack((points, np.ones(len(points)))) @ H.T
    if np.any(np.abs(homogeneous[:, 2]) < 1e-9):
        raise ValueError("A point projects to the homography horizon")
    result = homogeneous[:, :2] / homogeneous[:, 2, None]
    if not np.isfinite(result).all():
        raise ValueError("A point projects to a nonfinite location")
    return result


def estimate(fit, check, max_check_error=20):
    source = np.asarray([pair[0] for pair in fit])
    target = np.asarray([pair[1] for pair in fit])
    for label, points in (("image", source), ("plane", target)):
        if np.linalg.matrix_rank(points - points.mean(axis=0), tol=1e-6) != 2:
            raise ValueError(f"{label} fit points are collinear")
    H, _ = cv2.findHomography(source, target, method=0)
    if H is None or not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-12:
        raise ValueError("Could not estimate a nonsingular homography")
    fit_error = np.linalg.norm(transform(H, source) - target, axis=1)
    check_error = np.linalg.norm(
        transform(H, [pair[0] for pair in check]) - [pair[1] for pair in check], axis=1
    )
    if max_check_error is not None and max(check_error) > max_check_error:
        raise ValueError(f"Check-point error {max(check_error):.1f} exceeds "
                         f"{max_check_error:g} relative pixels; revise annotations")
    return H, fit_error, check_error

