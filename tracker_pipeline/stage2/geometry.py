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


def transform(H, points):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    homogeneous = np.column_stack((points, np.ones(len(points)))) @ H.T
    if np.any(np.abs(homogeneous[:, 2]) < 1e-9):
        raise ValueError("A point projects to the homography horizon")
    result = homogeneous[:, :2] / homogeneous[:, 2, None]
    if not np.isfinite(result).all():
        raise ValueError("A point projects to a nonfinite location")
    return result
