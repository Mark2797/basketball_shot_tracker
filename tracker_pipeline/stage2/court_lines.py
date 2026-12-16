import hashlib
import json
from pathlib import Path
import cv2
import numpy as np

from .line_geometry import SEGMENTS, projected_segments
DEFAULT_MAX_PX = 15.0
FIT_COLOR = (65, 190, 65)
CHECK_COLOR = (255, 170, 20)
MODEL_COLOR = (40, 210, 250)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def reference_hash(handoff, manifest):
    path = Path(handoff) / manifest["reference_frame"]["path"]
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not save {path}")


def evidence_image(reference, homography, observations, title):
    canvas = reference.copy()
    curves = {} if homography is None else projected_segments(homography, SEGMENTS)
    for points in curves.values():
        xy = np.rint(np.clip(points, -2**27, 2**27)).astype(np.int32)
        cv2.polylines(canvas, [xy], False, MODEL_COLOR, 2, cv2.LINE_AA)
    for name, observation in observations.items():
        color = CHECK_COLOR if observation["role"] == "check" else FIT_COLOR
        points = np.rint(observation["image"]).astype(int)
        for x, y in points:
            cv2.circle(canvas, (x, y), 5, color, -1, cv2.LINE_AA)
        x, y = points[len(points) // 2]
        cv2.putText(canvas, name, (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2)
    cv2.rectangle(canvas, (0, 0), (min(canvas.shape[1], 1050), 38), (30, 30, 30), -1)
    cv2.putText(canvas, title, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, .63, (245, 245, 245), 1)
    return canvas
