"""Stage 1 single-person, single-ball tracking from cached detections.

All bounding boxes use original image xyxy coordinates. Ball predictions are
diagnostic only; absent or rejected detections keep bbox=None.
"""
from collections import deque
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

BALL_KEYS = ("primary_balls", "fallback_balls", "roi_balls")
HOOP_SMOOTH_SECONDS = 5 / 30
HOOP_MAX_MISSING_SECONDS = 5 / 30
HOOP_MAX_DISTANCE = 60.0
BALL_DUPLICATE_IOU = 0.50
BALL_DUPLICATE_NORMALIZED_DISTANCE = 0.40
BALL_DUPLICATE_SIZE_SIMILARITY = 0.60
BALL_MAX_MISSING_SECONDS = 10 / 30
BALL_MEASUREMENT_STD = 0.003
BALL_ACCEL_NOISE = 1.0
BALL_INITIAL_VELOCITY_STD = 0.8
BALL_GATE_D2 = 11.83


def bbox_center(bbox):
    x1, y1, x2, y2 = bbox

    return np.array([
        (x1 + x2) / 2,
        (y1 + y2) / 2
    ])


def bbox_area(bbox):
    x1, y1, x2, y2 = bbox

    width = max(0.0, x2 - x1)
    height = max(0.0, y2 - y1)

    return width * height


def bbox_iou(bbox_a, bbox_b):
    ax1, ay1, ax2, ay2 = bbox_a
    bx1, by1, bx2, by2 = bbox_b

    intersection_width = max(
        0.0,
        min(ax2, bx2) - max(ax1, bx1)
    )

    intersection_height = max(
        0.0,
        min(ay2, by2) - max(ay1, by1)
    )

    intersection = (
        intersection_width * intersection_height
    )

    union = (
        bbox_area(bbox_a)
        + bbox_area(bbox_b)
        - intersection
    )

    return intersection / union if union > 0 else 0.0


def bbox_center_distance(bbox_a, bbox_b):
    return float(
        np.linalg.norm(
            bbox_center(bbox_a)
            - bbox_center(bbox_b)
        )
    )


def bbox_scale(bbox):
    return float(np.sqrt(bbox_area(bbox)))


def bbox_normalized_center_distance(bbox_a, bbox_b):
    scale_a = bbox_scale(bbox_a)
    scale_b = bbox_scale(bbox_b)

    if min(scale_a, scale_b) <= 0:
        return float("inf")

    return bbox_center_distance(bbox_a, bbox_b) / (
        (scale_a + scale_b) / 2
    )


def bbox_size_similarity(bbox_a, bbox_b):
    scale_a = bbox_scale(bbox_a)
    scale_b = bbox_scale(bbox_b)

    if min(scale_a, scale_b) <= 0:
        return 0.0

    return min(scale_a, scale_b) / max(scale_a, scale_b)


def select_person(persons):
    if not persons:
        return None

    return max(
        persons,
        key=lambda detection: detection["confidence"]
    )


def localize_hoops(
    frames,
    smooth_seconds=HOOP_SMOOTH_SECONDS,
    max_missing_seconds=HOOP_MAX_MISSING_SECONDS,
    max_distance=HOOP_MAX_DISTANCE
):
    if smooth_seconds <= 0 or max_missing_seconds < 0:
        raise ValueError("Invalid hoop time thresholds")

    history = deque()
    last_bbox = None
    last_timestamp = None
    previous_timestamp = None
    results = []

    for frame in frames:
        timestamp = float(frame["timestamp"])

        if not np.isfinite(timestamp) or (
            previous_timestamp is not None
            and timestamp < previous_timestamp
        ):
            raise ValueError("Frame timestamps must be finite and non-decreasing")

        previous_timestamp = timestamp

        # Keep observations in the trailing interval (t - window, t].
        while history and timestamp - history[0][0] >= smooth_seconds:
            history.popleft()

        # Expire a stale track before associating a new observation.
        if (
            last_timestamp is not None
            and timestamp - last_timestamp > max_missing_seconds + 1e-9
        ):
            history.clear()
            last_bbox = None
            last_timestamp = None

        candidates = frame["hoops"]
        selected = None

        if candidates:
            if last_bbox is None:
                selected = max(
                    candidates,
                    key=lambda d: d["confidence"]
                )
            else:
                nearest = min(
                    candidates,
                    key=lambda d: bbox_center_distance(
                        d["bbox"], last_bbox
                    )
                )

                if bbox_center_distance(
                    nearest["bbox"], last_bbox
                ) <= max_distance:
                    selected = nearest

        if selected is not None:
            history.append((timestamp, selected["bbox"]))

            last_bbox = np.median(
                [bbox for _, bbox in history],
                axis=0
            ).tolist()

            last_timestamp = timestamp

            results.append({
                "bbox": last_bbox.copy(),
                "raw_bbox": selected["bbox"].copy(),
                "confidence": selected["confidence"],
                "status": "smoothed"
            })

        elif last_bbox is not None:
            results.append({
                "bbox": last_bbox.copy(),
                "raw_bbox": None,
                "confidence": None,
                "status": "fallback"
            })

        else:
            results.append({
                "bbox": None,
                "raw_bbox": None,
                "confidence": None,
                "status": "missing"
            })

    return results


def combine_ball_candidates(frame):
    return [
        detection.copy()
        for key in BALL_KEYS
        for detection in frame[key]
    ]


def is_duplicate(
    bbox_a,
    bbox_b,
    iou_threshold=BALL_DUPLICATE_IOU,
    normalized_distance_threshold=BALL_DUPLICATE_NORMALIZED_DISTANCE,
    size_similarity_threshold=BALL_DUPLICATE_SIZE_SIMILARITY
):
    if bbox_iou(bbox_a, bbox_b) >= iou_threshold:
        return True

    return (
        bbox_normalized_center_distance(bbox_a, bbox_b)
        <= normalized_distance_threshold
        and bbox_size_similarity(bbox_a, bbox_b)
        >= size_similarity_threshold
    )


def merge_ball_candidates(
    candidates,
    iou_threshold=BALL_DUPLICATE_IOU,
    normalized_distance_threshold=BALL_DUPLICATE_NORMALIZED_DISTANCE,
    size_similarity_threshold=BALL_DUPLICATE_SIZE_SIMILARITY
):
    clusters = []

    for candidate in candidates:
        matched_cluster = None

        for cluster in clusters:
            if all(
                is_duplicate(
                    candidate["bbox"],
                    member["bbox"],
                    iou_threshold=iou_threshold,
                    normalized_distance_threshold=normalized_distance_threshold,
                    size_similarity_threshold=size_similarity_threshold
                )
                for member in cluster
            ):
                matched_cluster = cluster
                break

        if matched_cluster is None:
            clusters.append([candidate])
        else:
            matched_cluster.append(candidate)

    merged = []

    for cluster in clusters:
        bbox = np.median(
            [member["bbox"] for member in cluster],
            axis=0
        ).tolist()

        sources = sorted({
            member["source"]
            for member in cluster
        })

        merged.append({
            "bbox": bbox,
            "sources": sources,
            "source_count": len(sources),
            "detection_count": len(cluster),
            "members": cluster
        })

    return merged


def initialize_ball(candidates, person):
    return min(
        candidates,
        key=lambda c: (
            -c["source_count"],
            bbox_center_distance(c["bbox"], person["bbox"])
            if person is not None else 0.0
        )
    )


def ball_record(frame, selected, status, predicted_center=None,
                association_error=None, mahalanobis_sq=None):
    return {
        "frame_id": frame["frame_id"],
        "timestamp": frame["timestamp"],
        "bbox": selected["bbox"].copy() if selected is not None else None,
        "status": status,
        "sources": selected["sources"].copy() if selected is not None else [],
        "source_count": selected["source_count"] if selected is not None else 0,
        "predicted_center": predicted_center,
        "association_error": association_error,
        "mahalanobis_sq": mahalanobis_sq
    }


def validate_tracking_inputs(frames, candidates, persons):
    if not (len(frames) == len(candidates) == len(persons)):
        raise ValueError("Tracking inputs must have equal lengths")
    times = np.array([f["timestamp"] for f in frames], dtype=float)
    if not np.all(np.isfinite(times)) or np.any(np.diff(times) < 0):
        raise ValueError("Frame timestamps must be finite and non-decreasing")


def kalman_motion_matrices(dt, accel_noise):
    I2 = np.eye(2)

    F = np.block([
        [I2, dt * I2],
        [np.zeros((2, 2)), I2]
    ])

    # Continuous white acceleration model.
    # Covariance grows with elapsed time.
    Q = accel_noise**2 * np.block([
        [(dt**3 / 3) * I2, (dt**2 / 2) * I2],
        [(dt**2 / 2) * I2, dt * I2]
    ])

    return F, Q


def track_ball_kalman(
    frames,
    candidates,
    persons,
    image_scale,
    measurement_std=BALL_MEASUREMENT_STD,
    accel_noise=BALL_ACCEL_NOISE,
    initial_velocity_std=BALL_INITIAL_VELOCITY_STD,
    gate_d2=BALL_GATE_D2,
    max_missing_seconds=BALL_MAX_MISSING_SECONDS
):
    validate_tracking_inputs(frames, candidates, persons)

    if min(
        image_scale,
        measurement_std,
        initial_velocity_std,
        gate_d2
    ) <= 0:
        raise ValueError("Invalid Kalman configuration")

    if min(
        accel_noise,
        max_missing_seconds
    ) < 0:
        raise ValueError("Invalid Kalman configuration")

    H = np.eye(2, 4)
    R = measurement_std**2 * np.eye(2)
    I = np.eye(4)

    x = P = None
    state_time = last_observed_time = None

    results = []

    for frame, options, person in zip(
        frames, candidates, persons
    ):
        t = float(frame["timestamp"])

        # Expire the track before association, even if
        # a new detection exists.
        if (
            last_observed_time is not None
            and t - last_observed_time
            > max_missing_seconds + 1e-9
        ):
            x = P = None
            state_time = last_observed_time = None

        selected = None
        predicted_center = None
        error = d2_selected = None

        if x is None:

            if options:
                selected = initialize_ball(
                    options, person
                )

                z = (
                    bbox_center(selected["bbox"])
                    / image_scale
                )

                x = np.r_[z, [0.0, 0.0]]

                P = np.diag(
                    [measurement_std**2] * 2
                    + [initial_velocity_std**2] * 2
                )

                state_time = last_observed_time = t
                status = "initialized"

            else:
                status = "missing"

        else:

            # Predict on every frame, including frames
            # with no detections.
            dt = t - state_time

            F, Q = kalman_motion_matrices(
                dt, accel_noise
            )

            x = F @ x
            P = F @ P @ F.T + Q
            state_time = t

            predicted = H @ x

            predicted_center = (
                predicted * image_scale
            ).tolist()

            S = H @ P @ H.T + R

            plausible = []

            for c in options:

                innovation = (
                    bbox_center(c["bbox"]) / image_scale
                    - predicted
                )

                d2 = float(
                    innovation
                    @ np.linalg.solve(S, innovation)
                )

                # Mahalanobis gating
                if d2 <= gate_d2:

                    # Prefer multi-pass support among gated candidates.
                    score = -c["source_count"]

                    plausible.append(
                        (score, d2, c, innovation)
                    )

            if plausible:

                # Source-first mode:
                # 1. Highest source count
                # 2. Lowest Mahalanobis distance
                _, d2_selected, selected, innovation = min(
                    plausible,
                    key=lambda item: (item[0], item[1])
                )

                error = float(
                    np.linalg.norm(innovation)
                    * image_scale
                )

                # Measurement update
                K = np.linalg.solve(S, H @ P).T

                x = x + K @ innovation

                # Joseph form keeps the covariance
                # numerically stable.
                A = I - K @ H

                P = (
                    A @ P @ A.T
                    + K @ R @ K.T
                )

                last_observed_time = t
                status = "tracked"

            else:
                status = (
                    "rejected" if options else "missing"
                )

        # Predictions are diagnostic only.
        # Bbox always comes from a detection.
        results.append(
            ball_record(
                frame,
                selected,
                status,
                predicted_center,
                error,
                d2_selected
            )
        )

    return results


class ObjectTracker:
    """Track one shooter, hoop and basketball from an ObjectDetector cache."""

    def __init__(
        self,
        hoop_smooth_seconds=HOOP_SMOOTH_SECONDS,
        hoop_max_missing_seconds=HOOP_MAX_MISSING_SECONDS,
        hoop_max_distance=HOOP_MAX_DISTANCE,
        ball_duplicate_iou=BALL_DUPLICATE_IOU,
        ball_duplicate_normalized_distance=BALL_DUPLICATE_NORMALIZED_DISTANCE,
        ball_duplicate_size_similarity=BALL_DUPLICATE_SIZE_SIMILARITY,
        ball_measurement_std=BALL_MEASUREMENT_STD,
        ball_accel_noise=BALL_ACCEL_NOISE,
        ball_initial_velocity_std=BALL_INITIAL_VELOCITY_STD,
        ball_gate_d2=BALL_GATE_D2,
        ball_max_missing_seconds=BALL_MAX_MISSING_SECONDS,
    ):
        self.configuration = {
            "hoop_smooth_seconds": hoop_smooth_seconds,
            "hoop_max_missing_seconds": hoop_max_missing_seconds,
            "hoop_max_distance": hoop_max_distance,
            "ball_duplicate_iou": ball_duplicate_iou,
            "ball_duplicate_normalized_distance": ball_duplicate_normalized_distance,
            "ball_duplicate_size_similarity": ball_duplicate_size_similarity,
            "ball_measurement_std": ball_measurement_std,
            "ball_accel_noise": ball_accel_noise,
            "ball_initial_velocity_std": ball_initial_velocity_std,
            "ball_gate_d2": ball_gate_d2,
            "ball_max_missing_seconds": ball_max_missing_seconds,
            "ball_association": "source_first_kalman",
            "ball_coordinate_normalization": "image_diagonal",
        }

    def process_detections(self, payload):
        """Return tracked records in the same order and timestamps as the cache."""
        cfg = self.configuration
        metadata = payload["metadata"]
        frames = payload["frames"]
        if not frames:
            raise ValueError("No frames in detection cache")
        width, height = float(metadata["width"]), float(metadata["height"])
        if not np.isfinite([width, height]).all() or min(width, height) <= 0:
            raise ValueError("Invalid source image dimensions")

        image_scale = float(np.hypot(width, height))
        persons = [select_person(frame["persons"]) for frame in frames]
        hoops = localize_hoops(
            frames,
            smooth_seconds=cfg["hoop_smooth_seconds"],
            max_missing_seconds=cfg["hoop_max_missing_seconds"],
            max_distance=cfg["hoop_max_distance"],
        )
        candidates = [
            merge_ball_candidates(
                combine_ball_candidates(frame),
                iou_threshold=cfg["ball_duplicate_iou"],
                normalized_distance_threshold=cfg["ball_duplicate_normalized_distance"],
                size_similarity_threshold=cfg["ball_duplicate_size_similarity"],
            )
            for frame in frames
        ]
        balls = track_ball_kalman(
            frames, candidates, persons,
            image_scale=image_scale,
            measurement_std=cfg["ball_measurement_std"],
            accel_noise=cfg["ball_accel_noise"],
            initial_velocity_std=cfg["ball_initial_velocity_std"],
            gate_d2=cfg["ball_gate_d2"],
            max_missing_seconds=cfg["ball_max_missing_seconds"],
        )

        return {
            "metadata": deepcopy(metadata),
            "start_time": payload["start_time"],
            "end_time": payload["end_time"],
            "detection_configuration": deepcopy(payload["configuration"]),
            "configuration": dict(cfg),
            "frames": [
                {
                    "frame_id": frame["frame_id"],
                    "timestamp": frame["timestamp"],
                    "person": deepcopy(person),
                    "hoop": hoop,
                    "ball": ball,
                }
                for frame, person, hoop, ball in zip(frames, persons, hoops, balls)
            ],
        }

    @staticmethod
    def save_cache(payload, output_path):
        """Save tracking output without serializing decoded images."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, allow_nan=False)
        return output_path

    @staticmethod
    def load_cache(path):
        with Path(path).open(encoding="utf-8") as f:
            return json.load(f)
