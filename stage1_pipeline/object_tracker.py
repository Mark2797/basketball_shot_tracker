"""Phase 3: select and track objects from cached Stage 1 detections.

Assumes one shooter, one physical basketball, and a nominally fixed camera.
Person selection is frame-local; hoop localization uses a trailing median;
ball association uses scale-aware duplicate merging and a constant-velocity
Kalman filter with timestamp-dependent prediction and source-first ranking.

All exported bounding boxes use original-image xyxy pixels. The Kalman
state uses image-diagonal-normalized coordinates internally. Predicted
centers are diagnostic only: missing or rejected ball observations keep
bbox=None. This module does not identify shots or classify their outcomes.
"""
from collections import deque
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

# Candidate lists are ordered by inference pass, not cross-model confidence.
BALL_KEYS = ("primary_balls", "fallback_balls", "roi_balls")
# Hoop timing defaults are expressed in seconds (about five frames at
# 30 FPS). Scale the association gate by the source image diagonal.
HOOP_SMOOTH_SECONDS = 5 / 30
HOOP_MAX_MISSING_SECONDS = 5 / 30
HOOP_REFERENCE_DIAGONAL = float(np.hypot(1920, 1080))
HOOP_MAX_DISTANCE = 60.0  # Reference-FHD pixels; retained for legacy callers.
HOOP_MAX_NORMALIZED_DISTANCE = HOOP_MAX_DISTANCE / HOOP_REFERENCE_DIAGONAL
# Dimensionless thresholds for within-frame duplicate consolidation.
BALL_DUPLICATE_IOU = 0.50
BALL_DUPLICATE_NORMALIZED_DISTANCE = 0.40
BALL_DUPLICATE_SIZE_SIMILARITY = 0.60
# Ball timing and normalized Kalman noise parameters. The timeout is
# about ten frames at 30 FPS; gate_d2 is a squared innovation distance.
BALL_MAX_MISSING_SECONDS = 10 / 30
BALL_MEASUREMENT_STD = 0.003
BALL_ACCEL_NOISE = 1.0
BALL_INITIAL_VELOCITY_STD = 0.8
BALL_GATE_D2 = 11.83


def bbox_center(bbox):
    """Return the xyxy box center as a two-element NumPy array in pixels."""
    x1, y1, x2, y2 = bbox

    return np.array([
        (x1 + x2) / 2,
        (y1 + y2) / 2
    ])


def bbox_area(bbox):
    """Return box area in square pixels, clamping negative dimensions to zero."""
    x1, y1, x2, y2 = bbox

    width = max(0.0, x2 - x1)
    height = max(0.0, y2 - y1)

    return width * height


def bbox_iou(bbox_a, bbox_b):
    """Return intersection-over-union in [0, 1], or zero for a zero-area union."""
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
    """Return the Euclidean distance between box centers in pixels."""
    return float(
        np.linalg.norm(
            bbox_center(bbox_a)
            - bbox_center(bbox_b)
        )
    )


def bbox_scale(bbox):
    """Return sqrt(box area), a characteristic box length in pixels."""
    return float(np.sqrt(bbox_area(bbox)))


def bbox_normalized_center_distance(bbox_a, bbox_b):
    """Return center distance divided by the mean of the two box scales.

    This dimensionless measure adapts to apparent ball size, rather than
    using a fixed pixel threshold. Degenerate boxes return infinity.
    """
    scale_a = bbox_scale(bbox_a)
    scale_b = bbox_scale(bbox_b)

    if min(scale_a, scale_b) <= 0:
        return float("inf")

    return bbox_center_distance(bbox_a, bbox_b) / (
        (scale_a + scale_b) / 2
    )


def bbox_size_similarity(bbox_a, bbox_b):
    """Return the smaller box scale divided by the larger box scale.

    A value near one indicates similar apparent size. Degenerate boxes
    return zero.
    """
    scale_a = bbox_scale(bbox_a)
    scale_b = bbox_scale(bbox_b)

    if min(scale_a, scale_b) <= 0:
        return 0.0

    return min(scale_a, scale_b) / max(scale_a, scale_b)


def select_person(persons):
    """Select the highest-confidence person, or None when no candidate exists.

    The single-shooter assumption permits frame-local selection without
    identity tracking or interpolation.
    """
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
    """Associate and smooth one target hoop over ordered frames.

    Args:
        frames: Raw frame records with timestamps and hoop candidates.
        smooth_seconds (float): Trailing median window in seconds.
        max_missing_seconds (float): Maximum age of the last observation
            before resetting the association state.
        max_distance (float): Maximum center distance in pixels from the
            last smoothed box to a new candidate.

    Returns:
        list[dict]: One record per frame with bbox, raw_bbox, confidence,
            and status (smoothed, fallback, or missing). Confidence is the
            selected raw detector score, not a score of the smoothed box.
            Fallback boxes reuse the last estimate with no raw confidence.

    Reacquisition after expiration selects the highest-confidence candidate;
    there is no persistent identity guarantee when multiple hoops are visible.
    """
    if (not np.isfinite([smooth_seconds, max_missing_seconds, max_distance]).all()
            or smooth_seconds <= 0 or max_missing_seconds < 0 or max_distance < 0):
        raise ValueError("Invalid hoop association thresholds")

    # Store timestamped raw observations, not recursively smoothed boxes.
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
            # Initialize by confidence; afterwards prefer the spatially closest
            # hoop to avoid switching targets because of confidence fluctuations.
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

            # Coordinate-wise median reduces jitter from transient box changes.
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

        # Reuse the last smoothed box only while its observation is recent.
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
    """Collect shallow copies of all three ball candidate lists for one frame.

    Preserve source labels and candidate ordering for deterministic merging.
    """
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
    """Test whether two ball boxes plausibly describe the same detection.

    Accept if IoU reaches its threshold, or if both normalized center
    distance and size similarity meet their respective thresholds. These
    scale-aware criteria accommodate differences in detector box tightness.
    """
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
    """Merge spatially redundant ball candidates within one frame.

    Args:
        candidates: Raw detections with bbox and source fields.
        iou_threshold: Minimum IoU for the overlap criterion.
        normalized_distance_threshold: Maximum scale-relative center distance.
        size_similarity_threshold: Minimum ratio of smaller to larger scale.

    Returns:
        list[dict]: Greedy clusters summarized by coordinate-wise median
            bbox, sorted unique sources, source_count, detection_count,
            and original members.

    Each candidate must match every member of a cluster (complete-link
    criterion). The first compatible cluster is used, so grouping depends
    on input order; this is not global hierarchical clustering.
    """
    clusters = []

    for candidate in candidates:
        matched_cluster = None

        # Require all pairwise matches to avoid transitive chains merging
        # spatially distinct candidates through a bridging detection.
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

    # Use a coordinate-wise median rather than weighting by incomparable
    # confidence scores from the different detectors.
    for cluster in clusters:
        bbox = np.median(
            [member["bbox"] for member in cluster],
            axis=0
        ).tolist()

        # Count distinct inference passes, not raw boxes or independent models.
        # Full-frame and ROI YOLO11m share the same pretrained weights.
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
    """Choose a candidate for a new or expired track (nonempty input required).

    Prefer the highest source_count; break ties by proximity to the
    selected person when available. Without a person, tied candidates
    retain their input order. No hard proximity gate is applied.
    """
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
    """Build a JSON-compatible per-frame ball observation and diagnostics.

    A selected merged candidate supplies bbox and source support. Otherwise
    bbox is None and sources are empty. predicted_center is the prior
    prediction in pixels; association_error is the accepted innovation
    magnitude in pixels and mahalanobis_sq is the squared gating distance.
    Unavailable diagnostics remain None.
    """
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
    """Check equal input lengths and finite, non-decreasing frame timestamps.

    The caller is responsible for aligning candidate and person lists with
    frames. Raises ValueError for a length or timestamp violation.
    """
    if not (len(frames) == len(candidates) == len(persons)):
        raise ValueError("Tracking inputs must have equal lengths")
    times = np.array([f["timestamp"] for f in frames], dtype=float)
    if not np.all(np.isfinite(times)) or np.any(np.diff(times) < 0):
        raise ValueError("Frame timestamps must be finite and non-decreasing")


def kalman_motion_matrices(dt, accel_noise):
    """Return the 4x4 transition and process covariance matrices for dt seconds.

    State order is [x, y, vx, vy] in normalized image coordinates and
    normalized coordinates per second. F uses constant velocity; Q models
    continuous white acceleration with spectral density accel_noise**2.
    Using actual dt makes covariance growth sensitive to elapsed time.
    """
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
    """Associate one basketball using a timestamp-aware Kalman filter.

    Args:
        frames: Ordered raw frame records with frame_id and timestamp.
        candidates: Aligned per-frame lists of merged ball candidates.
        persons: Aligned selected person detections or None.
        image_scale (float): Source image diagonal in pixels.
        measurement_std (float): Normalized center measurement noise std.
        accel_noise (float): White acceleration noise amplitude; its square
            sets the continuous-time process noise spectral density.
        initial_velocity_std (float): Initial normalized velocity std.
        gate_d2 (float): Maximum squared Mahalanobis innovation distance.
        max_missing_seconds (float): Time since the last accepted observation
            beyond which the track is reset.

    Returns:
        list[dict]: One ball_record per input frame, with status initialized,
            tracked, rejected (candidates exist but none pass the gate), or
            missing (no candidates). Bboxes are merged observed boxes, not
            Kalman-smoothed or extrapolated boxes.

    The filter predicts every active frame, gates candidates by innovation
    uncertainty, and ranks gated candidates by source_count then distance.
    A missing observation does not update the measurement state. The
    constant-velocity model can be inaccurate at bounces or abrupt changes.
    """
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

    # Only the normalized center is observed; velocity is latent.
    # R describes isotropic center measurement uncertainty.
    H = np.eye(2, 4)
    R = measurement_std**2 * np.eye(2)
    I = np.eye(4)

    # x: normalized [x, y, vx, vy]; P: 4x4 state covariance.
    # Separate state time from observation time for prediction-only gaps.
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

                # Initialize velocity to zero with its own uncertainty; later
                # observations determine the motion.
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

            # Innovation covariance combines predicted position uncertainty and
            # measurement noise, allowing a time-dependent association gate.
            S = H @ P @ H.T + R

            plausible = []

            for c in options:

                innovation = (
                    bbox_center(c["bbox"]) / image_scale
                    - predicted
                )

                # Solve the linear system instead of explicitly inverting S.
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
                # No correction: retain the predicted state until a valid observation
                # arrives or the observation timeout expires.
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
    """Process an ObjectDetector cache without rerunning inference.

    Select one person per frame, localize the target hoop, merge duplicate
    ball candidates, and perform temporal ball association. Each invocation
    starts with fresh tracking state.
    """

    def __init__(
        self,
        hoop_smooth_seconds=HOOP_SMOOTH_SECONDS,
        hoop_max_missing_seconds=HOOP_MAX_MISSING_SECONDS,
        hoop_max_distance=None,
        ball_duplicate_iou=BALL_DUPLICATE_IOU,
        ball_duplicate_normalized_distance=BALL_DUPLICATE_NORMALIZED_DISTANCE,
        ball_duplicate_size_similarity=BALL_DUPLICATE_SIZE_SIMILARITY,
        ball_measurement_std=BALL_MEASUREMENT_STD,
        ball_accel_noise=BALL_ACCEL_NOISE,
        ball_initial_velocity_std=BALL_INITIAL_VELOCITY_STD,
        ball_gate_d2=BALL_GATE_D2,
        ball_max_missing_seconds=BALL_MAX_MISSING_SECONDS,
        *,
        hoop_max_normalized_distance=None,
    ):
        """Store configurable tracking thresholds and model parameters.

        Args:
            hoop_smooth_seconds: Trailing hoop median window in seconds.
            hoop_max_missing_seconds: Hoop observation timeout in seconds.
            hoop_max_distance: Optional legacy gate in reference-FHD pixels.
                Scales with source diagonal; not a fixed source-pixel gate.
            hoop_max_normalized_distance: Maximum center distance divided by
                the source diagonal. Defaults to 60 / hypot(1920, 1080).
                Specify at most one of the two gate parameters.
            ball_duplicate_iou: Minimum duplicate IoU.
            ball_duplicate_normalized_distance: Maximum scale-relative distance.
            ball_duplicate_size_similarity: Minimum ratio of box scales.
            ball_measurement_std: Normalized position measurement noise std.
            ball_accel_noise: Continuous white acceleration noise amplitude.
            ball_initial_velocity_std: Initial normalized velocity noise std.
            ball_gate_d2: Maximum squared Mahalanobis distance.
            ball_max_missing_seconds: Ball observation timeout in seconds.

        Values are stored for reproducibility; tracking routines perform their
        own applicable input checks when processing the cache.
        """
        if hoop_max_distance is not None and hoop_max_normalized_distance is not None:
            raise ValueError("Specify only one hoop distance parameter")
        if hoop_max_normalized_distance is None:
            reference_pixels = HOOP_MAX_DISTANCE if hoop_max_distance is None else float(hoop_max_distance)
            hoop_max_normalized_distance = reference_pixels / HOOP_REFERENCE_DIAGONAL
        else:
            hoop_max_normalized_distance = float(hoop_max_normalized_distance)
            reference_pixels = hoop_max_normalized_distance * HOOP_REFERENCE_DIAGONAL
        if not np.isfinite(hoop_max_normalized_distance) or hoop_max_normalized_distance < 0:
            raise ValueError("Invalid normalized hoop distance")
        self.configuration = {
            "hoop_smooth_seconds": hoop_smooth_seconds,
            "hoop_max_missing_seconds": hoop_max_missing_seconds,
            "hoop_max_distance": reference_pixels,  # Reference-FHD pixels.
            "hoop_max_normalized_distance": hoop_max_normalized_distance,
            "hoop_distance_reference_diagonal": HOOP_REFERENCE_DIAGONAL,
            "hoop_distance_normalization": "image_diagonal",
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
        """Convert a raw detection cache into frame-aligned tracked records.

        Args:
            payload (dict): ObjectDetector cache containing metadata (including
                width and height), configuration, interval, and ordered frames.

        Returns:
            dict: Source metadata and interval, original detection configuration,
                tracking configuration, and frame records containing frame_id,
                timestamp, selected person, hoop record, and ball record.

        Raises:
            ValueError: If frames are empty, image dimensions are invalid, or
                tracking input/configuration checks fail.

        Outputs retain the source frame order and timestamps for later shot
        identification and clip extraction.
        """
        cfg = self.configuration
        metadata = payload["metadata"]
        frames = payload["frames"]
        if not frames:
            raise ValueError("No frames in detection cache")
        width, height = float(metadata["width"]), float(metadata["height"])
        if not np.isfinite([width, height]).all() or min(width, height) <= 0:
            raise ValueError("Invalid source image dimensions")

        # Normalize by the image diagonal to keep the Kalman noise model
        # comparable across image resolutions at the same aspect ratio.
        image_scale = float(np.hypot(width, height))
        # Convert the dimensionless gate to this source's pixels.
        hoop_gate_pixels = cfg["hoop_max_normalized_distance"] * image_scale
        persons = [select_person(frame["persons"]) for frame in frames]
        hoops = localize_hoops(
            frames,
            smooth_seconds=cfg["hoop_smooth_seconds"],
            max_missing_seconds=cfg["hoop_max_missing_seconds"],
            max_distance=hoop_gate_pixels,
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

        # Preserve both configurations and source-frame identities for
        # reproducibility and subsequent event extraction.
        return {
            "metadata": deepcopy(metadata),
            "start_time": payload["start_time"],
            "end_time": payload["end_time"],
            "detection_configuration": deepcopy(payload["configuration"]),
            "configuration": {**cfg, "hoop_max_distance_pixels": hoop_gate_pixels},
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
        """Save the tracked payload as UTF-8 JSON and return the output Path.

        Parent directories are created as needed; non-finite floats are rejected.
        No decoded images are included in the tracking output.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, allow_nan=False)
        return output_path

    @staticmethod
    def load_cache(path):
        """Load a tracked JSON payload without rerunning tracking.

        This method deserializes the file without additional schema validation.
        """
        with Path(path).open(encoding="utf-8") as f:
            return json.load(f)
