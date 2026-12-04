#!/usr/bin/env python3
"""Independent Phase 4 action-model benchmark (no training).

Place in stage1/test/test_phase4_models/. Run with the project environment.
Use --help for paths/model selection. The cached timeline defines the sampling
and ROI protocol. The evaluation functions below are retained from the Phase 4
notebook to maintain comparability. Ground truth is only used for evaluation
and development threshold selection, never for generating raw predictions.
"""
import os
# Fail closed rather than weakening restricted checkpoint loading.
os.environ["ULTRALYTICS_SAFE_LOAD"] = "1"
os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"

import argparse
import csv
import gc
import hashlib
import json
import sys
import time
import traceback
from contextlib import closing
from datetime import datetime, time as datetime_time, timedelta
from pathlib import Path

import numpy as np

# Fixed development settings from the notebook (Cells 33–55).
GEOMETRY_DISTANCE_THRESHOLD = 0.030
GEOMETRY_MAX_GAP_SECONDS = 0.75
MAX_ACTION_GAP_SECONDS = 0.75
MAX_MERGED_SUPPORT_SECONDS = 6.0
ASSOCIATION_MARGIN = 0.50
GEOMETRY_PRE_SECONDS = 3.0
GEOMETRY_POST_SECONDS = 2.0
ACTION_PADDING_SECONDS = 0.50
MODEL_THRESHOLDS = np.arange(1, 96) / 100
RANDOM_SEEDS = list(range(20))

YOLO_FILES = {
    "ncku-v1": "shot_detection_v1.pt",
    "ncku-v2": "shot_detection_v2.pt",
    "nbaction": "nbaction.pt",
}
VIDEO_MODELS = ("mvit-v2-s", "videomae-large", "swin3d-t")
NEW_MODELS = tuple(YOLO_FILES) + VIDEO_MODELS
SOURCES = {
    "ncku-v1": "https://github.com/LittleFish-Coder/basketball-sports-ai/tree/master/model_pt",
    "ncku-v2": "https://github.com/LittleFish-Coder/basketball-sports-ai/tree/master/model_pt",
    "nbaction": "https://github.com/lin-simon/NBAction/blob/main/best.pt",
    "mvit-v2-s": "https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.video.mvit_v2_s.html",
    "videomae-large": "https://huggingface.co/MCG-NJU/videomae-large-finetuned-kinetics",
    "swin3d-t": "https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.video.swin3d_t.html",
}

# Retained notebook Cell 16.
def create_temporal_roi(
    sample,
    tracking_frames,
    padding_ratio=0.5,
    min_person_coverage=0.0
):
    """Create a fixed temporal ROI from observed person boxes.

    Use an in-frame square crop whenever possible. Otherwise,
    preserve the rectangular region and pad it into a square.
    """

    images = sample["images"]
    height, width = images.shape[1:3]

    boxes = []

    for frame_id, timestamp in zip(
        sample["frame_ids"],
        sample["timestamps"]
    ):
        tracked = tracking_frames[frame_id]

        if not np.isclose(
            tracked["timestamp"],
            timestamp,
            rtol=0,
            atol=1e-6
        ):
            raise ValueError(
                f"Timestamp mismatch at frame {frame_id}"
            )

        person = tracked["person"]

        if person is not None:
            boxes.append(person["bbox"])

    coverage = len(boxes) / len(images)

    result = {
        "images": None,
        "bbox": None,
        "person_coverage": coverage,
        "status": "insufficient_person_observations"
    }

    # Never generate an ROI without an observed person.
    if not boxes or coverage < min_person_coverage:
        return result

    boxes = np.asarray(boxes, dtype=float)

    person_height = np.median(
        boxes[:, 3] - boxes[:, 1]
    )

    padding = padding_ratio * person_height

    x1 = max(0, boxes[:, 0].min() - padding)
    y1 = max(0, boxes[:, 1].min() - padding)
    x2 = min(width, boxes[:, 2].max() + padding)
    y2 = min(height, boxes[:, 3].max() + padding)

    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2

    side = int(np.ceil(max(x2 - x1, y2 - y1)))

    if side <= 0:
        raise ValueError("Invalid ROI dimensions")

    if side <= min(width, height):
        # Preserve the original square-crop behavior.
        left = int(np.floor(center_x - side / 2))
        top = int(np.floor(center_y - side / 2))

        left = max(0, min(left, width - side))
        top = max(0, min(top, height - side))

        right = left + side
        bottom = top + side

        cropped = np.ascontiguousarray(
            images[:, top:bottom, left:right, :]
        )

    else:
        # Preserve the entire rectangular ROI.
        left = int(np.floor(x1))
        top = int(np.floor(y1))
        right = int(np.ceil(x2))
        bottom = int(np.ceil(y2))

        cropped = np.ascontiguousarray(
            images[:, top:bottom, left:right, :]
        )

        crop_height, crop_width = cropped.shape[1:3]
        square_side = max(crop_height, crop_width)

        vertical_padding = square_side - crop_height
        horizontal_padding = square_side - crop_width

        pad_top = vertical_padding // 2
        pad_bottom = vertical_padding - pad_top

        pad_left = horizontal_padding // 2
        pad_right = horizontal_padding - pad_left

        # Letterbox consistently across all temporal frames.
        cropped = np.pad(
            cropped,
            (
                (0, 0),
                (pad_top, pad_bottom),
                (pad_left, pad_right),
                (0, 0)
            ),
            mode="constant",
            constant_values=128
        )

    return {
        "images": cropped,
        "bbox": [left, top, right, bottom],
        "person_coverage": coverage,
        "status": "available"
    }

# Retained notebook Cell 20.
def iter_sampled_windows(video, windows):
    """Yield sampled windows using a bounded frame buffer."""

    required_ids = {
        frame_id
        for window in windows
        for frame_id in window["frame_ids"]
    }

    buffer = {}
    last_decoded_id = -1

    with closing(video.frames()) as decoder:
        for window in windows:
            frame_ids = window["frame_ids"]
            first_id = frame_ids[0]
            last_id = frame_ids[-1]

            # Discard frames no longer needed by future windows.
            for frame_id in list(buffer):
                if frame_id < first_id:
                    del buffer[frame_id]

            # Decode only forward until this window is ready.
            while last_decoded_id < last_id:
                sample = next(decoder, None)

                if sample is None:
                    raise ValueError(
                        "Video ended before all windows were sampled"
                    )

                frame_id = sample["frame_id"]
                last_decoded_id = frame_id

                if (
                    frame_id not in required_ids
                    or frame_id < first_id
                ):
                    continue

                expected_time = tracking_frames[
                    frame_id
                ]["timestamp"]

                if not np.isclose(
                    sample["timestamp"],
                    expected_time,
                    rtol=0,
                    atol=1e-6
                ):
                    raise ValueError(
                        f"Timestamp mismatch at frame {frame_id}"
                    )

                buffer[frame_id] = cv2.cvtColor(
                    sample["image"],
                    cv2.COLOR_BGR2RGB
                )

            if not all(
                frame_id in buffer
                for frame_id in frame_ids
            ):
                raise ValueError(
                    f"Missing frames for window "
                    f"{window['window_id']}"
                )

            yield {
                **window,
                "images": np.stack([
                    buffer[frame_id]
                    for frame_id in frame_ids
                ])
            }

# Retained notebook Cell 24.
def parse_annotation_time(value):
    """Convert Excel clock or duration values to elapsed seconds."""

    if isinstance(value, datetime_time):
        return (
            value.hour * 3600
            + value.minute * 60
            + value.second
            + value.microsecond / 1e6
        )

    if isinstance(value, timedelta):
        return value.total_seconds()

    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
    ):
        # Numeric annotations are expressed in seconds.
        return float(value)

    if isinstance(value, str):
        parts = value.strip().split(":")

        if len(parts) in (2, 3):
            return sum(
                float(part) * 60**i
                for i, part in enumerate(reversed(parts))
            )

    raise ValueError(
        f"Unsupported annotation time: {value!r}"
    )

# Retained notebook Cell 26.
def generate_action_events(
    times,
    scores,
    threshold,
    starts,
    ends
):
    """Group consecutive high-score windows into shot candidates.

    Missing observations and below-threshold windows separate
    candidate groups. Each candidate retains its full temporal
    support and highest-scoring representative timestamp.
    """

    positive = np.flatnonzero(
        np.isfinite(scores)
        & (scores >= threshold)
    )

    if not len(positive):
        return []

    groups = np.split(
        positive,
        np.flatnonzero(
            np.diff(positive) > 1
        ) + 1
    )

    events = []

    for group in groups:
        peak = group[
            np.argmax(scores[group])
        ]

        events.append({
            "event_id": len(events) + 1,

            "first_positive_time": float(
                times[group[0]]
            ),

            "last_positive_time": float(
                times[group[-1]]
            ),

            "peak_time": float(
                times[peak]
            ),

            "peak_score": float(
                scores[peak]
            ),

            "support_start_time": float(
                starts[group[0]]
            ),

            "support_end_time": float(
                ends[group[-1]]
            ),

            "num_windows": int(len(group))
        })

    return events

def evaluate_events(events, ground_truth):
    """Evaluate candidate events using one-to-one peak matching.

    Each annotated shot can be matched at most once.
    Additional predictions within an already matched interval
    are classified as duplicate false positives.
    """

    matched = set()
    evaluated = []

    for event in sorted(
        events,
        key=lambda e: e["peak_time"]
    ):
        result = dict(event)

        overlapping = [
            shot for shot in ground_truth
            if (
                shot["start_time"]
                <= event["peak_time"]
                <= shot["end_time"]
            )
        ]

        available = [
            shot for shot in overlapping
            if shot["shot_id"] not in matched
        ]

        if available:
            shot_id = available[0]["shot_id"]

            matched.add(shot_id)

            result.update(
                status="TP",
                matched_shot_id=shot_id,
                fp_type=None
            )

        else:
            result.update(
                status="FP",
                matched_shot_id=None,
                fp_type=(
                    "duplicate"
                    if overlapping
                    else "outside_ground_truth"
                )
            )

        evaluated.append(result)

    missed = [
        shot for shot in ground_truth
        if shot["shot_id"] not in matched
    ]

    tp = len(matched)
    fp = len(events) - tp
    fn = len(missed)

    precision = (
        tp / (tp + fp)
        if tp + fp else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0.0
    )

    f1 = (
        2 * tp / (2 * tp + fp + fn)
        if 2 * tp + fp + fn else 0.0
    )

    # F2 assigns greater importance to recall than precision.
    f2 = (
        5 * tp / (5 * tp + fp + 4 * fn)
        if 5 * tp + fp + 4 * fn else 0.0
    )

    return {
        "predicted_count": len(events),

        "ground_truth_count": len(ground_truth),

        "count_error": (
            len(events) - len(ground_truth)
        ),

        "tp": tp,
        "fp": fp,
        "fn": fn,

        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f2": f2,

        "duplicate_fp": sum(
            e["fp_type"] == "duplicate"
            for e in evaluated
        ),

        "outside_fp": sum(
            e["fp_type"] == "outside_ground_truth"
            for e in evaluated
        ),

        "events": evaluated,
        "missed_shots": missed
    }

# Retained notebook Cell 29.
def bbox_center(bbox):
    """Return the center of an xyxy bounding box."""

    x1, y1, x2, y2 = bbox

    return np.array([
        (x1 + x2) / 2,
        (y1 + y2) / 2
    ], dtype=float)

# Retained notebook Cell 34.
def evaluate_with_tolerance(
    events,
    ground_truth,
    tolerance_seconds=0.0
):
    """Evaluate events with a symmetric annotation tolerance."""

    expanded_ground_truth = [
        {
            **shot,

            "start_time": max(
                0.0,
                shot["start_time"] - tolerance_seconds
            ),

            "end_time": min(
                last_timestamp,
                shot["end_time"] + tolerance_seconds
            )
        }
        for shot in ground_truth
    ]

    # The existing greedy evaluator assumes that ground truth
    # intervals do not have ambiguous overlapping interiors.
    assert all(
        a["end_time"] < b["start_time"]
        for a, b in zip(
            expanded_ground_truth,
            expanded_ground_truth[1:]
        )
    )

    result = evaluate_events(
        events,
        expanded_ground_truth
    )

    result["tolerance_seconds"] = tolerance_seconds

    return result

# Retained notebook Cell 35.
def fuse_candidates(
    action_events,
    geometry_events,
    duration,
    association_margin=0.5,
    geometry_pre=3.0,
    geometry_post=2.0,
    action_padding=0.5
):
    """Associate action candidates with geometry anchors.

    Preserve every geometry event and every action candidate.
    Missing geometry evidence never causes action rejection.
    """

    fused = []

    # Initialize one candidate for each geometry event.
    for event in geometry_events:
        anchor = event["closest_timestamp"]

        fused.append({
            "source": "geometry_only",

            "peak_time": anchor,

            "geometry_event_id": event["event_id"],

            "closest_timestamp": anchor,

            "closest_frame_id": event["closest_frame_id"],

            "minimum_distance": event["minimum_distance"],

            "action_event_ids": [],

            "action_peak_times": [],

            "action_peak_score": None,

            "association_options": [],

            "clip_start_time": max(
                0.0,
                anchor - geometry_pre
            ),

            "clip_end_time": min(
                duration,
                anchor + geometry_post
            )
        })

    geometry_candidates = list(fused)

    # Associate each action event independently.
    for event in action_events:
        start = event["support_start_time"]
        end = event["support_end_time"]

        clip_start = max(
            0.0,
            start - action_padding
        )

        clip_end = min(
            duration,
            end + action_padding
        )

        matches = [
            candidate
            for candidate in geometry_candidates
            if (
                start - association_margin
                <= candidate["closest_timestamp"]
                <= end + association_margin
            )
        ]

        # Merge only when there is exactly one possible
        # geometry anchor.
        if len(matches) == 1:
            candidate = matches[0]

            candidate["source"] = "both"

            candidate["action_event_ids"].append(
                event["event_id"]
            )

            candidate["action_peak_times"].append(
                event["peak_time"]
            )

            previous_score = candidate["action_peak_score"]

            candidate["action_peak_score"] = (
                event["peak_score"]
                if previous_score is None
                else max(
                    previous_score,
                    event["peak_score"]
                )
            )

            # Preserve the complete temporal support
            # of all associated candidates.
            candidate["clip_start_time"] = min(
                candidate["clip_start_time"],
                clip_start
            )

            candidate["clip_end_time"] = max(
                candidate["clip_end_time"],
                clip_end
            )

        else:
            # Preserve unmatched or ambiguous action events.
            fused.append({
                "source": "action_only",

                "peak_time": event["peak_time"],

                "geometry_event_id": None,

                "closest_timestamp": None,

                "closest_frame_id": None,

                "minimum_distance": None,

                "action_event_ids": [
                    event["event_id"]
                ],

                "action_peak_times": [
                    event["peak_time"]
                ],

                "action_peak_score": event["peak_score"],

                "association_options": [
                    candidate["geometry_event_id"]
                    for candidate in matches
                ],

                "clip_start_time": clip_start,

                "clip_end_time": clip_end
            })

    fused.sort(
        key=lambda event: event["peak_time"]
    )

    for event_id, event in enumerate(fused, start=1):
        event["event_id"] = event_id

        event["clip_duration"] = (
            event["clip_end_time"]
            - event["clip_start_time"]
        )

        assert (
            0
            <= event["clip_start_time"]
            < event["clip_end_time"]
            <= duration
        )

    # Verify that no source candidate has disappeared.
    preserved_action_ids = sorted(
        action_id
        for event in fused
        for action_id in event["action_event_ids"]
    )

    expected_action_ids = sorted(
        event["event_id"]
        for event in action_events
    )

    assert preserved_action_ids == expected_action_ids

    preserved_geometry_ids = sorted(
        event["geometry_event_id"]
        for event in fused
        if event["geometry_event_id"] is not None
    )

    expected_geometry_ids = sorted(
        event["event_id"]
        for event in geometry_events
    )

    assert preserved_geometry_ids == expected_geometry_ids

    return fused

# Retained notebook Cell 36.
def evaluate_clip_coverage(events, ground_truth):
    """Measure how much of each annotated shot is covered.

    Use the best single candidate clip for each ground truth
    interval. This metric is independent of peak matching.
    """

    shot_results = []

    for shot in ground_truth:
        start = shot["start_time"]
        end = shot["end_time"]

        duration = end - start

        best_event_id = None
        best_coverage = 0.0

        for event in events:
            overlap = max(
                0.0,
                min(event["clip_end_time"], end)
                - max(event["clip_start_time"], start)
            )

            coverage = overlap / duration

            if coverage > best_coverage:
                best_coverage = coverage

                best_event_id = event["event_id"]

        if best_coverage >= 1.0 - 1e-9:
            status = "full"

        elif best_coverage > 0:
            status = "partial"

        else:
            status = "missing"

        shot_results.append({
            "shot_id": shot["shot_id"],

            "start_time": start,
            "end_time": end,

            "best_event_id": best_event_id,

            "coverage": float(best_coverage),

            "status": status
        })

    return {
        "total_shots": len(ground_truth),

        "full_coverage": sum(
            r["status"] == "full"
            for r in shot_results
        ),

        "partial_coverage": sum(
            r["status"] == "partial"
            for r in shot_results
        ),

        "missing": sum(
            r["status"] == "missing"
            for r in shot_results
        ),

        "mean_coverage": float(np.mean([
            r["coverage"]
            for r in shot_results
        ])),

        "shots": shot_results
    }

# Retained notebook Cell 38.
def generate_geometry_events_from_distances(distances):
    """Generate geometry events from a supplied distance timeline."""

    indices = np.flatnonzero(
        np.isfinite(distances)
        & (distances <= GEOMETRY_DISTANCE_THRESHOLD)
    )

    if len(indices) == 0:
        return []

    groups = np.split(
        indices,
        np.flatnonzero(
            np.diff(frame_times[indices])
            > GEOMETRY_MAX_GAP_SECONDS
        ) + 1
    )

    events = []

    for group in groups:
        closest = group[
            np.argmin(distances[group])
        ]

        events.append({
            "event_id": len(events) + 1,
            "source": "geometry",

            "first_near_hoop_time": float(
                frame_times[group[0]]
            ),

            "last_near_hoop_time": float(
                frame_times[group[-1]]
            ),

            "closest_frame_id": int(
                frame_ids[closest]
            ),

            "closest_timestamp": float(
                frame_times[closest]
            ),

            "minimum_distance": float(
                distances[closest]
            ),

            "peak_time": float(
                frame_times[closest]
            ),

            "num_observations": int(len(group))
        })

    return events

def randomly_remove_observations(
    observations,
    removal_ratio,
    seed
):
    """Remove a reproducible subset of valid observations."""

    if not 0 <= removal_ratio <= 1:
        raise ValueError("Invalid removal ratio")

    modified = observations.copy()

    valid_indices = np.flatnonzero(
        np.isfinite(modified)
    )

    num_remove = int(round(
        len(valid_indices) * removal_ratio
    ))

    rng = np.random.default_rng(seed)

    removed = rng.choice(
        valid_indices,
        size=num_remove,
        replace=False
    )

    modified[removed] = np.nan

    return modified

# Retained notebook Cell 41.
def merge_action_fragments(
    events,
    geometry_events,
    scores,
    times,
    max_gap_seconds=0.75,
    association_margin=0.5,
    max_support_seconds=6.0
):
    """Merge nearby action fragments while protecting distinct shots.

    Short, observed score drops may separate fragments belonging
    to the same shooting action. Geometry anchors are used to
    prevent merging fragments associated with distinct events.
    """

    anchors = np.asarray([
        event["closest_timestamp"]
        for event in geometry_events
    ], dtype=float)

    groups = []

    for event in sorted(
        events,
        key=lambda e: e["first_positive_time"]
    ):
        if not groups:
            groups.append([event])
            continue

        group = groups[-1]

        first = group[0]
        previous = group[-1]

        # Time between the last positive window of the
        # previous fragment and the next positive window.
        gap = (
            event["first_positive_time"]
            - previous["last_positive_time"]
        )

        between = (
            (times > previous["last_positive_time"])
            & (times < event["first_positive_time"])
        )

        support_start = first["support_start_time"]
        support_end = event["support_end_time"]

        support_duration = (
            support_end - support_start
        )

        # Protect distinct geometry anchors.
        num_anchors = np.count_nonzero(
            (anchors >= support_start - association_margin)
            & (anchors <= support_end + association_margin)
        )

        can_merge = (
            gap <= max_gap_seconds + 1e-9

            and np.all(
                np.isfinite(scores[between])
            )

            and support_duration <= max_support_seconds

            and num_anchors <= 1
        )

        if can_merge:
            group.append(event)
        else:
            groups.append([event])

    merged = []

    for event_id, group in enumerate(
        groups,
        start=1
    ):
        peak = max(
            group,
            key=lambda e: e["peak_score"]
        )

        merged.append({
            **peak,

            "event_id": event_id,

            "first_positive_time":
                group[0]["first_positive_time"],

            "last_positive_time":
                group[-1]["last_positive_time"],

            "support_start_time":
                group[0]["support_start_time"],

            "support_end_time":
                group[-1]["support_end_time"],

            "num_windows": sum(
                e["num_windows"]
                for e in group
            ),

            "original_action_ids": [
                e["event_id"]
                for e in group
            ]
        })

    # Every original candidate must be preserved exactly once.
    preserved_ids = sorted(
        event_id
        for event in merged
        for event_id in event["original_action_ids"]
    )

    expected_ids = sorted(
        event["event_id"]
        for event in events
    )

    assert preserved_ids == expected_ids

    return merged

# Retained notebook Cell 42.
def generate_grouped_candidates(
    actions,
    geometry,
    scores,
    max_gap_seconds,
    association_margin
):
    """Apply temporal grouping and geometry-anchored fusion."""

    grouped = merge_action_fragments(
        actions,
        geometry,
        scores,
        times,
        max_gap_seconds=max_gap_seconds,
        association_margin=association_margin,
        max_support_seconds=MAX_MERGED_SUPPORT_SECONDS
    )

    candidates = fuse_candidates(
        grouped,
        geometry,
        duration=metadata["duration_seconds"],
        association_margin=association_margin,
        geometry_pre=GEOMETRY_PRE_SECONDS,
        geometry_post=GEOMETRY_POST_SECONDS,
        action_padding=ACTION_PADDING_SECONDS
    )

    # Restore original action candidate provenance after fusion.
    original_id_map = {
        event["event_id"]: event["original_action_ids"]
        for event in grouped
    }

    for event in candidates:
        event["original_action_event_ids"] = [
            original_id
            for grouped_id in event["action_event_ids"]
            for original_id in original_id_map[grouped_id]
        ]

    preserved_ids = sorted(
        original_id
        for event in candidates
        for original_id in event["original_action_event_ids"]
    )

    assert preserved_ids == sorted(
        event["event_id"]
        for event in actions
    )

    return grouped, candidates

# Retained notebook Cell 54.
def evaluate_model_configuration(
    scores,
    threshold,
    geometry
):
    """Evaluate one action model with optional geometry evidence."""

    actions = generate_action_events(
        times,
        scores,
        threshold,
        window_starts,
        window_ends
    )

    grouped, candidates = generate_grouped_candidates(
        actions,
        geometry,
        scores,
        max_gap_seconds=MAX_ACTION_GAP_SECONDS,
        association_margin=ASSOCIATION_MARGIN
    )

    strict = evaluate_with_tolerance(
        candidates,
        ground_truth,
        tolerance_seconds=0.0
    )

    tolerant = evaluate_with_tolerance(
        candidates,
        ground_truth,
        tolerance_seconds=0.5
    )

    coverage = evaluate_clip_coverage(
        candidates,
        ground_truth
    )

    return {
        "threshold": float(threshold),
        "candidate_count": len(candidates),

        "strict_recall": strict["recall"],
        "tolerant_recall": tolerant["recall"],

        "precision": tolerant["precision"],
        "f1": tolerant["f1"],
        "f2": tolerant["f2"],

        "tp": tolerant["tp"],
        "fp": tolerant["fp"],
        "fn": tolerant["fn"],

        "full_coverage": coverage["full_coverage"],
        "mean_coverage": coverage["mean_coverage"],
        "missing": coverage["missing"],

        "missed_shot_ids": [
            s["shot_id"]
            for s in tolerant["missed_shots"]
        ],

        "total_clip_seconds": sum(
            e["clip_duration"]
            for e in candidates
        )
    }

def read_json(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def save_json(path, obj):
    """Write a complete JSON atomically; missing scores are null, not NaN."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
    tmp.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_annotations(path):
    from openpyxl import load_workbook
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = list(book.active.values)
    finally:
        book.close()
    if rows[0][:3] != ("Start Time", "End Time", "Make/Miss"):
        raise ValueError("Unexpected annotation header")
    shots = []
    for row in rows[1:]:
        if all(v is None for v in row):
            continue
        start, end, outcome = row[:3]
        start, end = map(parse_annotation_time, (start, end))
        outcome = outcome.strip().lower()
        if not 0 <= start < end <= last_timestamp or outcome not in {"make", "miss"}:
            raise ValueError(f"Invalid annotation: {row}")
        shots.append(dict(shot_id=len(shots)+1, start_time=start, end_time=end, outcome=outcome))
    if not shots or any(a["end_time"] + 0.5 >= b["start_time"] - 0.5 for a,b in zip(shots,shots[1:])):
        raise ValueError("The retained evaluator requires ordered intervals that remain disjoint at ±0.5s tolerance")
    return shots


def prepare(args):
    """Load exact cache and validate the full frame/window alignment."""
    global metadata, timeline_payload, timeline_results, tracking_frames
    global frame_ids, frame_times, times, window_starts, window_ends, last_timestamp
    global ground_truth, original_distances, geometry_events, common_mask, windows
    timeline_payload = read_json(args.timeline)
    metadata = timeline_payload["metadata"]
    if metadata["source_video"] != args.video:
        raise ValueError("Timeline belongs to a different video")
    config = timeline_payload["configuration"]
    expected = dict(window_seconds=2.0, stride_seconds=0.25, num_frames=16,
                    input_mode="fixed_temporal_roi", roi_padding_ratio=0.5,
                    min_person_coverage=0.0, roi_fallback="rectangular_crop_letterbox",
                    letterbox_fill=128)
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Incompatible timeline setting: {key}")
    if args.tracking is None:
        args.tracking = args.root / timeline_payload["tracking_cache"]
    tracked = read_json(args.tracking)
    if tracked["metadata"] != metadata:
        raise ValueError("Tracking metadata does not match timeline")
    frames = tracked["frames"]
    frame_ids = np.array([f["frame_id"] for f in frames], dtype=int)
    frame_times = np.array([f["timestamp"] for f in frames], dtype=float)
    assert len(frames) == metadata["total_frames"]
    assert np.array_equal(frame_ids, np.arange(len(frames)))
    assert np.all(np.isfinite(frame_times)) and np.all(np.diff(frame_times)>0)
    tracking_frames = {f["frame_id"]: f for f in frames}
    timeline_results = timeline_payload["windows"]
    windows = [{k:r[k] for k in ("window_id", "start_time", "end_time", "center_time", "frame_ids", "timestamps")} for r in timeline_results]
    times = np.array([w["center_time"] for w in windows], dtype=float)
    window_starts = np.array([w["start_time"] for w in windows], dtype=float)
    window_ends = np.array([w["end_time"] for w in windows], dtype=float)
    last_timestamp = float(metadata["duration_seconds"])
    assert len(windows)>0 and np.all(np.diff(times)>0)
    assert len({w['window_id'] for w in windows}) == len(windows)
    for w,r in zip(windows,timeline_results):
        ids = w["frame_ids"]
        assert len(ids)==16 and len(set(ids))==16 and ids==sorted(ids)
        assert min(ids)>=0 and max(ids)<len(frames)
        assert np.allclose(frame_times[ids],w["timestamps"],rtol=0,atol=1e-6)
        assert np.all(frame_times[ids]>=w["start_time"]) and np.all(frame_times[ids]<w["end_time"])
        observed = sum(tracking_frames[i]["person"] is not None for i in ids)
        assert np.isclose(observed/16,r["person_coverage"])
        assert (r["roi_bbox"] is not None) == (observed>0)
    common_mask = np.array([r["roi_bbox"] is not None for r in timeline_results])
    original_distances = np.full(len(frames),np.nan)
    diagonal = np.hypot(metadata["width"],metadata["height"])
    for i,f in enumerate(frames):
        b,h = f["ball"],f["hoop"]
        if b["status"] in {"initialized","tracked"} and b["bbox"] is not None and h["bbox"] is not None:
            original_distances[i] = np.linalg.norm(bbox_center(b["bbox"])-bbox_center(h["bbox"])) / diagonal
    geometry_events = generate_geometry_events_from_distances(original_distances)
    ground_truth = load_annotations(args.annotations)
    print(f"Loaded {len(windows)} windows ({common_mask.sum()} valid ROI), {len(frames)} frames, {len(ground_truth)} annotated shots")


def score_array(records, key):
    values = np.array([r[key]["shooting_score"] if r[key] is not None else np.nan for r in records], dtype=float)
    assert np.all((values[np.isfinite(values)]>=0)&(values[np.isfinite(values)]<=1))
    return values


def cached_baselines(args):
    """Use existing model results, not a second run of the old networks."""
    vm = score_array(timeline_results,"VideoMAE")
    r2 = score_array(timeline_results,"R(2+1)D-18")
    assert np.array_equal(np.isfinite(vm), common_mask)
    assert np.array_equal(np.isfinite(r2), common_mask)
    models = {"VideoMAE":vm, "R(2+1)D-18":r2, "Combined OR":np.fmax(vm,r2)}
    xclip_path = args.timeline.parent / "xclip_timeline.json"
    if xclip_path.is_file():
        x = read_json(xclip_path)
        assert x["metadata"] == metadata
        assert len(x["windows"]) == len(windows)
        for a,b,old in zip(x["windows"],windows,timeline_results):
            for key in b:
                assert a[key] == b[key], f"X-CLIP window mismatch: {key}"
            assert a["roi_bbox"] == old["roi_bbox"]
        models["X-CLIP"] = score_array(x["windows"],"X-CLIP")
        assert np.array_equal(np.isfinite(models["X-CLIP"]),common_mask)
    return models


def sync(device):
    import torch
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    elif device == "mps":
        torch.mps.synchronize()


def infer_yolo(name,args,video):
    """Run a frame detector once per unique sampled frame, then max-pool
    the scores over the exact same 16-frame windows as the classifiers.
    No detections at conf=0.01 -> score 0, not missing inference.
    """
    from ultralytics import YOLO
    path = args.model_dir / YOLO_FILES[name]
    if not path.is_file():
        raise FileNotFoundError(f"Manually obtain/review {path.name} from {SOURCES[name]} and place it in {args.model_dir}")
    weight_hash = sha256(path)
    model = YOLO(str(path),task="detect")
    names = {int(k):str(v) for k,v in (model.names.items() if isinstance(model.names,dict) else enumerate(model.names))}
    allowed = {"shot","shoot","shooting","shooting basketball","basketball shooting","player shooting","shooting action","shot action"}
    target_ids = [k for k,v in names.items() if v.lower().strip().replace("_"," ").replace("-"," ") in allowed]
    if not target_ids:
        raise ValueError(f"No unambiguous shooting class; inspect class mapping: {names}")
    required = {i for w in windows for i in w["frame_ids"]}
    predictions = {}
    last_required = max(required)
    elapsed_model = 0.0
    start = time.perf_counter()
    # Single-pass decode, small batch size to limit memory consumption.
    batch, ids = [], []
    def flush():
        nonlocal elapsed_model
        if not batch:
            return
        sync(args.device)
        t0 = time.perf_counter()
        results = model.predict(batch, imgsz=args.yolo_imgsz, conf=0.01, iou=0.7,
                                classes=target_ids, device=args.device, verbose=False)
        sync(args.device)
        elapsed_model += time.perf_counter()-t0
        assert len(results)==len(ids)
        for fid,res in zip(ids,results):
            boxes = []
            for b in res.boxes:
                boxes.append({"class_id":int(b.cls.item()),"confidence":float(b.conf.item()),
                              "bbox":[float(v) for v in b.xyxy[0].cpu().tolist()]})
            predictions[fid] = {"frame_id":fid,"timestamp":float(frame_times[fid]),
                                "shooting_score":max((b["confidence"] for b in boxes),default=0.0),"detections":boxes}
        batch.clear(); ids.clear()
    with closing(video.frames()) as decoder:
        for sample in decoder:
            fid = sample["frame_id"]
            if fid not in required:
                continue
            assert np.isclose(sample["timestamp"],frame_times[fid],rtol=0,atol=1e-6)
            batch.append(sample["image"]); ids.append(fid)
            if len(batch)>=args.yolo_batch:
                flush()
                if len(predictions)%100 < args.yolo_batch:
                    print(f"  {name}: {len(predictions)}/{len(required)} sampled frames",flush=True)
            if fid == last_required:
                break
        flush()
    assert set(predictions)==required
    scores = np.array([max(predictions[i]["shooting_score"] for i in w["frame_ids"]) for w in windows])
    info = {"model":name,"source":SOURCES[name],"weight_filename":path.name,"sha256":weight_hash,
            "class_names":names,"shooting_class_ids":target_ids,"input":"full_frame", "imgsz":args.yolo_imgsz,
            "conf_floor":0.01,"nms_iou":0.7,"batch":args.yolo_batch,"aggregation":"max_of_16_sampled_frame_scores",
            "num_inferred_frames":len(predictions),"inference_seconds":elapsed_model,"runtime_seconds":time.perf_counter()-start,
            "frames":[predictions[i] for i in sorted(predictions)]}
    return scores,info


def infer_video_model(name,args,video):
    """Use original temporal ROI and the official model-specific transforms."""
    import torch
    import torchvision.models.video as tv
    if name == "videomae-large":
        from transformers import VideoMAEImageProcessor, VideoMAEForVideoClassification
        model_id = "MCG-NJU/videomae-large-finetuned-kinetics"
        processor = VideoMAEImageProcessor.from_pretrained(model_id,trust_remote_code=False)
        model = VideoMAEForVideoClassification.from_pretrained(model_id,use_safetensors=True,trust_remote_code=False)
        assert model.config.num_frames == 16
        labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
        def forward(images):
            inputs = processor(list(images),return_tensors="pt")
            return model(**{k:v.to(args.device) for k,v in inputs.items()}).logits
    else:
        builder,weights = ((tv.mvit_v2_s,tv.MViT_V2_S_Weights.DEFAULT) if name=="mvit-v2-s" else (tv.swin3d_t,tv.Swin3D_T_Weights.DEFAULT))
        model_id = str(weights)
        processor = weights.transforms()
        labels = weights.meta["categories"]
        model = builder(weights=weights)
        def forward(images):
            x = torch.from_numpy(np.ascontiguousarray(images)).permute(0,3,1,2)
            return model(processor(x).unsqueeze(0).to(args.device))
    model = model.to(args.device).eval()
    shoot = next(i for i,label in enumerate(labels) if label.strip().lower()=="shooting basketball")
    scores = np.full(len(windows),np.nan)
    predictions=[]
    elapsed_model=0.0
    start=time.perf_counter()
    with closing(iter_sampled_windows(video,windows)) as samples:
        for i,sample in enumerate(samples):
            roi=create_temporal_roi(sample,tracking_frames,padding_ratio=0.5,min_person_coverage=0.0)
            assert roi["bbox"]==timeline_results[i]["roi_bbox"]
            assert np.isclose(roi["person_coverage"],timeline_results[i]["person_coverage"])
            result=None
            if roi["images"] is not None:
                sync(args.device); t0=time.perf_counter()
                with torch.inference_mode():
                    logits=forward(roi["images"])
                    probs=logits.float().softmax(dim=-1)[0].cpu().numpy()
                sync(args.device); elapsed_model+=time.perf_counter()-t0
                assert len(probs)==len(labels) and np.all(np.isfinite(probs))
                scores[i]=float(probs[shoot])
                ranked=np.argsort(-probs)
                result={"shooting_score":float(scores[i]),"shooting_rank":int(np.flatnonzero(ranked==shoot)[0]+1),
                        "top_predictions":[{"label":labels[j],"score":float(probs[j])} for j in ranked[:5]]}
            predictions.append({"window_id":sample["window_id"],"prediction":result})
            if (i+1)%25==0 or i+1==len(windows):
                print(f"  {name}: {i+1}/{len(windows)} windows",flush=True)
    assert np.array_equal(np.isfinite(scores),common_mask)
    return scores,{"model":name,"model_id":model_id,"source":SOURCES[name],"input":"fixed_temporal_roi",
                   "num_frames_per_window":16,"num_inferred_windows":int(common_mask.sum()),
                   "parameters":sum(p.numel() for p in model.parameters()),"inference_seconds":elapsed_model,
                   "runtime_seconds":time.perf_counter()-start,"predictions":predictions}


def run_evaluation(scores,geometry,threshold):
    """Retain notebook metrics and provide actual candidate and per-shot data."""
    result=evaluate_model_configuration(scores,threshold,geometry)
    actions=generate_action_events(times,scores,threshold,window_starts,window_ends)
    _,candidates=generate_grouped_candidates(actions,geometry,scores,MAX_ACTION_GAP_SECONDS,ASSOCIATION_MARGIN)
    cov=evaluate_clip_coverage(candidates,ground_truth)
    best_ious=[]
    for s in ground_truth:
        overlaps=[]
        for e in candidates:
            overlap=max(0,min(s['end_time'],e['clip_end_time'])-max(s['start_time'],e['clip_start_time']))
            union=max(s['end_time'],e['clip_end_time'])-min(s['start_time'],e['clip_start_time'])
            overlaps.append(overlap/union if overlap else 0.0)
        best_ious.append(max(overlaps,default=0.0))
    return {**result,"mean_best_per_shot_tiou":float(np.mean(best_ious)),"candidates":candidates,
            "strict_evaluation":evaluate_with_tolerance(candidates,ground_truth,0.0),
            "tolerant_evaluation":evaluate_with_tolerance(candidates,ground_truth,0.5),"clip_coverage":cov}


def compare_model(name,scores):
    """Same threshold search and selection as Cell 54; same failure cases as 55."""
    if name=="Geometry-only":
        threshold=0.52  # irrelevant for all-NaN scores
        sweep=[]
    else:
        sweep=[evaluate_model_configuration(scores,t,[]) for t in MODEL_THRESHOLDS]
        selected=max(sweep,key=lambda r:(r['tolerant_recall'],r['full_coverage'],r['precision'],r['mean_coverage'],-r['total_clip_seconds']))
        threshold=selected['threshold']
    no_geometry=run_evaluation(scores,[],threshold)
    normal=run_evaluation(scores,geometry_events,threshold)
    random_trials=[]
    for seed in RANDOM_SEEDS:
        distances=randomly_remove_observations(original_distances,0.75,seed)
        random_trials.append({"seed":seed,**evaluate_model_configuration(scores,threshold,generate_geometry_events_from_distances(distances))})
    targeted=[]
    for shot in ground_truth:
        distances=original_distances.copy()
        distances[(frame_times>=shot['start_time'])&(frame_times<=shot['end_time'])]=np.nan
        targeted.append({"targeted_shot_id":shot['shot_id'],**evaluate_model_configuration(scores,threshold,generate_geometry_events_from_distances(distances))})
    def summary(trials):
        return {"worst_strict_recall":min(r['strict_recall'] for r in trials),"worst_tolerant_recall":min(r['tolerant_recall'] for r in trials),
                "worst_full_coverage":min(r['full_coverage'] for r in trials),"max_missing_clips":max(r['missing'] for r in trials),"trials":trials}
    return {"selected_threshold":threshold if name!="Geometry-only" else None,"action_only":no_geometry,"hybrid":normal,
            "geometry_loss_75_percent":summary(random_trials),"targeted_failure":summary(targeted),"threshold_sweep":sweep}


def write_reports(out, scores_by_model, results, timing, failures, provenance):
    """Export compact, GitHub-friendly results; no videos or checkpoints."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    payload={"metadata":metadata,"provenance":provenance,"configuration":{
        "thresholds":MODEL_THRESHOLDS.tolist(),"selection":"recall_then_full_coverage_then_precision_then_mean_coverage_then_shorter_clips",
        "tolerance_seconds":0.5,"geometry_threshold":GEOMETRY_DISTANCE_THRESHOLD,"geometry_max_gap":GEOMETRY_MAX_GAP_SECONDS,
        "action_max_gap":MAX_ACTION_GAP_SECONDS,"association_margin":ASSOCIATION_MARGIN,"max_support":MAX_MERGED_SUPPORT_SECONDS,
        "geometry_pre":GEOMETRY_PRE_SECONDS,"geometry_post":GEOMETRY_POST_SECONDS,"action_padding":ACTION_PADDING_SECONDS,
        "random_seeds":RANDOM_SEEDS,"geometry_loss_ratio":0.75,"scope":"development_only"},
        "ground_truth":ground_truth,"geometry_events":geometry_events,"models":results,"timing":timing,"failures":failures}
    save_json(out/'comparison.json',payload)
    save_json(out/'score_timelines.json',{"windows":windows,"scores":{n:[float(v) if np.isfinite(v) else None for v in a] for n,a in scores_by_model.items()}})
    rows=[]
    for name,r in results.items():
        a,h,loss,target=r['action_only'],r['hybrid'],r['geometry_loss_75_percent'],r['targeted_failure']
        rows.append({"model":name,"threshold":r['selected_threshold'],"action_candidates":a['candidate_count'],
                     "action_strict_recall":a['strict_recall'],"action_tolerant_recall":a['tolerant_recall'],"action_full_coverage":a['full_coverage'],
                     "hybrid_candidates":h['candidate_count'],"hybrid_tp":h['tp'],"hybrid_fp":h['fp'],"hybrid_fn":h['fn'],
                     "hybrid_strict_recall":h['strict_recall'],"hybrid_tolerant_recall":h['tolerant_recall'],"hybrid_precision":h['precision'],
                     "hybrid_f1":h['f1'],"hybrid_f2":h['f2'],"hybrid_full_coverage":h['full_coverage'],"hybrid_mean_best_tiou":h['mean_best_per_shot_tiou'],
                     "hybrid_clip_seconds":h['total_clip_seconds'],"random_loss_worst_recall":loss['worst_tolerant_recall'],"random_loss_worst_full":loss['worst_full_coverage'],
                     "targeted_loss_worst_recall":target['worst_tolerant_recall'],"targeted_loss_worst_full":target['worst_full_coverage'],
                     "targeted_loss_max_missing":target['max_missing_clips']})
    with (out/'comparison.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    names=list(scores_by_model)
    fig,axes=plt.subplots(len(names),1,figsize=(19,max(3,2.3*len(names))),sharex=True,squeeze=False,constrained_layout=True)
    for ax,name in zip(axes[:,0],names):
        for s in ground_truth: ax.axvspan(s['start_time'],s['end_time'],color='tab:green',alpha=.13)
        ax.plot(times,scores_by_model[name],linewidth=1)
        th=results[name]['selected_threshold']
        if th is not None: ax.axhline(th,color='tab:orange',ls='--')
        ax.set(title=name,ylim=(-.02,1.05),ylabel='Score'); ax.grid(alpha=.2)
    axes[-1,0].set(xlabel='Time (seconds)',xlim=(0,last_timestamp));fig.savefig(out/'score_timelines.png',dpi=120);plt.close(fig)
    fig,axes=plt.subplots(len(results),1,figsize=(19,max(3,2.6*len(results))),sharex=True,squeeze=False,constrained_layout=True)
    for ax,(name,r) in zip(axes[:,0],results.items()):
        for s in ground_truth: ax.axvspan(s['start_time'],s['end_time'],color='tab:green',alpha=.12)
        for i,e in enumerate(r['hybrid']['candidates']):
            ax.barh(i,e['clip_duration'],left=e['clip_start_time'],color={'both':'tab:green','geometry_only':'tab:purple','action_only':'tab:orange'}[e['source']])
            ax.scatter(e['peak_time'],i,c='black',s=8)
        ax.set(title=f"{name}: {r['hybrid']['candidate_count']} candidates | recall {r['hybrid']['tolerant_recall']:.1%}",ylabel='Candidate');ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
    axes[-1,0].set(xlabel='Time (seconds)',xlim=(0,last_timestamp));fig.savefig(out/'candidate_comparison.png',dpi=120);plt.close(fig)
    print('\n=== Comparison (tolerance ±0.5s) ===')
    for r in rows:
        print(f"{r['model']:<32} hybrid {r['hybrid_tp']:2} TP {r['hybrid_fp']:2} FP {r['hybrid_fn']:2} FN | action recall {r['action_tolerant_recall']:.2%} | 75% loss worst {r['random_loss_worst_recall']:.2%}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[3],help='Repository root')
    parser.add_argument('--video',default='session_01.mp4',help='Filename in data/raw')
    parser.add_argument('--device',required=True,help='mps, cpu, cuda, cuda:0, etc.')
    parser.add_argument('--models',nargs='+',choices=NEW_MODELS,default=list(NEW_MODELS))
    parser.add_argument('--baseline-only',action='store_true',help='Evaluate cached results without video/model loading')
    parser.add_argument('--timeline',type=Path,help='Override existing action_timeline.json')
    parser.add_argument('--tracking',type=Path,help='Override exact tracked_detections.json if moved')
    parser.add_argument('--annotations',type=Path,help='Override corrected annotation Excel path')
    parser.add_argument('--model-dir',type=Path,default=Path(__file__).resolve().parent/'models')
    parser.add_argument('--yolo-imgsz',type=int,default=1280)
    parser.add_argument('--yolo-batch',type=int,default=4)
    args=parser.parse_args()
    args.root=args.root.resolve()
    if Path(args.video).name!=args.video: parser.error('--video must be a filename')
    if args.yolo_imgsz<=0 or args.yolo_batch<=0: parser.error('positive YOLO size/batch required')
    args.timeline=args.timeline or args.root/'stage1'/'outputs'/'action_recognition'/Path(args.video).stem/'action_timeline.json'
    args.annotations=args.annotations or args.root/'data'/'annotations'/f'{args.video}_log.xlsx'
    out=Path(__file__).resolve().parent/'outputs'/Path(args.video).stem/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    args.model_dir.mkdir(parents=True,exist_ok=True)
    print('Outputs:',out,flush=True)
    prepare(args)
    provenance={"timeline":str(args.timeline),"timeline_sha256":sha256(args.timeline),"tracking":str(args.tracking),"tracking_sha256":sha256(args.tracking),"annotations":str(args.annotations),"annotations_sha256":sha256(args.annotations),"device":args.device}
    # Baseline-only also serves as a regression test without requiring PyTorch.
    scores_by_model=cached_baselines(args)
    results={};timing={};failures={}
    # Old notebook timing is recorded as-is, not a controlled speed benchmark.
    for name in ("VideoMAE", "R(2+1)D-18"):
        recorded=[r[name].get("inference_time") for r in timeline_results if r[name] is not None]
        if recorded and all(v is not None for v in recorded):
            timing[name]={"inference_seconds":float(sum(recorded)),"num_inferred_windows":len(recorded),"timing_scope":"cached notebook inference; not necessarily the same preprocessing boundary"}
    if "X-CLIP" in scores_by_model:
        records=read_json(args.timeline.parent / "xclip_timeline.json")["windows"]
        recorded=[r["X-CLIP"].get("inference_time") for r in records if r["X-CLIP"] is not None]
        if recorded and all(v is not None for v in recorded):
            timing["X-CLIP"]={"inference_seconds":float(sum(recorded)),"num_inferred_windows":len(recorded),"timing_scope":"cached notebook inference"}
    for name,scores in scores_by_model.items():
        results[name]=compare_model(name,scores)
    results['Geometry-only']=compare_model('Geometry-only',np.full_like(times,np.nan))
    write_reports(out,scores_by_model,results,timing,failures,provenance)
    if not args.baseline_only:
        import torch
        import cv2 as cv2_module
        global cv2
        cv2=cv2_module
        import importlib.metadata as im
        provenance['versions']={p:im.version(p) for p in ('torch','torchvision','transformers','ultralytics')}
        sys.path.insert(0,str(args.root))
        from stage1.video_processor import VideoProcessor
        video=VideoProcessor(args.root/'data'/'raw'/args.video)
        if video.get_metadata()!=metadata:
            raise ValueError('Original video metadata differs from cached metadata')
        for name in dict.fromkeys(args.models):
            print(f'\n=== Running {name} ===',flush=True)
            try:
                scores,info=(infer_yolo(name,args,video) if name in YOLO_FILES else infer_video_model(name,args,video))
                save_json(out/f'{name}_inference.json',info)
                timing[name]={k:info[k] for k in ('runtime_seconds','inference_seconds')}
                timing[name].update({k:info[k] for k in ('num_inferred_frames','num_inferred_windows') if k in info})
                timing[name]['timing_scope']='new inference, includes model-specific preprocessing; runtime includes decoding, excludes loading weights' 
                variants={name:scores}
                if name in YOLO_FILES:
                    # Separate unrestricted native detector input from the
                    # shared availability mask used by video classifiers.
                    variants[name+' [common mask]']=np.where(common_mask,scores,np.nan)
                for variant,s in variants.items():
                    result=compare_model(variant,s)
                    scores_by_model[variant]=s;results[variant]=result
                print(f'{name}: complete',flush=True)
            except Exception as exc:
                failures[name]={"error":str(exc),"type":type(exc).__name__}
                (out/f'{name}_error.txt').write_text(traceback.format_exc(),encoding='utf-8')
                print(f'{name}: FAILED ({exc})',file=sys.stderr,flush=True)
            finally:
                gc.collect()
                if args.device=='mps' and torch.backends.mps.is_available(): torch.mps.empty_cache()
                elif args.device.startswith('cuda') and torch.cuda.is_available(): torch.cuda.empty_cache()
            # Preserve completed results even if a later model fails.
            write_reports(out,scores_by_model,results,timing,failures,provenance)
    print('\nCompleted results:',out)
    if failures:
        print('Some models failed; see comparison.json and *_error.txt. No unsafe-load retry or silent CPU fallback was performed.')
    return 1 if failures else 0


if __name__=='__main__':
    raise SystemExit(main())
