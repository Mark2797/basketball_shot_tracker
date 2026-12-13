"""Build a court background in the reference frame's original pixel coordinates."""

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .court_lines import read_json

MAX_SAMPLES = 48
MIN_FRAMES = 8


def _mask_box(mask, person, pad=10):
    if person is None:
        return
    box = np.asarray(person, dtype=float)
    if box.shape != (4,) or not np.isfinite(box).all():
        return
    height, width = mask.shape
    x1, y1 = np.clip(np.floor(box[:2]).astype(int) - pad, 0, [width, height])
    x2, y2 = np.clip(np.ceil(box[2:]).astype(int) + pad, 0, [width, height])
    mask[y1:y2, x1:x2] = 0


class FloorStability:
    """Compare static floor points without warping the source coordinates."""

    def __init__(self, reference, camera, person_box):
        self.size = (reference.shape[1] // 2, reference.shape[0] // 2)
        self.gray = self._gray(reference)
        mask = np.ones(reference.shape[:2], np.uint8)
        _mask_box(mask, person_box)
        mask = cv2.resize(mask, self.size, interpolation=cv2.INTER_NEAREST)
        mask[:int(mask.shape[0] * (.69 if camera == "camera_1" else .51))] = 0
        self.points = cv2.goodFeaturesToTrack(self.gray, 300, .008, 9, mask=mask)

    def _gray(self, frame):
        return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), self.size, interpolation=cv2.INTER_AREA)

    def check(self, frame, person_box):
        if self.points is None or len(self.points) < 20:
            return {"reason": "too_few_reference_features"}
        gray = self._gray(frame)
        options = {"winSize": (21, 21), "maxLevel": 2}
        tracked, forward, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.points, None, **options)
        if tracked is None:
            return {"reason": "tracking_failed"}
        back, backward, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, tracked, None, **options)
        if back is None:
            return {"reason": "tracking_failed"}
        origin = self.points.reshape(-1, 2)
        current = tracked.reshape(-1, 2)
        finite = np.isfinite(current).all(axis=1) & np.isfinite(back.reshape(-1, 2)).all(axis=1)
        usable = (forward.ravel() == 1) & (backward.ravel() == 1) & finite
        usable &= np.linalg.norm(back.reshape(-1, 2) - origin, axis=1) <= 1
        usable &= np.all(current >= 0, axis=1) & np.all(current < self.size, axis=1)
        mask = np.ones(frame.shape[:2], np.uint8)
        _mask_box(mask, person_box)
        original_pixels = np.rint(current[usable] * 2).astype(int)
        if len(original_pixels):
            original_pixels = np.minimum(original_pixels, np.array(frame.shape[1::-1]) - 1)
            usable[np.flatnonzero(usable)] &= mask[original_pixels[:, 1], original_pixels[:, 0]] > 0
        matched = origin[usable]
        if len(matched) < 20 or np.ptp(matched[:, 0]) < self.size[0] * .28:
            return {"reason": "insufficient_static_floor_tracks", "tracks": len(matched)}
        movement = np.linalg.norm(current[usable] - matched, axis=1) * 2
        median, p90 = np.percentile(movement, [50, 90])
        return {"reason": "camera_motion" if median > 2 or p90 > 4 else None,
                "tracks": len(matched), "median_px": float(median), "p90_px": float(p90)}


def _sample_locations(handoff, manifest):
    unique = {}
    for shot in manifest["shots"]:
        clip = handoff / shot["clip_path"]
        tracking = handoff / shot["frames_path"]
        if not clip.is_file() or not tracking.is_file():
            continue
        for frame in read_json(tracking)["frames"]:
            person = (frame.get("person") or {}).get("bbox")
            unique.setdefault(frame["source_frame_id"], (clip, frame["clip_frame_id"], person))
    indices = sorted(unique)
    if not indices:
        return {}
    picked = np.linspace(0, len(indices) - 1, min(MAX_SAMPLES, len(indices))).round().astype(int)
    by_clip = defaultdict(list)
    for i in picked:
        source_id = indices[i]
        clip, clip_id, person = unique[source_id]
        by_clip[clip].append((clip_id, source_id, person))
    return by_clip


def masked_background(frames, masks, reference):
    """Median of unmasked pixels, streamed in strips to cap memory usage."""
    count = len(frames)
    minimum = max(3, int(np.ceil(count * .25)))
    background = reference.copy()
    support = np.empty(reference.shape[:2], np.uint8)
    for y in range(0, reference.shape[0], 40):
        strip = slice(y, y + 40)
        pixels = np.stack([frame[strip] for frame in frames]).astype(np.uint16)
        valid = np.stack([mask[strip] for mask in masks]).astype(bool)
        available = valid.sum(axis=0)
        support[strip] = available
        pixels[~valid] = 256
        pixels.sort(axis=0)
        lower = np.maximum(available - 1, 0) // 2
        upper = available // 2
        low = np.take_along_axis(pixels, lower[None, ..., None], axis=0)[0]
        high = np.take_along_axis(pixels, upper[None, ..., None], axis=0)[0]
        usable = available >= minimum
        background[strip][usable] = ((low + high) // 2)[usable].astype(np.uint8)
    return background, support, minimum


def build_background(handoff, manifest, reference, camera, reference_person=None):
    handoff = Path(handoff)
    stable = FloorStability(reference, camera, reference_person)
    frames, masks, evidence = [], [], []
    for clip, requests in _sample_locations(handoff, manifest).items():
        capture = cv2.VideoCapture(str(clip))
        try:
            for clip_id, source_id, person in sorted(requests):
                capture.set(cv2.CAP_PROP_POS_FRAMES, clip_id)
                ok, image = capture.read()
                row = {"source_frame_id": source_id, "clip": str(clip.relative_to(handoff)),
                       "clip_frame_id": clip_id, "person_masked": person is not None}
                if not ok or image.shape != reference.shape:
                    row["reason"] = "decode_or_resolution_error"
                else:
                    row.update(stable.check(image, person))
                    if row["reason"] is None:
                        mask = np.ones(reference.shape[:2], np.uint8)
                        _mask_box(mask, person)
                        frames.append(image)
                        masks.append(mask)
                evidence.append(row)
        finally:
            capture.release()
    report = {"sampled": len(evidence), "accepted": len(frames),
              "required_frames": MIN_FRAMES, "frames": evidence}
    if not frames:
        support = np.zeros(reference.shape[:2], np.uint8)
        background, required = reference.copy(), 3
    else:
        background, support, required = masked_background(frames, masks, reference)
    report["min_pixel_support"] = required
    report["image_coverage_fraction"] = float(np.mean(support >= required))
    report["floor_coverage_fraction"] = float(np.mean(
        support[int(support.shape[0] * (.69 if camera == "camera_1" else .51)):] >= required))
    return background, support >= required, report
