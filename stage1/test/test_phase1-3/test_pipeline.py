"""Cross-viewpoint test of the existing Phase 1-3 pipeline.

Place in <repository>/stage1/test/test_phase1-3/test_pipeline.py and run from the repository root:
    python stage1/test/test_phase1-3/test_pipeline.py --video session_01.mp4 --device mps
    python stage1/test/test_phase1-3/test_pipeline.py --video session_01-2.mp4 --device mps
Both --video and --device are required. Optional: --start 0 --end 20
No changes to production detector or tracker settings.
Diagnostic MP4s use FFmpeg/libx264 (H.264), retaining their original output
dimensions and frame rate, with a 90 MB per-file size budget.
Install FFmpeg if needed (macOS: brew install ffmpeg).
"""
import os

# Match the project's restricted checkpoint loading configuration.
os.environ["ULTRALYTICS_SAFE_LOAD"] = "1"
os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"

import argparse
import csv
from collections import Counter
from datetime import datetime
import json
import logging
import math
from fractions import Fraction
from pathlib import Path
import sys
import shutil
import subprocess
import tempfile
import time

import cv2
import numpy as np

TEST_DIR = Path(__file__).resolve().parent
STAGE1_DIR = TEST_DIR.parent.parent
ROOT = STAGE1_DIR.parent
sys.path.insert(0, str(ROOT))

RAW_KEYS = ("persons", "primary_balls", "fallback_balls", "hoops", "roi_balls")
BALL_KEYS = ("primary_balls", "fallback_balls", "roi_balls")
COLORS = {
    "persons": (255, 150, 0),
    "primary_balls": (0, 255, 0),
    "fallback_balls": (0, 165, 255),
    "hoops": (255, 0, 255),
    "roi_balls": (0, 0, 255),
}
STATUS = ("initialized", "tracked", "rejected", "missing")

# Diagnostic encoding only: keep the previous output resolutions and all frames.
COMPARISON_PANEL_MAX_WIDTH = 1280
VIDEO_SIZE_LIMIT_BYTES = 90_000_000  # 90 MB; below GitHub's 100 MiB limit.
VIDEO_CRF = 20
VIDEO_PRESET = "fast"
VIDEO_RATE_HEADROOM = 0.90
VIDEO_MAX_ATTEMPTS = 3


def dump_json(data, path):
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def validate(raw, tracked):
    require(raw["metadata"] == tracked["metadata"], "Metadata mismatch")
    require(raw["configuration"] == tracked["detection_configuration"],
            "Detection configuration mismatch")
    require(raw["start_time"] == tracked["start_time"]
            and raw["end_time"] == tracked["end_time"], "Interval mismatch")
    a, b = raw["frames"], tracked["frames"]
    require(len(a) == len(b) and len(a) > 0, "Empty cache or frame count mismatch")
    w, h = raw["metadata"]["width"], raw["metadata"]["height"]
    previous_id, previous_t = None, None
    for r, t in zip(a, b):
        fid, ts = r["frame_id"], r["timestamp"]
        require(fid == t["frame_id"] and ts == t["timestamp"],
                f"Frame alignment mismatch: {fid}")
        require(math.isfinite(ts) and
                (previous_t is None or ts >= previous_t),
                f"Invalid timestamp: {fid}")
        require(previous_id is None or fid == previous_id + 1,
                f"Unexpected frame gap: {fid}")
        previous_id, previous_t = fid, ts
        ball = t["ball"]
        require(ball["frame_id"] == fid and ball["timestamp"] == ts,
                f"Ball identity mismatch: {fid}")
        require(ball["status"] in STATUS, f"Unexpected ball status: {fid}")
        has_candidates = any(r[k] for k in BALL_KEYS)
        require((ball["bbox"] is not None) ==
                (ball["status"] in ("initialized", "tracked")),
                f"Observed bbox/status mismatch: {fid}")
        require((ball["status"] == "missing") == (not has_candidates),
                f"Missing/candidate mismatch: {fid}")
        require(ball["source_count"] == len(set(ball["sources"])),
                f"Source count mismatch: {fid}")
        boxes = [d["bbox"] for k in RAW_KEYS for d in r[k]]
        boxes += [t["hoop"]["bbox"], t["hoop"]["raw_bbox"], ball["bbox"]]
        if t["person"] is not None:
            boxes.append(t["person"]["bbox"])
        for box in boxes:
            if box is None:
                continue
            require(len(box) == 4 and all(math.isfinite(x) for x in box),
                    f"Invalid bbox: {fid}")
            x1, y1, x2, y2 = box
            # Allow a tiny floating-point tolerance at image borders.
            require(-1e-4 <= x1 < x2 <= w + 1e-4
                    and -1e-4 <= y1 < y2 <= h + 1e-4,
                    f"Bbox outside image or degenerate: {fid}: {box}")
    json.dumps(tracked, allow_nan=False)


def center(box):
    if box is None:
        return None, None
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2, (y1 + y2) / 2


def gap_ranges(frames, predicate):
    """Consecutive unavailable frames; timestamps are first/last samples."""
    ranges = []
    first = last = None
    n = 0
    for frame in frames:
        if predicate(frame):
            if first is None:
                first = frame
            last = frame
            n += 1
        elif first is not None:
            ranges.append({
                "first_frame": first["frame_id"],
                "last_frame": last["frame_id"],
                "start_timestamp": first["timestamp"],
                "last_timestamp": last["timestamp"],
                "frames": n,
            })
            first = last = None
            n = 0
    if first is not None:
        ranges.append({
            "first_frame": first["frame_id"],
            "last_frame": last["frame_id"],
            "start_timestamp": first["timestamp"],
            "last_timestamp": last["timestamp"],
            "frames": n,
        })
    return ranges


def write_diagnostics(raw, tracked, output):
    rows = []
    for r, t in zip(raw["frames"], tracked["frames"]):
        ball, hoop = t["ball"], t["hoop"]
        bx, by = center(ball["bbox"])
        hx, hy = center(hoop["bbox"])
        px, py = ball["predicted_center"] or (None, None)
        rows.append({
            "frame_id": r["frame_id"],
            "timestamp": r["timestamp"],
            **{k: len(r[k]) for k in RAW_KEYS},
            "raw_ball_candidates": sum(len(r[k]) for k in BALL_KEYS),
            "person_detected": int(t["person"] is not None),
            "hoop_status": hoop["status"],
            "hoop_x": hx, "hoop_y": hy,
            "ball_status": ball["status"],
            "ball_x": bx, "ball_y": by,
            "predicted_x": px, "predicted_y": py,
            "source_count": ball["source_count"],
            "sources": "; ".join(ball["sources"]),
            "association_error_px": ball["association_error"],
            "mahalanobis_sq": ball["mahalanobis_sq"],
        })
    with (output / "frame_diagnostics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    n = len(rows)
    counts = Counter(row["ball_status"] for row in rows)
    raw_coverage = sum(row["raw_ball_candidates"] > 0 for row in rows)
    accepted = counts["initialized"] + counts["tracked"]
    no_ball = gap_ranges(tracked["frames"], lambda f: f["ball"]["bbox"] is None)
    no_raw = gap_ranges(raw["frames"], lambda f: not any(f[k] for k in BALL_KEYS))
    summary = {
        "frames": n,
        "first_frame": rows[0]["frame_id"],
        "last_frame": rows[-1]["frame_id"],
        "first_timestamp": rows[0]["timestamp"],
        "last_timestamp": rows[-1]["timestamp"],
        "raw_detection_counts": {k: sum(row[k] for row in rows) for k in RAW_KEYS},
        "raw_detection_coverage": {k: sum(row[k] > 0 for row in rows) / n for k in RAW_KEYS},
        "raw_ball_candidate_frames": raw_coverage,
        "raw_ball_candidate_coverage": raw_coverage / n,
        "person_coverage": sum(row["person_detected"] for row in rows) / n,
        "hoop_coverage": sum(row["hoop_status"] != "missing" for row in rows) / n,
        "hoop_status_counts": dict(Counter(row["hoop_status"] for row in rows)),
        "ball_status_counts": {k: counts[k] for k in STATUS},
        "accepted_ball_frames": accepted,
        "ball_tracking_coverage": accepted / n,
        "rejected_frame_ids": [row["frame_id"] for row in rows if row["ball_status"] == "rejected"],
        "initialization_frame_ids": [row["frame_id"] for row in rows if row["ball_status"] == "initialized"],
        "longest_raw_ball_gap_frames": max((g["frames"] for g in no_raw), default=0),
        "longest_tracked_ball_gap_frames": max((g["frames"] for g in no_ball), default=0),
        "raw_ball_missing_ranges": no_raw,
        "tracked_ball_unavailable_ranges": no_ball,
        "note": "Coverage is not accuracy; no human ground truth is used.",
    }
    return summary, rows


def draw_box(img, box, color, label, scale=1.0, thickness=2):
    if box is None:
        return
    x1, y1, x2, y2 = [int(round(x * scale)) for x in box]
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    cv2.putText(img, label, (max(0, x1), max(14, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)


def header(img, lines):
    # Put labels in a separate band so they cannot hide the ball.
    band = np.zeros((66, img.shape[1], 3), dtype=np.uint8)
    for i, line in enumerate(lines):
        cv2.putText(band, line, (10, 24 + i * 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack((band, img))


def draw_raw(image, record, scale=1.0):
    panel = image.copy()
    labels = {"persons": "person", "primary_balls": "primary",
              "fallback_balls": "fallback", "hoops": "hoop", "roi_balls": "ROI"}
    for key in RAW_KEYS:
        for det in record[key]:
            draw_box(panel, det["bbox"], COLORS[key],
                     f'{labels[key]} {det["confidence"]:.2f}', scale)
    return header(panel, [
        "RAW | blue person, green primary, orange fallback, magenta hoop, red ROI",
        f'Frame {record["frame_id"]} | {record["timestamp"]:.3f}s | '
        f'Ball candidates: {sum(len(record[k]) for k in BALL_KEYS)}',
    ])


def draw_tracked(image, record, scale=1.0):
    panel = image.copy()
    person, hoop, ball = record["person"], record["hoop"], record["ball"]
    if person is not None:
        draw_box(panel, person["bbox"], COLORS["persons"], "person", scale)
    draw_box(panel, hoop["bbox"], COLORS["hoops"], f'hoop: {hoop["status"]}', scale)
    prediction = ball["predicted_center"]
    if prediction is not None:
        px, py = [int(round(x * scale)) for x in prediction]
        if 0 <= px < panel.shape[1] and 0 <= py < panel.shape[0]:
            cv2.drawMarker(panel, (px, py), (0, 165, 255),
                           cv2.MARKER_CROSS, 16, 2)
    draw_box(panel, ball["bbox"], COLORS["primary_balls"],
             f'ball ({ball["source_count"]} passes)', scale)
    return header(panel, [
        "TRACKED | green observed ball, orange cross = prediction only",
        f'Frame {record["frame_id"]} | {record["timestamp"]:.3f}s | '
        f'Ball: {ball["status"]} | Hoop: {hoop["status"]}',
    ])


def check_encoder():
    """Fail before model inference if the required encoder is unavailable."""
    ffmpeg = shutil.which("ffmpeg")
    require(ffmpeg is not None,
            "FFmpeg not found on PATH. On macOS, run: brew install ffmpeg")
    probe = subprocess.run([ffmpeg, "-hide_banner", "-encoders"],
                           capture_output=True, text=True, check=True)
    require(any(len(line.split()) >= 2 and line.split()[1] == "libx264"
                for line in probe.stdout.splitlines()),
            "FFmpeg must include the libx264 H.264 encoder.")
    return ffmpeg


class H264Writer:
    """Encode BGR frames directly with FFmpeg, without an intermediate lossy MP4."""

    def __init__(self, ffmpeg, path, fps, size, maxrate):
        self.path = path
        self.width, self.height = size
        self.stderr = tempfile.TemporaryFile(mode="w+b")
        fps_fraction = Fraction(fps).limit_denominator(1_000_000)
        command = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pixel_format", "bgr24",
            "-video_size", f"{self.width}x{self.height}",
            "-framerate", str(fps_fraction), "-i", "pipe:0",
            "-an", "-c:v", "libx264", "-preset", VIDEO_PRESET,
            "-crf", str(VIDEO_CRF), "-maxrate", str(maxrate),
            "-bufsize", str(2 * maxrate), "-pix_fmt", "yuv420p",
            "-threads", "4", "-movflags", "+faststart", str(path),
        ]
        try:
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE,
                                            stdout=subprocess.DEVNULL, stderr=self.stderr)
        except BaseException:
            self.stderr.close()
            raise

    def error_text(self):
        self.stderr.seek(0)
        return self.stderr.read().decode("utf-8", errors="replace").strip()

    def write(self, image):
        require(image.shape == (self.height, self.width, 3) and image.dtype == np.uint8,
                f"Unexpected video frame shape or dtype: {self.path.name}")
        try:
            self.process.stdin.write(np.ascontiguousarray(image).tobytes())
        except BrokenPipeError as exc:
            self.process.wait()
            raise RuntimeError(f"FFmpeg failed for {self.path.name}: {self.error_text()}") from exc

    def close(self):
        try:
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
            code = self.process.wait()
            require(code == 0, f"FFmpeg failed for {self.path.name}: {self.error_text()}")
        finally:
            self.stderr.close()

    def abort(self):
        # Terminate first so closing a buffered pipe cannot block on encoding.
        if self.process.poll() is None:
            self.process.kill()
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        self.process.wait()
        self.stderr.close()


def even_pad(image):
    return cv2.copyMakeBorder(image, 0, image.shape[0] % 2,
                              0, image.shape[1] % 2,
                              cv2.BORDER_CONSTANT, value=(0, 0, 0))


def render_video_pass(video, raw, tracked, specs, fps, ffmpeg, logger):
    """Render requested videos from source frames and the existing caches."""
    rf, tf = raw["frames"], tracked["frames"]
    writers = {}
    n = 0
    try:
        for sample in video.frames(start_time=raw["start_time"], end_time=raw["end_time"]):
            require(n < len(rf), "Decoder returned more frames than cache")
            r, t = rf[n], tf[n]
            require(sample["frame_id"] == r["frame_id"] and
                    abs(sample["timestamp"] - r["timestamp"]) <= 1e-6,
                    f"Video/cache mismatch at frame {sample['frame_id']}")
            image = sample["image"]
            require(image.shape[:2] == (raw["metadata"]["height"], raw["metadata"]["width"]),
                    "Unexpected decoded dimensions")
            for name, spec in specs.items():
                if name == "detection_vs_tracking.mp4":
                    scale = min(1.0, COMPARISON_PANEL_MAX_WIDTH / image.shape[1])
                    small = cv2.resize(image, (max(1, round(image.shape[1] * scale)),
                                               max(1, round(image.shape[0] * scale))))
                    panel = even_pad(np.hstack((draw_raw(small, r, scale),
                                                draw_tracked(small, t, scale))))
                else:
                    panel = even_pad(draw_tracked(image, t))
                if name not in writers:
                    size = (panel.shape[1], panel.shape[0])
                    spec["size"] = size
                    writers[name] = H264Writer(ffmpeg, spec["temp_path"], fps, size, spec["maxrate"])
                writers[name].write(panel)
            n += 1
            if n % 150 == 0:
                logger.info("Rendered %d/%d frames", n, len(rf))
        require(n == len(rf), f"Rendered {n}, expected {len(rf)}")
        # Flush each encoder and write the MP4 index before inspecting file sizes.
        for name in list(writers):
            writer = writers.pop(name)
            writer.close()
    finally:
        for writer in writers.values():
            writer.abort()


def verify_diagnostic_video(path, expected_frames, expected_fps, expected_size):
    cap = cv2.VideoCapture(str(path))
    try:
        require(cap.isOpened(), f"Cannot read {path}")
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        require(math.isfinite(actual_fps) and abs(actual_fps - expected_fps) <= 0.01,
                f"Unexpected diagnostic video FPS: {actual_fps}")
        count = 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            require((img.shape[1], img.shape[0]) == expected_size,
                    f"Unexpected diagnostic video dimensions: {path.name}")
            count += 1
        require(count == expected_frames, f"{path.name}: decoded {count}, expected {expected_frames}")
        size_bytes = path.stat().st_size
        require(size_bytes <= VIDEO_SIZE_LIMIT_BYTES, f"Oversized MP4: {path.name}")
        return {"decoded_frames": count, "size_bytes": size_bytes, "fps": actual_fps,
                "width": expected_size[0], "height": expected_size[1], "codec": "h264"}
    finally:
        cap.release()


def render_videos(video, raw, tracked, output, logger, ffmpeg):
    """Use quality-based H.264 with a duration-aware bitrate cap.

    If a file exceeds the budget, re-encode only that output with a tighter
    bitrate cap. Always keep its original diagnostic resolution and frame rate.
    No inference is repeated. Fail explicitly if the size limit cannot be met.
    """
    fps = float(raw["metadata"]["fps"] or 0)
    require(math.isfinite(fps) and fps > 0, "Invalid FPS for diagnostic MP4")
    n = len(raw["frames"])
    require(n > 0, "No frames to render")
    duration = n / fps  # Diagnostic output is constant-FPS, as in the original test.
    maxrate = max(1, int(VIDEO_SIZE_LIMIT_BYTES * 8 * VIDEO_RATE_HEADROOM / duration))
    specs = {
        name: {"temp_path": output / f".{Path(name).stem}.tmp.mp4",
               "maxrate": maxrate, "attempts": 0}
        for name in ("detection_vs_tracking.mp4", "tracked_video.mp4")
    }
    pending = dict(specs)
    info = {}
    try:
        while pending:
            for name, spec in pending.items():
                spec["attempts"] += 1
                logger.info("Encoding %s: H.264 CRF %d, cap %.2f Mbps (attempt %d)",
                            name, VIDEO_CRF, spec["maxrate"] / 1_000_000, spec["attempts"])
            render_video_pass(video, raw, tracked, pending, fps, ffmpeg, logger)
            retry = {}
            for name, spec in pending.items():
                temp = spec["temp_path"]
                size_bytes = temp.stat().st_size
                if size_bytes > VIDEO_SIZE_LIMIT_BYTES:
                    require(spec["attempts"] < VIDEO_MAX_ATTEMPTS,
                            f"{name} exceeds the 90 MB budget after {VIDEO_MAX_ATTEMPTS} attempts. "
                            "Detection/tracking caches are preserved; use a shorter test interval.")
                    new_rate = max(1, int(spec["maxrate"] * min(
                        0.80, 0.85 * VIDEO_SIZE_LIMIT_BYTES / size_bytes)))
                    require(new_rate < spec["maxrate"], "Cannot reduce bitrate further")
                    logger.warning("%s is %.2f MB; retrying at %.2f Mbps without resizing",
                                   name, size_bytes / 1_000_000, new_rate / 1_000_000)
                    spec["maxrate"] = new_rate
                    temp.unlink()
                    retry[name] = spec
                    continue
                result = verify_diagnostic_video(temp, n, fps, spec["size"])
                result.update(crf=VIDEO_CRF, preset=VIDEO_PRESET,
                              maxrate_bps=spec["maxrate"], render_attempts=spec["attempts"],
                              size_limit_bytes=VIDEO_SIZE_LIMIT_BYTES)
                temp.replace(output / name)
                info[name] = result
                logger.info("Verified %s: %dx%d, %.2f MB, %d frames",
                            name, result["width"], result["height"],
                            size_bytes / 1_000_000, result["decoded_frames"])
            pending = retry
    finally:
        for spec in specs.values():
            spec["temp_path"].unlink(missing_ok=True)
    return info


def plot_diagnostics(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = [r["timestamp"] for r in rows]
    fig, axes = plt.subplots(4, 1, figsize=(15, 10), sharex=True)
    for key in BALL_KEYS:
        axes[0].step(t, [r[key] for r in rows], where="post", label=key, alpha=0.8)
    axes[0].legend(loc="upper right")
    axes[0].set_ylabel("Raw candidates")
    status_map = {"missing": 0, "rejected": 1, "initialized": 2, "tracked": 3}
    axes[1].step(t, [status_map[r["ball_status"]] for r in rows], where="post")
    axes[1].set_yticks(list(status_map.values()), list(status_map))
    for ax, coordinate in zip(axes[2:], ("x", "y")):
        for prefix, label, style in (("ball", "Observed", "-"), ("predicted", "Predicted only", "--")):
            ax.plot(t, [r[f"{prefix}_{coordinate}"] if r[f"{prefix}_{coordinate}"] is not None
                        else np.nan for r in rows], style, label=label, linewidth=1)
        ax.set_ylabel(f"Ball {coordinate.upper()} (px)")
        ax.legend(loc="upper right")
    for ax in axes:
        ax.grid(alpha=0.2)
    axes[-1].set_xlabel("Source video timestamp (seconds)")
    fig.tight_layout()
    fig.savefig(output / "tracking_diagnostics.png", dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True,
                        help="Filename under data/raw, or an absolute path (required)")
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--end", type=float, default=None,
                        help="Exclusive end timestamp; default is the whole clip")
    parser.add_argument("--device", required=True,
                        help="Explicit inference device, e.g. mps, cpu, cuda, cuda:0 (required)")
    args = parser.parse_args(argv)
    if not args.video.strip() or not args.device.strip():
        parser.error("--video and --device must not be empty")
    if (not math.isfinite(args.start) or args.start < 0 or
            (args.end is not None and (not math.isfinite(args.end) or args.end <= args.start))):
        parser.error("Require 0 <= start < end (when end is supplied)")

    source = (ROOT / "data" / "raw" / args.video).resolve()
    if not source.is_file():
        parser.error(f"Video not found: {source}")

    ffmpeg = check_encoder()

    # Imports are local so --help works without model dependencies.
    from stage1.video_processor import VideoProcessor
    from stage1.object_detector import ObjectDetector
    from stage1.object_tracker import ObjectTracker

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = TEST_DIR / "outputs" / source.stem / run_id
    output.mkdir(parents=True, exist_ok=False)
    logger = logging.getLogger("cross_view_test")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handlers = [logging.StreamHandler(sys.stdout),
                logging.FileHandler(output / "run.log", encoding="utf-8")]
    for handler in handlers:
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
        logger.addHandler(handler)

    summary = {"run_status": "running", "source_path": str(source),
               "requested_start": args.start, "requested_end": args.end,
               "requested_device": args.device,
               "diagnostic_video_configuration": {
                   "codec": "h264", "encoder": "libx264", "crf": VIDEO_CRF,
                   "preset": VIDEO_PRESET, "pixel_format": "yuv420p",
                   "size_limit_bytes": VIDEO_SIZE_LIMIT_BYTES,
                   "comparison_panel_max_width": COMPARISON_PANEL_MAX_WIDTH,
                   "tracked_video_resolution": "source_with_header",
                   "rate_headroom": VIDEO_RATE_HEADROOM,
                   "max_attempts": VIDEO_MAX_ATTEMPTS,
               }}
    start = time.perf_counter()
    try:
        logger.info("Output: %s", output)
        dump_json(summary, output / "summary.json")
        video = VideoProcessor(source)
        logger.info("Video metadata: %s", video.get_metadata())
        detector = ObjectDetector(model_dir=ROOT / "tracker_pipeline" / "models", device=args.device)
        logger.info("Detector device: %s", detector.device)
        tick = time.perf_counter()
        raw = detector.process_video(video=video, start_time=args.start,
                                     end_time=args.end, progress_every=150)
        detection_seconds = time.perf_counter() - tick
        detector.save_cache(raw, output / "raw_detections.json")
        logger.info("Detection complete: %d frames in %.3fs", len(raw["frames"]), detection_seconds)

        tracker = ObjectTracker()
        tick = time.perf_counter()
        tracked = tracker.process_detections(raw)
        tracking_seconds = time.perf_counter() - tick
        tracker.save_cache(tracked, output / "tracked_detections.json")
        validate(raw, tracked)
        require(detector.load_cache(output / "raw_detections.json") == raw, "Raw cache round-trip failed")
        require(tracker.load_cache(output / "tracked_detections.json") == tracked,
                "Tracking cache round-trip failed")
        logger.info("Tracking complete: %.3fs; alignment and round-trip passed", tracking_seconds)

        statistics, rows = write_diagnostics(raw, tracked, output)
        summary.update(statistics)
        summary.update({
            "metadata": raw["metadata"],
            "device": str(detector.device),
            "detection_configuration": raw["configuration"],
            "tracking_configuration": tracked["configuration"],
            "detection_seconds": detection_seconds,
            "tracking_seconds": tracking_seconds,
            "detection_fps": len(rows) / detection_seconds,
            "tracking_fps": len(rows) / tracking_seconds,
            "cache_validation": "passed",
        })
        dump_json(summary, output / "summary.json")
        plot_diagnostics(rows, output)

        tick = time.perf_counter()
        summary["diagnostic_videos"] = render_videos(video, raw, tracked, output, logger, ffmpeg)
        summary["video_render_and_verify_seconds"] = time.perf_counter() - tick
        summary["total_seconds"] = time.perf_counter() - start
        summary["run_status"] = "complete"
        dump_json(summary, output / "summary.json")
        logger.info("Raw ball candidate coverage: %.2f%%", 100 * summary["raw_ball_candidate_coverage"])
        logger.info("Accepted ball coverage: %.2f%%", 100 * summary["ball_tracking_coverage"])
        logger.info("Person: %.2f%% | Hoop: %.2f%%",
                    100 * summary["person_coverage"], 100 * summary["hoop_coverage"])
        logger.info("Ball statuses: %s", summary["ball_status_counts"])
        logger.info("Longest gap: %d frames", summary["longest_tracked_ball_gap_frames"])
        logger.info("Completed. Results: %s", output)
    except BaseException as exc:
        summary.update(run_status="failed", error=repr(exc))
        dump_json(summary, output / "summary.json")
        logger.exception("Test failed; any completed outputs are preserved.")
        raise
    finally:
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()


if __name__ == "__main__":
    main()
