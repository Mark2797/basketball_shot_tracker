"""Compare five ball association methods on identical Stage 1 detections.

Place in stage1/test/test_tracking_methods/test_tracking_methods.py.
Run from any working directory, for example from the repository root:
    python stage1/test/test_tracking_methods/test_tracking_methods.py --video session_01.mp4 --device mps
    python stage1/test/test_tracking_methods/test_tracking_methods.py --video session_01-2.mp4 --device mps

Each run decodes and detects every frame once, then reruns all five trackers on
one shared set of merged candidates. The production modules are not modified.
Optional --cache PATH bypasses inference and reruns all trackers on that cache.
Requires the project's dependencies, lap (for Ultralytics ByteTrack), and
FFmpeg with libx264. Output videos are H.264 and limited to 90 MB each.
"""
import os

os.environ["ULTRALYTICS_SAFE_LOAD"] = "1"
os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
os.environ["YOLO_AUTOINSTALL"] = "false"

import argparse
import csv
from collections import Counter
from datetime import datetime
from fractions import Fraction
import hashlib
import importlib.metadata
import inspect
import json
import logging
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import cv2
import numpy as np

TEST_DIR = Path(__file__).resolve().parent
STAGE1_DIR = TEST_DIR.parent.parent
ROOT = STAGE1_DIR.parent
sys.path.insert(0, str(ROOT))

METHODS = ("source_only", "distance_60", "distance_100", "kalman", "bytetrack")
LABELS = dict(zip(METHODS, ("Source-first only", "Distance 60 px", "Distance 100 px",
                            "Source-first Kalman", "ByteTrack")))
BALL_KEYS = ("primary_balls", "fallback_balls", "roi_balls")
REFERENCE_SCALE = math.hypot(1920, 1080)
VIDEO_SIZE_LIMIT_BYTES = 90_000_000
VIDEO_CRF = 20
VIDEO_PRESET = "fast"
VIDEO_RATE_HEADROOM = 0.90
VIDEO_MAX_ATTEMPTS = 3
COMPARISON_PANEL_MAX_WIDTH = 1280


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def dump_json(data, path):
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def write_csv(rows, path, fields=None):
    fields = fields or list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def versions():
    result = {"python": sys.version.split()[0]}
    for name in ("ultralytics", "torch", "numpy", "opencv-python", "av", "lap", "matplotlib"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def validate_raw(raw):
    """Check the common input contract before running any method."""
    frames = raw["frames"]
    w, h = raw["metadata"]["width"], raw["metadata"]["height"]
    require(w > 0 and h > 0 and len(frames) > 0, "Empty input or invalid dimensions")
    require(math.isfinite(float(raw["metadata"]["fps"])) and raw["metadata"]["fps"] > 0,
            "A positive source FPS is required for ByteTrack and diagnostic MP4")
    previous = None
    for f in frames:
        t, fid = f["timestamp"], f["frame_id"]
        require(math.isfinite(t) and (previous is None or (
                fid == previous["frame_id"] + 1 and t >= previous["timestamp"])),
                f"Invalid frame sequence at {fid}")
        previous = f
        for key in ("persons", "hoops", *BALL_KEYS):
            for d in f[key]:
                b = d["bbox"]
                require(len(b) == 4 and all(math.isfinite(x) for x in b) and
                        -1e-4 <= b[0] < b[2] <= w + 1e-4 and
                        -1e-4 <= b[1] < b[3] <= h + 1e-4,
                        f"Invalid {key} box at {fid}: {b}")
                require(0 <= d["confidence"] <= 1, f"Invalid confidence at {fid}")
    json.dumps(raw, allow_nan=False)


def source_only(tr, frames, candidates, persons):
    """No temporal association: choose by source count, then person distance."""
    return [tr.ball_record(f, tr.initialize_ball(c, p) if c else None,
                           "initialized" if c else "missing")
            for f, c, p in zip(frames, candidates, persons)]


def distance_tracking(tr, frames, candidates, persons, speed, timeout):
    """Reproduce the Phase 3 distance baseline with actual elapsed time."""
    tr.validate_tracking_inputs(frames, candidates, persons)
    last_box = last_time = None
    records = []
    for f, options, person in zip(frames, candidates, persons):
        t = float(f["timestamp"])
        if last_time is not None and t - last_time > timeout + 1e-9:
            last_box = last_time = None
        chosen = error = None
        if options:
            if last_box is None:
                chosen = tr.initialize_ball(options, person)
            else:
                plausible = [c for c in options if tr.bbox_center_distance(
                    c["bbox"], last_box) <= speed * (t - last_time)]
                if plausible:
                    chosen = min(plausible, key=lambda c: (-c["source_count"],
                                 tr.bbox_center_distance(c["bbox"], last_box)))
                    error = tr.bbox_center_distance(chosen["bbox"], last_box)
        if chosen is not None:
            status = "initialized" if last_box is None else "tracked"
            last_box, last_time = chosen["bbox"].copy(), t
        else:
            status = "rejected" if options else "missing"
        records.append(tr.ball_record(f, chosen, status, association_error=error))
    return records


def byte_components():
    """Use the installed Ultralytics implementation, not a reimplementation."""
    try:
        from ultralytics.engine.results import Boxes
        from ultralytics.trackers.byte_tracker import BYTETracker
        import lap  # noqa: F401 -- fail before running YOLO if dependency is absent
    except ImportError as exc:
        raise RuntimeError("ByteTrack requires the project's Ultralytics installation "
                           "and lap. Install lap in the project venv (python -m pip install lap).") from exc
    return Boxes, BYTETracker


def make_byte_tracker(cls, fps, timeout):
    # Standard Ultralytics scores/matching settings; match the existing short
    # loss timeout approximately in frames. Older releases scale track_buffer
    # internally by frame_rate/30; recent releases take a direct frame count.
    has_rate = "frame_rate" in inspect.signature(cls.__init__).parameters
    config = dict(tracker_type="bytetrack", track_high_thresh=0.25,
                  track_low_thresh=0.10, new_track_thresh=0.25,
                  track_buffer=max(1, round(timeout * (30 if has_rate else fps))),
                  match_thresh=0.8, fuse_score=True)
    args = SimpleNamespace(**config)
    tracker = cls(args, frame_rate=fps) if has_rate else cls(args)
    actual_buffer = getattr(tracker, "max_frames_lost", getattr(tracker, "max_time_lost", None))
    return tracker, {**config, "constructor_frame_rate": fps if has_rate else None,
                     "effective_lost_buffer_frames": actual_buffer,
                     "score_aggregation": "max member confidence (uncalibrated heuristic)",
                     "selection": "retain selected ID while available; otherwise source count, person distance, ID",
                     "output_bbox": "original merged observation, not filtered track box",
                     "timing": "one tracker update per source frame; nominal FPS for buffer"}


def byte_update(tracker, Boxes, options, shape):
    """Convert merged candidates to NumPy-backed Ultralytics Boxes.

    The returned detection index is essential: use the same observed bbox as
    other methods, not ByteTrack's filtered estimate. Fail on unexpected API
    output rather than silently assigning the wrong candidate.
    """
    data = np.asarray([c["bbox"] + [c["byte_score"], 0.0] for c in options],
                      dtype=np.float32).reshape(-1, 6)
    boxes = Boxes(data, orig_shape=shape)
    output = np.asarray(tracker.update(boxes))
    if output.size == 0:
        return []
    require(output.ndim == 2 and output.shape[1] == 8 and np.isfinite(output).all(),
            f"Unsupported BYTETracker output shape or values: {output.shape}")
    result = []
    for row in output:
        idx, tid = int(row[7]), int(row[4])
        require(idx == row[7] and 0 <= idx < len(options) and tid == row[4] and tid > 0,
                f"Invalid ByteTrack detection index/ID: {row.tolist()}")
        require(abs(float(row[5]) - options[idx]["byte_score"]) < 1e-5 and row[6] == 0,
                "ByteTrack detection index/score mismatch; inspect installed tracker API")
        result.append({"candidate_id": idx, "track_id": tid,
                       "native_bbox": row[:4].astype(float).tolist(), "score": float(row[5])})
    require(len({r["track_id"] for r in result}) == len(result) and
            len({r["candidate_id"] for r in result}) == len(result),
            "Duplicate ByteTrack output IDs or candidate indices")
    return result


def byte_preflight(Boxes, cls):
    """Smoke-test initialization, original detection indices, and empty updates."""
    tracker, _ = make_byte_tracker(cls, 30, 10 / 30)
    opts = [{"bbox": [5., 5., 15., 15.], "byte_score": .16},
            {"bbox": [70., 70., 90., 90.], "byte_score": .91}]
    first = byte_update(tracker, Boxes, opts, (100, 100))
    require(len(first) == 1 and first[0]["candidate_id"] == 1,
            "ByteTrack preflight failed: high-confidence detection index was not preserved")
    opts[1] = {"bbox": [71., 71., 91., 91.], "byte_score": .20}
    second = byte_update(tracker, Boxes, opts, (100, 100))
    require(any(r["candidate_id"] == 1 and r["track_id"] == first[0]["track_id"] for r in second),
            "ByteTrack preflight failed: low-confidence association")
    require(not byte_update(tracker, Boxes, [], (100, 100)),
            "ByteTrack preflight failed: empty detections produced an observation")


def run_byte(tr, frames, candidates, persons, fps, timeout, shape, Boxes, cls):
    tracker, config = make_byte_tracker(cls, fps, timeout)
    records = []
    preferred = None
    last_time = None
    for f, options, person in zip(frames, candidates, persons):
        t = f["timestamp"]
        if last_time is not None and t - last_time > timeout + 1e-9:
            preferred = last_time = None
        active = byte_update(tracker, Boxes, options, shape)
        winner = None
        if active:
            winner = min(active, key=lambda a: (
                a["track_id"] != preferred,
                -options[a["candidate_id"]]["source_count"],
                tr.bbox_center_distance(options[a["candidate_id"]]["bbox"], person["bbox"])
                if person is not None else 0.0,
                a["track_id"]))
        chosen = options[winner["candidate_id"]] if winner else None
        if winner:
            status = "tracked" if winner["track_id"] == preferred else "initialized"
            preferred, last_time = winner["track_id"], t
        else:
            status = "rejected" if options else "missing"
        record = tr.ball_record(f, chosen, status)
        record.update(track_id=winner["track_id"] if winner else None,
                      byte_native_bbox=winner["native_bbox"] if winner else None,
                      byte_active_tracks=active)
        records.append(record)
    return records, config


def selected_index(record, options):
    if record["bbox"] is None:
        return None
    matches = [i for i, c in enumerate(options) if c["bbox"] == record["bbox"]
               and c["sources"] == record["sources"]]
    require(len(matches) == 1, f"Output is not uniquely mapped to a shared observation: {record}")
    return matches[0]


def compare(raw, tr, Boxes, cls, logger):
    """Build shared input once; run each algorithm from an empty state."""
    frames = raw["frames"]
    w, h = raw["metadata"]["width"], raw["metadata"]["height"]
    fps, scale = float(raw["metadata"]["fps"]), math.hypot(w, h)
    production = tr.ObjectTracker()
    cfg = production.configuration
    timeout = cfg["ball_max_missing_seconds"]
    persons = [tr.select_person(f["persons"]) for f in frames]
    hoops = tr.localize_hoops(frames, smooth_seconds=cfg["hoop_smooth_seconds"],
                            max_missing_seconds=cfg["hoop_max_missing_seconds"],
                            max_distance=cfg["hoop_max_distance"])
    tick = time.perf_counter()
    candidates = [tr.merge_ball_candidates(tr.combine_ball_candidates(f),
                    iou_threshold=cfg["ball_duplicate_iou"],
                    normalized_distance_threshold=cfg["ball_duplicate_normalized_distance"],
                    size_similarity_threshold=cfg["ball_duplicate_size_similarity"]) for f in frames]
    for options in candidates:
        for c in options:
            c["byte_score"] = max(d["confidence"] for d in c["members"])
    merge_seconds = time.perf_counter() - tick
    # Scores are added only for ByteTrack. Other methods keep the original
    # source-count policy; no cross-model calibration is claimed.
    results, timings = {}, {}
    configs = {
        "source_only": {"association": "source count, then person distance; independent frames"},
        "distance_60": {"reference_px_per_frame": 60, "speed_px_per_second": 60*30*scale/REFERENCE_SCALE,
                        "max_missing_seconds": timeout},
        "distance_100": {"reference_px_per_frame": 100, "speed_px_per_second": 100*30*scale/REFERENCE_SCALE,
                         "max_missing_seconds": timeout},
        "kalman": dict(cfg),
    }
    for method in METHODS:
        tick = time.perf_counter()
        if method == "source_only":
            records = source_only(tr, frames, candidates, persons)
        elif method.startswith("distance_"):
            records = distance_tracking(tr, frames, candidates, persons,
                                        configs[method]["speed_px_per_second"], timeout)
        elif method == "kalman":
            records = tr.track_ball_kalman(frames, candidates, persons, image_scale=scale,
                        measurement_std=cfg["ball_measurement_std"], accel_noise=cfg["ball_accel_noise"],
                        initial_velocity_std=cfg["ball_initial_velocity_std"], gate_d2=cfg["ball_gate_d2"],
                        max_missing_seconds=timeout)
        else:
            records, configs[method] = run_byte(tr, frames, candidates, persons, fps,
                                                timeout, (h, w), Boxes, cls)
        timings[method] = time.perf_counter() - tick
        require(len(records) == len(frames), f"{method}: incorrect output length")
        for f, r, options in zip(frames, records, candidates):
            require(r["frame_id"] == f["frame_id"] and r["timestamp"] == f["timestamp"],
                    f"{method}: frame alignment failure")
            r["candidate_id"] = selected_index(r, options)
            require((r["bbox"] is None) == (r["status"] in ("missing", "rejected")),
                    f"{method}: bbox/status mismatch")
            require((r["status"] == "missing") == (not options), f"{method}: missing status mismatch")
        results[method] = records
        logger.info("%s: %d/%d accepted in %.3fs", method,
                    sum(r["bbox"] is not None for r in records), len(frames), timings[method])
    # Regression check against the unchanged production implementation.
    reference = production.process_detections(raw)["frames"]
    require(all({k:v for k,v in r.items() if k != "candidate_id"} == expected["ball"]
                and p == expected["person"] and h == expected["hoop"]
                for r,p,h,expected in zip(results["kalman"],persons,hoops,reference)),
            "Shared-input Kalman does not reproduce production ObjectTracker")
    return persons, hoops, candidates, results, configs, timings, merge_seconds


def longest_gap(records):
    longest = current = 0
    for r in records:
        current = current + 1 if r["bbox"] is None else 0
        longest = max(longest, current)
    return longest


def analyze(frames, persons, candidates, results, timings, output):
    """Report coverage and disagreements, not ground-truth accuracy."""
    n = len(frames)
    candidate_frames = sum(bool(c) for c in candidates)
    person_frames = sum(p is not None for p in persons)
    stats = {}
    for m in METHODS:
        rr = results[m]
        counts = Counter(r["status"] for r in rr)
        accepted = sum(r["bbox"] is not None for r in rr)
        with_person = sum(p is not None and r["bbox"] is not None for p,r in zip(persons,rr))
        stats[m] = {"accepted_frames": accepted, "coverage": accepted/n,
                    "accepted_when_person_detected": with_person,
                    "coverage_when_person_detected": with_person/person_frames if person_frames else None,
                    "status_counts": dict(counts), "rejected_given_candidates": counts["rejected"]/candidate_frames if candidate_frames else None,
                    "longest_unavailable_gap_frames": longest_gap(rr),
                    "association_seconds": timings[m],
                    "association_fps": n/timings[m] if timings[m] > 0 else None}
        if m == "bytetrack":
            ids = [r["track_id"] for r in rr if r["track_id"] is not None]
            stats[m].update(selected_distinct_ids=len(set(ids)),
                            selected_id_changes=sum(a!=b for a,b in zip(ids,ids[1:])),
                            frames_with_multiple_active_tracks=sum(len(r["byte_active_tracks"])>1 for r in rr))
    pairs = []
    for i,a in enumerate(METHODS):
        for b in METHODS[i+1:]:
            x,y = [r["candidate_id"] for r in results[a]], [r["candidate_id"] for r in results[b]]
            pairs.append({"method_a":a,"method_b":b,"same_observation":sum(u==v and u is not None for u,v in zip(x,y)),
                          "both_unavailable":sum(u is None and v is None for u,v in zip(x,y)),
                          "a_only":sum(u is not None and v is None for u,v in zip(x,y)),
                          "b_only":sum(u is None and v is not None for u,v in zip(x,y)),
                          "different_observations":sum(u is not None and v is not None and u!=v for u,v in zip(x,y)),
                          "disagreement_frames":sum(u!=v for u,v in zip(x,y)),
                          "agreement_fraction":sum(u==v for u,v in zip(x,y))/n})
    write_csv(pairs, output/"pairwise_comparison.csv")
    rows=[]
    for i,(f,p,options) in enumerate(zip(frames,persons,candidates)):
        row={"frame_id":f["frame_id"],"timestamp":f["timestamp"],"person_detected":p is not None,
             "raw_candidate_count":sum(len(f[k]) for k in BALL_KEYS),"merged_candidate_count":len(options)}
        ids=[]
        for m in METHODS:
            r=results[m][i]; cid=r["candidate_id"]; ids.append(cid)
            row.update({f"{m}_candidate_id":cid,f"{m}_status":r["status"],
                        f"{m}_bbox":json.dumps(r["bbox"]),f"{m}_source_count":r["source_count"]})
        row["bytetrack_track_id"]=results["bytetrack"][i]["track_id"]
        row["bytetrack_active_count"]=len(results["bytetrack"][i]["byte_active_tracks"])
        row["disagreement"]=len(set(ids))>1
        rows.append(row)
    write_csv(rows,output/"frame_comparison.csv")
    diffs=[r for r in rows if r["disagreement"]]
    write_csv(diffs,output/"disagreement_frames.csv",list(rows[0]))
    review=[{**r,"true_candidate_id":"","ball_visible":"","notes":""} for r in diffs]
    write_csv(review,output/"disagreement_review_template.csv",list(rows[0])+["true_candidate_id","ball_visible","notes"])
    return {"frames":n,"raw_candidate_frames":candidate_frames,"raw_candidate_coverage":candidate_frames/n,
            "person_detected_frames":person_frames,"multiple_merged_candidate_frames":sum(len(c)>1 for c in candidates),
            "disagreement_frames_any_method":len(diffs),"methods":stats,"pairwise":pairs,
            "evaluation_note":"Coverage/agreement are not accuracy. Review candidate IDs against the source video; shared errors are possible."}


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




def draw_box(image, box, scale, color, label):
    if box is None:
        return
    x1,y1,x2,y2 = [round(v*scale) for v in box]
    cv2.rectangle(image,(x1,y1),(x2,y2),color,2)
    cv2.putText(image,label,(max(0,x1),max(15,y1-4)),cv2.FONT_HERSHEY_SIMPLEX,
                .52,color,1,cv2.LINE_AA)


def panel(image, person, hoop, options, record, scale, label, frame, disagreement):
    img=image.copy()
    if person is not None:
        draw_box(img,person["bbox"],scale,(255,150,0),"person")
    draw_box(img,hoop["bbox"],scale,(255,0,255),"hoop")
    if record is None:
        for cid,c in enumerate(options):
            draw_box(img,c["bbox"],scale,(0,220,255),f'C{cid} / {c["source_count"]} passes')
        detail=f"{len(options)} merged candidates"
    else:
        pred=record["predicted_center"]
        if pred is not None:
            px,py=[round(v*scale) for v in pred]
            if 0<=px<img.shape[1] and 0<=py<img.shape[0]:
                cv2.drawMarker(img,(px,py),(0,165,255),cv2.MARKER_CROSS,16,2)
        cid=record["candidate_id"]
        draw_box(img,record["bbox"],scale,(0,255,0),f'C{cid} / {record["source_count"]} passes')
        detail=f'{record["status"]} | candidate: {cid if cid is not None else "none"}'
        if "track_id" in record:
            detail+=f' | ID: {record["track_id"]} | active: {len(record["byte_active_tracks"])}'
    band=np.zeros((66,img.shape[1],3),dtype=np.uint8)
    color=(0,200,255) if disagreement else (255,255,255)
    cv2.putText(band,f'{label} | Frame {frame["frame_id"]} | {frame["timestamp"]:.3f}s',
                (10,24),cv2.FONT_HERSHEY_SIMPLEX,.63,color,1,cv2.LINE_AA)
    cv2.putText(band,detail+(' | DISAGREEMENT' if disagreement else ''),(10,48),
                cv2.FONT_HERSHEY_SIMPLEX,.57,color,1,cv2.LINE_AA)
    return np.vstack((band,img))


def render_pass(video,raw,persons,hoops,candidates,results,temp,fps,maxrate,ffmpeg,logger):
    writer=None
    count=0
    try:
        for sample in video.frames(start_time=raw["start_time"],end_time=raw["end_time"]):
            require(count<len(raw["frames"]),"Video has more frames than cache")
            f=raw["frames"][count]
            require(sample["frame_id"]==f["frame_id"] and abs(sample["timestamp"]-f["timestamp"])<=1e-6,
                    f'Video/cache mismatch at {f["frame_id"]}')
            img=sample["image"]
            require(img.shape[:2]==(raw["metadata"]["height"],raw["metadata"]["width"]),"Video dimensions mismatch")
            scale=min(1.0,COMPARISON_PANEL_MAX_WIDTH/img.shape[1])
            small=cv2.resize(img,(max(1,round(img.shape[1]*scale)),max(1,round(img.shape[0]*scale))))
            rr=[results[m][count] for m in METHODS]
            disagreement=len({r["candidate_id"] for r in rr})>1
            args=(small,persons[count],hoops[count],candidates[count])
            panels=[panel(*args,None,scale,"Shared merged candidates",f,disagreement)]
            panels.extend(panel(*args,r,scale,LABELS[m],f,disagreement) for m,r in zip(METHODS,rr))
            mosaic=even_pad(np.vstack((np.hstack(panels[:3]),np.hstack(panels[3:]))))
            if writer is None:
                size=(mosaic.shape[1],mosaic.shape[0])
                writer=H264Writer(ffmpeg,temp,fps,size,maxrate)
            writer.write(mosaic)
            count+=1
            if count%150==0:
                logger.info("Rendered %d/%d frames",count,len(raw["frames"]))
        require(count==len(raw["frames"]) and writer is not None,"Video/cache frame count mismatch")
        completed=writer
        writer=None
        completed.close()
        return size
    finally:
        if writer is not None:
            writer.abort()


def render_comparison(video,raw,persons,hoops,candidates,results,output,ffmpeg,logger):
    fps=float(raw["metadata"]["fps"])
    count=len(raw["frames"])
    maxrate=max(1,int(VIDEO_SIZE_LIMIT_BYTES*8*VIDEO_RATE_HEADROOM/(count/fps)))
    temp=output/".tracking_comparison.tmp.mp4"
    try:
        for attempt in range(1,VIDEO_MAX_ATTEMPTS+1):
            logger.info("Encoding comparison (attempt %d), cap %.2f Mbps",attempt,maxrate/1e6)
            size=render_pass(video,raw,persons,hoops,candidates,results,temp,fps,maxrate,ffmpeg,logger)
            nbytes=temp.stat().st_size
            if nbytes<=VIDEO_SIZE_LIMIT_BYTES:
                info=verify_diagnostic_video(temp,count,fps,size)
                temp.replace(output/"tracking_comparison.mp4")
                return {**info,"crf":VIDEO_CRF,"preset":VIDEO_PRESET,"maxrate_bps":maxrate,
                        "render_attempts":attempt,"size_limit_bytes":VIDEO_SIZE_LIMIT_BYTES,
                        "panel_max_width":COMPARISON_PANEL_MAX_WIDTH,"layout":"3 columns x 2 rows"}
            maxrate=max(1,int(maxrate*min(.8,.85*VIDEO_SIZE_LIMIT_BYTES/nbytes)))
            temp.unlink()
        raise RuntimeError("Comparison MP4 still exceeds the 90 MB limit; no oversized MP4 was published. JSON/CSV outputs are preserved.")
    finally:
        temp.unlink(missing_ok=True)


def plot_results(frames,results,summary,output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t=[f["timestamp"] for f in frames]
    fig,axes=plt.subplots(3,1,figsize=(15,10),constrained_layout=True)
    axes[0].bar([LABELS[m] for m in METHODS],[100*summary["methods"][m]["coverage"] for m in METHODS])
    axes[0].set_ylim(0,100); axes[0].set_ylabel("Accepted coverage (%)")
    axes[0].tick_params(axis="x",labelrotation=10)
    for ax,dim in zip(axes[1:],[0,1]):
        for m in METHODS:
            center=[np.nan if r["bbox"] is None else (r["bbox"][dim]+r["bbox"][dim+2])/2 for r in results[m]]
            ax.plot(t,center,label=LABELS[m],linewidth=.9,alpha=.8)
        ax.set_ylabel("Ball "+"XY"[dim]+" (px)");ax.grid(alpha=.2)
    axes[1].legend(ncol=3,fontsize=8);axes[2].set_xlabel("Source timestamp (s)")
    fig.suptitle("Tracking comparison — coverage is not accuracy")
    fig.savefig(output/"tracking_diagnostics.png",dpi=150)
    plt.close(fig)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video",required=True,help="Filename under data/raw or absolute path")
    parser.add_argument("--device",required=True,help="Inference device: mps, cpu, cuda, cuda:0")
    parser.add_argument("--start",type=float,default=0.)
    parser.add_argument("--end",type=float,default=None,help="Exclusive end timestamp; default whole video")
    parser.add_argument("--cache",type=Path,help="Optional existing raw_detections.json; all tracking methods rerun")
    args=parser.parse_args(argv)
    if not args.video.strip() or not args.device.strip():
        parser.error("--video and --device must be nonempty")
    if not math.isfinite(args.start) or args.start<0 or (args.end is not None and
            (not math.isfinite(args.end) or args.end<=args.start)):
        parser.error("Require 0 <= start < end")
    source=(ROOT/"data"/"raw"/args.video).resolve()
    if not source.is_file():
        parser.error(f"Video not found: {source}")
    ffmpeg=check_encoder()
    from stage1.video_processor import VideoProcessor
    from stage1.object_detector import ObjectDetector
    from stage1 import object_tracker as tr
    # Create the run log before checking the tracker API.
    output=TEST_DIR/"outputs"/source.stem/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True,exist_ok=False)
    logger=logging.getLogger("tracking_methods")
    logger.setLevel(logging.INFO);logger.propagate=False
    handlers=[logging.StreamHandler(sys.stdout),logging.FileHandler(output/"run.log",encoding="utf-8")]
    for handler in handlers:
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"));logger.addHandler(handler)
    start=time.perf_counter()
    summary={"run_status":"running","requested_device":args.device,"source_path":str(source),
             "start_time":args.start,"end_time":args.end,"versions":versions(),
             "byte_preflight":"pending","method_order":list(METHODS),
             "input_mode":"cache" if args.cache else "fresh_shared_inference"}
    try:
        dump_json(summary,output/"summary.json")
        logger.info("Output: %s",output)
        # Preflight takes place before any expensive YOLO inference.
        try:
            Boxes,cls=byte_components()
            byte_preflight(Boxes,cls)
        except Exception:
            summary["byte_preflight"]="failed"
            raise
        summary["byte_preflight"]="passed"
        logger.info("ByteTrack API preflight passed")
        video=VideoProcessor(source)
        metadata=video.get_metadata()
        summary.update(source_sha256=sha256(source),metadata=metadata)
        summary["production_module_sha256"]={name:sha256(STAGE1_DIR/name) for name in
                         ("video_processor.py","object_detector.py","object_tracker.py")}
        if args.cache:
            raw=ObjectDetector.load_cache(args.cache)
            require(raw["metadata"]==metadata,"Cache metadata differs from source video")
            require(raw["start_time"]==args.start and raw["end_time"]==args.end,
                    "Cache interval differs from requested interval; pass matching --start/--end")
            summary.update(input_cache=str(args.cache.resolve()),input_cache_sha256=sha256(args.cache),
                           detection_seconds=None,actual_inference_device=None,
                           cache_note="Metadata and decoded frame timestamps checked; legacy cache has no source hash, so content identity is not proven.")
        else:
            detector=ObjectDetector(model_dir=ROOT / "tracker_pipeline" / "models",device=args.device)
            summary["actual_inference_device"]=str(detector.device)
            summary["model_sha256"]={name:sha256(ROOT / "tracker_pipeline" / "models"/name) for name in ("yolo11m.pt","basketball_yolov8.pt")}
            tick=time.perf_counter()
            raw=detector.process_video(video=video,start_time=args.start,end_time=args.end,progress_every=150)
            summary["detection_seconds"]=time.perf_counter()-tick
        validate_raw(raw)
        raw_path=output/"raw_detections.json"
        dump_json(raw,raw_path)
        summary.update(raw_cache_sha256=sha256(raw_path),detection_configuration=raw["configuration"])
        persons,hoops,candidates,results,configs,timings,merge_seconds=compare(raw,tr,Boxes,cls,logger)
        merged={"metadata":metadata,"frames":[{"frame_id":f["frame_id"],"timestamp":f["timestamp"],
                 "person":p,"hoop":h,"candidates":[{"candidate_id":i,**c} for i,c in enumerate(options)]}
                 for f,p,h,options in zip(raw["frames"],persons,hoops,candidates)]}
        merged_path=output/"merged_candidates.json"
        dump_json(merged,merged_path)
        comparison={"metadata":metadata,"start_time":raw["start_time"],"end_time":raw["end_time"],
                    "configurations":configs,"frames":[{"frame_id":f["frame_id"],"timestamp":f["timestamp"],
                    "person":persons[i],"hoop":hoops[i],"methods":{m:results[m][i] for m in METHODS}}
                    for i,f in enumerate(raw["frames"])]}
        comparison_path=output/"tracking_results.json"
        dump_json(comparison,comparison_path)
        for path,payload in [(raw_path,raw),(merged_path,merged),(comparison_path,comparison)]:
            require(json.loads(path.read_text(encoding="utf-8"))==payload,f"JSON round-trip failed: {path.name}")
        summary.update(analyze(raw["frames"],persons,candidates,results,timings,output))
        summary.update(configurations=configs,merge_seconds=merge_seconds,
                       merged_cache_sha256=sha256(merged_path),production_kalman_regression="passed",
                       cache_validation="passed",timing_note="Association timing excludes shared merging, detector, encoding, and regression check.")
        dump_json(summary,output/"summary.json")
        plot_results(raw["frames"],results,summary,output)
        tick=time.perf_counter()
        summary["diagnostic_video"]=render_comparison(video,raw,persons,hoops,candidates,results,output,ffmpeg,logger)
        summary["render_and_verify_seconds"]=time.perf_counter()-tick
        summary["total_seconds"]=time.perf_counter()-start
        # All final files, not only MP4, must be below GitHub's per-file limit.
        oversized=[p.name for p in output.iterdir() if p.is_file() and p.stat().st_size>100*1024**2]
        require(not oversized,f"Other artifacts exceed GitHub's 100 MiB limit: {oversized}")
        summary["run_status"]="complete"
        dump_json(summary,output/"summary.json")
        logger.info("Complete: %s | %d disagreement frames",output,summary["disagreement_frames_any_method"])
    except BaseException as exc:
        summary.update(run_status="failed",error=repr(exc))
        dump_json(summary,output/"summary.json")
        logger.exception("Comparison failed; completed artifacts are retained.")
        raise
    finally:
        for handler in handlers:
            logger.removeHandler(handler);handler.close()


if __name__=="__main__":
    main()
