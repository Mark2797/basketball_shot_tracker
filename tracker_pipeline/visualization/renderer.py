"""PTS-based offline rendering from immutable Stage 1/2 evidence."""

import hashlib
import json
import math
import os
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..stage2.outcome_report import OUTCOME_COLORS, extrapolated, joined_shots, read_outcomes

FPS = 30
SIZE = (1920, 1080)
BG = (16, 23, 37)
TEXT = (235, 241, 250)
MUTED = (158, 174, 196)
ACTIVE = (255, 164, 56)
PAST = (85, 123, 155)
COURT = (1264, 210, 624)
PENDING = (77, 89, 111)
OUTCOME_RGB = {name: color[::-1] for name, color in OUTCOME_COLORS.items()}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_range(start, end, duration=None):
    if not math.isfinite(start) or start < 0 or (end is not None and (
            not math.isfinite(end) or end <= start)):
        raise ValueError("Times must be finite and satisfy 0 <= start < end")
    if duration is not None:
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("Invalid source duration")
        end = duration if end is None else end
        if start >= end or end > duration:
            raise ValueError("Requested range exceeds source duration")
    return end


def frame_count(start, end):
    return max(1, math.ceil((end - start) * FPS - 1e-9))


def trigger_index(release, start):
    return math.ceil((release - start) * FPS - 1e-9)


def visible_shots(shots, source_time):
    return [s for s in shots if s["release"]["source_timestamp"] <= source_time + 1e-9]


def load_inputs(video, session, projection_path):
    root = Path(session) / "shot_detection"
    manifest_path = root / "stage1_manifest.json"
    manifest = read(manifest_path)
    projection = read(projection_path)
    mid = Path(session) / "tracking"
    if not (mid / "tracked_detections.json").is_file():
        raise ValueError("Full-video tracking is required: missing tracking/tracked_detections.json")
    run = read(mid / "run.json")
    tracked = read(mid / "tracked_detections.json")
    if manifest.get("schema_version") != "1.0" or projection.get("schema_version") != "1.0":
        raise ValueError("Expected Stage 1/2 schema 1.0")
    source_hash = digest(video)
    if (source_hash != manifest.get("source_sha256") or
            source_hash != projection.get("source_video_sha256") or
            source_hash != run.get("source_sha256") or run.get("status") != "completed"):
        raise ValueError("Source video, completed Stage 1 run and projection do not match")
    if projection.get("source_manifest_sha256") != digest(manifest_path):
        raise ValueError("Projection does not match the exact Stage 1 manifest")
    if tracked.get("metadata") != manifest["metadata"] or run.get("metadata") != manifest["metadata"]:
        raise ValueError("Tracking/run metadata does not match Stage 1 manifest")
    records = tracked["frames"]
    if not records:
        raise ValueError("Full-video tracking is empty")
    times = [r["timestamp"] for r in records]
    if any(not math.isfinite(t) for t in times) or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("Tracking timestamps must be finite and strictly increasing")
    if any(r["frame_id"] != i for i, r in enumerate(records)):
        raise ValueError("Full-video tracking has missing or unordered source frame IDs")
    # Stage 1 may report an approximate total_frames for VFR input. The decoded
    # frame count and PTS are checked against these records during rendering.
    expected = {s["shot_id"]: s for s in manifest["shots"]}
    ids = [s["shot_id"] for s in projection["shots"]]
    if len(ids) != len(set(ids)) or set(ids) != set(expected):
        raise ValueError("Projection must include every retained Stage 1 shot exactly once")
    from ..stage2.court_model import template_spec
    spec = template_spec(projection["court_model"])
    if projection.get("coordinate_fields") != spec["fields"]:
        raise ValueError("Projection coordinate fields do not match its court template")
    for shot in projection["shots"]:
        original = expected[shot["shot_id"]]
        if shot.get("release") != original.get("release") or shot.get("localization_status") != original.get("localization_status"):
            raise ValueError("Projection shot timing/status differs from Stage 1")
        release = shot["release"]["source_timestamp"]
        if not math.isfinite(release) or not 0 <= release < manifest["metadata"]["duration_seconds"]:
            raise ValueError("Invalid release timestamp")
        values = [shot.get(k) for k in spec["fields"]]
        if any(v is None for v in values) and not all(v is None for v in values):
            raise ValueError("Court coordinates must both be present or both null")
        if any(v is not None and not math.isfinite(v) for v in values):
            raise ValueError("Court coordinates must be finite")
    return manifest, projection, records, spec


def font(size):
    for path in ("/System/Library/Fonts/Supplemental/Arial.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def marker_xy(shot, spec):
    values = [shot.get(k) for k in spec["fields"]]
    if any(v is None for v in values):
        return None
    point = spec["point"](*values)
    if not (0 <= point[0] < 1000 and 0 <= point[1] < 1000):
        return None
    x, y, size = COURT
    return x + point[0] * size / 1000, y + point[1] * size / 1000


def outcome_marker(draw, x, y, label, outside=False, size=9):
    color = OUTCOME_RGB.get(label, PENDING)
    box = (x - size, y - size, x + size, y + size)
    paper = (248, 248, 248)
    if label == "miss":
        for line in ((x - size, y - size, x + size, y + size), (x - size, y + size, x + size, y - size)):
            draw.line(line, fill=paper, width=6)
            draw.line(line, fill=color, width=3)
    elif label == "unknown":
        draw.rectangle(box, fill=paper, outline=color, width=3)
    else:
        draw.ellipse(box, fill=paper, outline=color, width=3 if label == "make" else 2)
        if label == "pending":
            draw.line((x - size // 2, y, x + size // 2, y), fill=color, width=2)
    if outside:
        radius = size + 5
        boundary = (x - radius, y - radius, x + radius, y + radius)
        for start in range(0, 360, 60):
            draw.arc(boundary, start, start + 35, fill=BG, width=1)
    return color


def draw_outcome_legend(draw, x, y, text_font):
    for offset, label in ((8, "pending"), (141, "make"), (239, "miss"), (329, "unknown")):
        outcome_marker(draw, x + offset, y + 10, label, size=7)
        draw.text((x + offset + 15, y), label.capitalize(), font=text_font, fill=TEXT)


class Composer:
    def __init__(self, spec, projection, shots, start, end, diagnostics=None, *, show_outcomes=False):
        self.spec, self.projection, self.shots = spec, projection, shots
        self.start, self.end = start, end
        self.diagnostics = diagnostics
        self.show_outcomes = show_outcomes
        self.court = Image.fromarray(spec["image"](False)[:, :, ::-1]).resize(
            (COURT[2], COURT[2]), Image.Resampling.LANCZOS)
        self.fonts = {s: font(s) for s in (18, 22, 23, 28, 40)}

    def render(self, source, record, index):
        now = self.start + index / FPS
        canvas = Image.new("RGB", SIZE, BG)
        draw = ImageDraw.Draw(canvas)
        draw.text((32, 35), "BASKETBALL / TRACKING + COURT", font=self.fonts[40], fill=TEXT)
        draw.text((32, 97), f"{self.projection['session']}  |  Source {now:.3f}s", font=self.fonts[23], fill=MUTED)
        draw.text((32, 163), "SOURCE VIDEO / SAVED TRACKING", font=self.fonts[22], fill=TEXT)
        draw.text((1264, 163), "COURT / SHOT LOCATIONS", font=self.fonts[22], fill=TEXT)
        # Fit inside 1200 x 675, without stretching or cropping original pixels.
        scale = min(1200 / source.width, 675 / source.height)
        width, height = round(source.width * scale), round(source.height * scale)
        ox, oy = 32 + (1200 - width) // 2, 210 + (675 - height) // 2
        canvas.paste(source.resize((width, height), Image.Resampling.BILINEAR), (ox, oy))
        labels = []
        for key, color in (("person", (84, 222, 135)), ("hoop", (103, 183, 255)), ("ball", ACTIVE)):
            value = record.get(key)
            box = value.get("bbox") if value else None
            if box is None:
                continue
            coords = np.asarray(box, dtype=float)
            if coords.shape != (4,) or not np.isfinite(coords).all():
                raise ValueError(f"Invalid saved {key} box")
            coords[[0, 2]] = np.clip(coords[[0, 2]], 0, source.width)
            coords[[1, 3]] = np.clip(coords[[1, 3]], 0, source.height)
            x1, y1, x2, y2 = coords * scale + [ox, oy, ox, oy]
            if x2 <= x1 or y2 <= y1:
                continue
            draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
            text_width = draw.textlength(key, font=self.fonts[18]) + 4
            positions = ((x1, y1-24), (x2+4, y1-24),
                         (x1-text_width-4, y1-24), (x1, y2+2))
            for lx, ly in positions:
                rect = (lx, ly, lx+text_width, ly+24)
                if lx < ox or ly < oy or rect[2] > ox+width or rect[3] > oy+height:
                    continue
                if any(rect[0] < r[2] and rect[2] > r[0] and rect[1] < r[3] and rect[3] > r[1] for r in labels):
                    continue
                draw.text((lx, ly), key, font=self.fonts[18], fill=color, stroke_width=1, stroke_fill=BG)
                labels.append(rect)
                break
        canvas.paste(self.court, COURT[:2])
        shown = visible_shots(self.shots, now)
        marker_bounds = []
        for shot in shown:
            xy = marker_xy(shot, self.spec)
            if xy is not None:
                x, y = xy
                marker_bounds.append((x-15, y-15, x+15, y+15))
        court_labels = []
        unavailable = 0
        for shot in shown:
            xy = marker_xy(shot, self.spec)
            if xy is None:
                unavailable += 1
                continue
            x, y = xy
            color = ACTIVE if now - shot["release"]["source_timestamp"] < 1 else PAST
            if self.show_outcomes:
                label = shot["outcome"]["label"] if now + 1e-9 >= shot["outcome_time_s"] else "pending"
                color = outcome_marker(draw, x, y, label, extrapolated(shot))
            elif extrapolated(shot):
                draw.polygon([(x, y-14), (x+14, y), (x, y+14), (x-14, y)], fill=color, outline=BG)
            else:
                draw.ellipse((x-11, y-11, x+11, y+11), fill=color, outline=BG, width=2)
            uncertain = shot.get("localization_status") == "uncertain"
            if uncertain and not self.show_outcomes:
                draw.text((x-5, y-12), "?", font=self.fonts[22], fill=TEXT, stroke_width=1, stroke_fill=BG)
            label = str(shot["shot_id"]) + ("?" if uncertain and self.show_outcomes else "")
            label_width = draw.textlength(label, font=self.fonts[22])
            candidates = [(lx, y+dy) for dy in (-15, -43, 13, -71, 41, -99, 69)
                          for lx in (x+17, x-label_width-17)]
            lx, ly = candidates[0]
            for cx, cy in candidates:
                rect = (cx-2, cy, cx+label_width+2, cy+26)
                if not (COURT[0] <= rect[0] and rect[2] < COURT[0]+COURT[2]
                        and COURT[1] <= rect[1] and rect[3] < COURT[1]+COURT[2]):
                    continue
                if any(rect[0] < r[2] and rect[2] > r[0] and rect[1] < r[3] and rect[3] > r[1]
                       for r in marker_bounds + court_labels):
                    continue
                lx, ly = cx, cy
                court_labels.append(rect)
                break
            lx = min(max(lx, COURT[0]+2), COURT[0]+COURT[2]-label_width-2)
            ly = min(max(ly, COURT[1]), COURT[1]+COURT[2]-28)
            if abs(ly-y) > 30:
                draw.line((x, y, lx+label_width/2, ly+13), fill=color, width=1)
            draw.text((lx, ly), label, font=self.fonts[22], fill=BG, stroke_width=1, stroke_fill=(248, 248, 248))
        if self.show_outcomes:
            draw_outcome_legend(draw, 1264, 852, self.fonts[22])
            draw.text((1264, 888), "Dashed ring: extrapolated | ?: uncertain", font=self.fonts[22], fill=MUTED)
        else:
            draw.text((1264, 852), "Orange: first second | Blue: earlier", font=self.fonts[22], fill=TEXT)
            draw.text((1264, 888), "Diamond: extrapolated | ?: uncertain", font=self.fonts[22], fill=MUTED)
        draw.text((32, 912), "Green: person   Blue: hoop   Orange: observed ball", font=self.fonts[23], fill=TEXT)
        draw.text((32, 952), f"Shots released: {len(shown)} / {len(self.shots)}  |  No drawable position: {unavailable}", font=self.fonts[23], fill=MUTED)
        draw.text((1264, 930), self.spec["label"], font=self.fonts[22], fill=MUTED)
        status = self.projection["calibration_status"]
        footer = "Outcome shown at the end of the saved shot clip" if self.show_outcomes else "Marker colors show recency, not make/miss"
        draw.text((32, 1004), f"Calibration: {status}  |  {footer}", font=self.fonts[22], fill=ACTIVE)
        if self.diagnostics and self.show_outcomes:
            return self.diagnostics.compose(canvas, now, record, show_outcomes=True)
        return self.diagnostics.compose(canvas, now, record) if self.diagnostics else canvas


def render_video(video, session, projection_path, output, start=0, end=None, layout="dashboard",
                 replay_pose=True, model_dir=None, device=None, *, outcomes_path=None, movie_dir=None):
    video, session, projection_path, output = map(Path, (video, session, projection_path, output))
    if output.exists():
        raise FileExistsError(f"Choose a new visualization directory: {output}")
    manifest, projection, records, spec = load_inputs(video, session, projection_path)
    end = validate_range(start, end, manifest["metadata"]["duration_seconds"])
    count = frame_count(start, end)
    if layout not in ("dashboard", "tracking"):
        raise ValueError(f"Unknown layout: {layout}")
    positions = projection["shots"]
    outcome_provenance = {}
    if outcomes_path is not None:
        outcomes_path = Path(outcomes_path).resolve()
        outcomes, outcomes_hash = read_outcomes(outcomes_path, projection["session"], projection["source_manifest_sha256"])
        positions = joined_shots(projection, outcomes, manifest, spec["fields"])
        times = {shot["shot_id"]: shot["last_source_timestamp"] for shot in manifest["shots"]}
        for shot in positions:
            reveal = times[shot["shot_id"]]
            if not math.isfinite(reveal) or not (shot["release"]["source_timestamp"] <= reveal <=
                                                 manifest["metadata"]["duration_seconds"]):
                raise ValueError(f"Invalid last clip timestamp for shot {shot['shot_id']}")
            shot["outcome_time_s"] = reveal
        positions = [shot for shot in positions if shot["attempt_status"] != "invalid"]
        outcome_provenance = {"outcomes_path": os.path.relpath(outcomes_path, output), "outcomes_sha256": outcomes_hash,
                              "outcome_reveal": "last_source_timestamp"}
    diagnostics = None
    if layout == "dashboard":
        from .diagnostics import Diagnostics
        diagnostics = Diagnostics(session, manifest, records, replay_pose=replay_pose,
                                  model_dir=model_dir, device=device, start=start, end=end)
        diagnostics.calibration_status = projection["calibration_status"]
    shots = sorted((s for s in positions if start <= s["release"]["source_timestamp"] < end),
                   key=lambda s: (s["release"]["source_timestamp"], s["shot_id"]))
    composer = Composer(spec, projection, shots, start, end, diagnostics, show_outcomes=outcomes_path is not None)
    output.mkdir(parents=True, exist_ok=False)
    report = {"schema_version": "1.0", "status": "running", "source_video": video.name,
              "source_sha256": manifest["source_sha256"], "manifest_sha256": projection["source_manifest_sha256"],
              "projection_path": os.path.relpath(projection_path, output), "projection_sha256": digest(projection_path),
              "source_range_s": [start, end], "fps": FPS, "resolution": list(SIZE), "audio": False,
              "calibration_status": projection["calibration_status"], "frame_count": count,
              "duration_s": count / FPS, "shots": [], "layout": layout, **outcome_provenance}
    if diagnostics:
        report["diagnostics"] = diagnostics.provenance
    report_path = output / "run.json"

    def save_report():
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    save_report()
    movie = output / "basketball.mp4"
    review = {0, count - 1}
    for shot in shots:
        trigger = trigger_index(shot["release"]["source_timestamp"], start)
        review.update(i for i in (trigger-1, trigger, trigger+FPS) if 0 <= i < count)
        event = {"shot_id": shot["shot_id"], "release_s": shot["release"]["source_timestamp"],
                 "output_frame": trigger if trigger < count else None,
                 "status": "shown" if trigger < count else "after_last_output_frame",
                 "position_drawable": marker_xy(shot, spec) is not None,
                 "localization_status": shot["localization_status"],
                 "outside_fit_hull": shot.get("outside_fit_hull"),
                 "outside_validation_hull": shot.get("outside_validation_hull")}
        if trigger < count:
            error = start + trigger/FPS - event["release_s"]
            if not -1e-9 <= error < 1/FPS + 1e-9:
                raise ValueError("Release synchronization exceeds one output frame")
            event["trigger_error_s"] = error
        if outcomes_path is not None:
            reveal = trigger_index(shot["outcome_time_s"], start)
            drawn = event["position_drawable"] and shot["outcome_time_s"] < end and reveal < count
            event.update(outcome_label=shot["outcome"]["label"], outcome_reveal_s=shot["outcome_time_s"],
                         outcome_output_frame=reveal if drawn else None)
            if drawn:
                review.update(i for i in (reveal - 1, reveal) if 0 <= i < count)
        report["shots"].append(event)
    save_report()
    try:
        with av.open(str(video)) as src, av.open(str(movie), "w", options={"movflags": "+faststart"}) as dst:
            stream = src.streams.video[0]
            stream.thread_type = "AUTO"
            encoded = dst.add_stream("libx264", rate=FPS)
            encoded.width, encoded.height = SIZE
            encoded.pix_fmt = "yuv420p"
            encoded.options = {"crf": "18", "preset": "fast", "threads": "2"}
            decoded_count = 0
            first_pts = None

            def source_frames():
                nonlocal decoded_count, first_pts
                for frame in src.decode(stream):
                    i = decoded_count
                    if i >= len(records) or frame.time is None:
                        raise ValueError("Source decode count/PTS differs from full-video tracking")
                    record = records[i]
                    if first_pts is None:
                        first_pts = float(frame.time)
                    relative_time = float(frame.time) - first_pts
                    if abs(relative_time - record["timestamp"]) > 2e-6:
                        raise ValueError(f"Source PTS does not match tracking at frame {i}")
                    if (frame.width, frame.height) != (manifest["metadata"]["width"], manifest["metadata"]["height"]):
                        raise ValueError("Source dimensions do not match manifest")
                    decoded_count += 1
                    yield frame, record

            frames = iter(source_frames())
            current = next(frames, None)
            if current is None:
                raise ValueError("Source video is empty")
            upcoming = next(frames, None)
            last_source_index, image = None, None
            max_age = 0
            for i in range(count):
                now = start + i / FPS
                while upcoming is not None and upcoming[1]["timestamp"] <= now + 1e-9:
                    current, upcoming = upcoming, next(frames, None)
                source, record = current
                if record["timestamp"] > now + 2e-6:
                    raise ValueError("Source starts after requested output timeline")
                max_age = max(max_age, now - record["timestamp"])
                if last_source_index != record["frame_id"]:
                    image = source.to_image()
                    last_source_index = record["frame_id"]
                canvas = composer.render(image, record, i)
                frame = av.VideoFrame.from_ndarray(np.asarray(canvas), format="rgb24")
                frame.pts, frame.time_base = i, Fraction(1, FPS)
                for packet in encoded.encode(frame):
                    dst.mux(packet)
            # Check complete source/track coverage even for a cropped render.
            for _ in frames:
                pass
            if decoded_count != len(records):
                raise ValueError("Source ended before full-video tracking")
            for packet in encoded.encode():
                dst.mux(packet)
        thumbnails = []
        with av.open(str(movie)) as delivered:
            if delivered.streams.audio or delivered.streams.video[0].codec_context.name != "h264":
                raise ValueError("Expected silent H.264 output")
            decoded = 0
            for i, frame in enumerate(delivered.decode(video=0)):
                if (frame.width, frame.height) != SIZE or frame.time is None or abs(float(frame.time) - i/FPS) > 2e-6:
                    raise ValueError("Encoded frame dimensions or timestamps differ from requested output")
                if i in review:
                    image = frame.to_image()
                    image.save(output / f"preview_{i:06d}.jpg", quality=90)
                    thumbnails.append((i, image.resize((480, 270))))
                decoded += 1
            if decoded != count:
                raise ValueError("Encoded frame count mismatch")
        # A sheet stays compact even for long sessions with many shots.
        sheet = Image.new("RGB", (960, math.ceil(len(thumbnails)/2) * 300), BG)
        draw = ImageDraw.Draw(sheet)
        for n, (i, image) in enumerate(thumbnails):
            x, y = n % 2 * 480, n // 2 * 300
            sheet.paste(image, (x, y))
            draw.text((x+8, y+274), f"Frame {i} | source {start+i/FPS:.3f}s", font=font(18), fill=TEXT)
        sheet.save(output / "preview_contact_sheet.jpg", quality=90)
        if movie_dir is not None:
            movie = movie.rename(movie_dir / movie.name)
        report.update(status="completed", decoded_frame_count=decoded,
                      source_decoded_frame_count=decoded_count, maximum_source_frame_age_s=max_age,
                      verified_source_identity=True, verified_source_tracking_pts=True,
                      verified_output_pts=True, video=os.path.relpath(movie, output), preview="preview_contact_sheet.jpg")
        save_report()
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        save_report()
        raise
    return output
