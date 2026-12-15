"""Saved Stage 1 evidence with optional production pose replay for raw samples."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .renderer import BG, TEXT, MUTED, ACTIVE, draw_outcome_legend, font, read, digest

PANEL = (24, 34, 51)
GREEN = (92, 217, 148)
PINK = (242, 132, 201)
BLUE = (103, 183, 255)


def shot_progress(shot_id, selected_order):
    """Number shots by release order within the selected output range."""
    index = selected_order.get(shot_id)
    return f"Shot {index}/{len(selected_order)}" if index is not None else "Between selected shots"


def load_pose_model(estimator):
    """Load the hash-verified YOLO pose model with an explicit weights-only allowlist."""
    import torch
    import ultralytics
    from torch import nn
    from ultralytics.nn.tasks import PoseModel
    from ultralytics.nn.modules import block, conv, head

    # The production loader enforces weights_only. Older checkpoint files need
    # their concrete architecture classes registered with current PyTorch.
    allowed = [PoseModel, nn.Sequential, nn.ModuleList, nn.Identity, nn.SiLU,
               nn.MaxPool2d, nn.Conv2d, nn.Upsample, nn.BatchNorm2d, getattr,
               block.Attention, block.PSABlock, block.C3k2, block.C3k,
               block.SPPF, block.C2PSA, block.DFL, block.Bottleneck,
               conv.Concat, conv.DWConv, conv.Conv, head.Pose, head.Detect]
    with torch.serialization.safe_globals(allowed):
        model = estimator._load_model()
    return model, {"torch": torch.__version__, "ultralytics": ultralytics.__version__}


def saved_hinge(times, fit):
    """Evaluate the persisted model on its original support, never refit it."""
    if fit is None:
        return None
    lo, hi = fit["support"]
    tau = times[fit["index"]]
    a, b, c = fit["coefficients"]
    x = times[lo:hi+1]
    return x, a + b * (x-tau) + c * np.maximum(x-tau, 0)


class Diagnostics:
    def __init__(self, session, manifest, records, *, replay_pose=True, model_dir=None,
                 device=None, start=0, end=None):
        from stage1_pipeline.shot_detector import _geometry_arrays
        from stage1_pipeline.shot_frame_estimator import extract_features, foot_signals

        root = Path(session) / "stage1_output"
        selected = sorted((s for s in manifest["shots"] if s["release"]["source_timestamp"] >= start
                           and (end is None or s["release"]["source_timestamp"] < end)),
                          key=lambda s: (s["release"]["source_timestamp"], s["shot_id"]))
        self.selected_order = {s["shot_id"]: i+1 for i, s in enumerate(selected)}
        mid = Path(session) / "stage1_intermediate"
        actions = read(mid / "action_timeline.json")
        if actions["metadata"] != manifest["metadata"]:
            raise ValueError("Action timeline metadata does not match the source manifest")
        self.provenance = {"action_timeline_sha256": digest(mid / "action_timeline.json"),
                           "pose_replayed": False, "keyframe_assets": {}}
        _, self.times, self.geometry, _ = _geometry_arrays({"metadata": manifest["metadata"], "frames": records})
        self.action_times = np.array([w["center_time"] for w in actions["windows"]])
        self.scores = np.array([np.nan if w.get("MViTv2-S") is None else w["MViTv2-S"]["shooting_score"]
                                for w in actions["windows"]])
        if (not np.isfinite(self.action_times).all() or np.any(np.diff(self.action_times) <= 0)
                or np.isinf(self.scores).any()):
            raise ValueError("Invalid action timeline timestamps or scores")
        cfg = manifest["configuration"]["shot_detection"]
        self.distance_gate, self.action_gate = cfg["geometry_distance_threshold"], cfg["shooting_threshold"]
        self.shots = []
        estimator = None
        pose_model = None
        for shot in manifest["shots"]:
            if shot["clip_end_time"] <= start or (end is not None and shot["clip_start_time"] >= end):
                continue

            def checked_path(key):
                rel = shot[key]
                path = (root / rel).resolve()
                if not path.is_relative_to(root.resolve()) or manifest["artifact_sha256"].get(rel) != digest(path):
                    raise ValueError(f"Missing or changed diagnostic asset: {rel}")
                self.provenance["keyframe_assets"][rel] = manifest["artifact_sha256"][rel]
                return path

            def asset(key):
                return read(checked_path(key))

            side, key = asset("frames_path"), asset("keyframes_path")
            clip = side["frames"]
            if (side["shot_id"] != shot["shot_id"] or key["shot_id"] != shot["shot_id"]
                    or len(clip) != shot["clip_frame_count"] or not clip
                    or any(key[k] != shot[k] for k in ("release", "keyframe"))):
                raise ValueError("Diagnostic shot IDs, frame counts or keyframe times differ")
            for row in clip:
                tracked = records[row["source_frame_id"]]
                if (abs(tracked["timestamp"] - row["source_timestamp"]) > 2e-6 or
                        any(tracked[k] != row[k] for k in ("person", "ball", "hoop"))):
                    raise ValueError("Diagnostic frame sidecar does not match full-video tracking")
            times = np.array([r["source_timestamp"] for r in clip])
            if np.any(np.diff(times) <= 0):
                raise ValueError("Diagnostic source timestamps must increase")
            minimal = {"records": clip}
            rm, km = key["release_method"], key["keyframe_method"]
            name = km.removesuffix("_change_point")
            pose = [None]*len(clip)
            replayed = False
            if replay_pose and (name in ("combined", "ankle") or rm == "wrist_change_point"):
                from stage1_pipeline.shot_frame_estimator import (
                    ShotFrameEstimator, pose_inference, CONFIG, CFG,
                )
                if estimator is None:
                    estimator = ShotFrameEstimator(model_dir, device)
                    expected = manifest["configuration"]["keyframes"]
                    if digest(estimator.model_path) != expected["pose_model_sha256"]:
                        raise ValueError("Pose checkpoint differs from the production run")
                    if CONFIG != expected["observation_config"] or CFG != expected["regression_config"]:
                        raise ValueError("Pose configuration differs from the production run")
                    self.provenance["pose_model_sha256"] = expected["pose_model_sha256"]
                    pose_model, versions = load_pose_model(estimator)
                    self.provenance["pose_runtime"] = versions
                print(f"[Dashboard] Replaying Stage 1 pose measurements for shot {shot['shot_id']}...", flush=True)
                pose = pose_inference({"records": clip, "clip": checked_path("clip_path")},
                                      pose_model, estimator.device, manifest["metadata"])
                replayed = True
                self.provenance["pose_replayed"] = True
                self.provenance["pose_device"] = estimator.device
            bbox, wrist, _, _ = extract_features(minimal, pose, manifest["metadata"])
            foot, ankle, combined = foot_signals(minimal, pose, manifest["metadata"])
            release_y = wrist if rm == "wrist_change_point" else bbox if rm.startswith("bbox") else np.full(len(times), np.nan)
            # Match Stage 1's bbox-motion display for non-hinge proxy fallbacks.
            takeoff_y = {"bbox": foot, "ankle": ankle, "combined": combined}.get(name, foot)
            diag = key["diagnostics"]
            rf = diag.get("wrist_release") if rm == "wrist_change_point" else diag.get("bbox_release") if rm == "bbox_change_point" else None
            tf = diag.get("takeoff", {}).get(name) if km.endswith("_change_point") else None
            self.shots.append({"shot": shot, "times": times,
                               "release_title": ("Release: ball-to-wrist distance" if rm == "wrist_change_point"
                                                 else "Release: ball-to-person distance"),
                               "release_y": release_y, "takeoff_y": takeoff_y,
                               "release_fit": saved_hinge(times, rf), "takeoff_fit": saved_hinge(times, tf),
                               "release_note": self.fit_note(rm, rf, not np.isfinite(release_y).any()) + (" / pose replay" if replayed and rm == "wrist_change_point" else ""),
                               "takeoff_note": self.fit_note(km, tf, not np.isfinite(takeoff_y).any()) + (" / pose replay" if replayed and name in ("combined", "ankle") else "")})
            self.provenance.setdefault("measurement_counts", {})[str(shot["shot_id"])] = {
                "release": int(np.isfinite(release_y).sum()), "pre_takeoff": int(np.isfinite(takeoff_y).sum()),
                "pose_replayed": replayed,
            }
        self.duration = manifest["metadata"]["duration_seconds"]
        self.cache = {}

    @staticmethod
    def fit_note(method, fit, fit_only):
        name = method.replace("_change_point", "").replace("_", " ")
        if fit is None:
            return f"{name} / fallback; no hinge fit"
        return f"{name} / BIC gain {fit['delta_bic']:.1f}" + (" / fit only" if fit_only else "")

    def current(self, now):
        candidates = [d for d in self.shots if d["shot"]["clip_start_time"] <= now < d["shot"]["clip_end_time"]]
        return min(candidates, key=lambda d: abs(now-d["shot"]["release"]["source_timestamp"])) if candidates else None

    def panels(self, now):
        current = self.current(now)
        key = (current["shot"]["shot_id"] if current else None, None if current else int(now))
        if key not in self.cache:
            if current:
                s = current["shot"]
                lo, hi = max(0, s["clip_start_time"]), min(self.duration, s["clip_end_time"])
            else:
                lo, hi = max(0, int(now)-4), min(self.duration, int(now)+4)
            # Match the existing Stage 1 grouped presentation's chart names.
            plots = [self.plot("Ball-to-hoop distance (normalized)", "Observed distance / image diagonal", self.times, self.geometry,
                               (lo, hi), threshold=self.distance_gate),
                     self.plot("Shooting score (2 s windows)", "MViTv2-S / 2-second windows", self.action_times, self.scores,
                               (lo, hi), threshold=self.action_gate, ylim=(0, 1))]
            for prefix, title, anchor_key, color in (("release", current["release_title"] if current else "Release separation", "release", PINK),
                                                     ("takeoff", "Pre-takeoff: upward motion", "keyframe", BLUE)):
                if current:
                    anchor = current["shot"][anchor_key]["source_timestamp"]
                    fit = current[prefix+"_fit"]
                    bounds = (max(float(current["times"][0]), anchor-.65), min(float(current["times"][-1]), anchor+.65))
                    if fit is not None:
                        bounds = min(bounds[0], float(fit[0][0])), max(bounds[1], float(fit[0][-1]))
                    plots.append(self.plot(title, current[prefix+"_note"], current["times"], current[prefix+"_y"],
                                           bounds, fit=fit, anchor=(anchor, color)))
                else:
                    plots.append(self.plot(title, "No active retained shot", [], [], (lo, hi)))
            # Only one static set is needed at a time; current-time cursors are
            # drawn separately so plots do not need rebuilding every frame.
            self.cache = {key: plots}
        return self.cache[key], current

    @staticmethod
    def plot(title, note, times, values, bounds, threshold=None, ylim=None, fit=None, anchor=None):
        width, height = 448, 220
        image = Image.new("RGB", (width, height), PANEL)
        draw = ImageDraw.Draw(image)
        title_size = 20
        while draw.textlength(title, font=font(title_size)) > width-28 and title_size > 13:
            title_size -= 1
        draw.text((14, 8), title, font=font(title_size), fill=TEXT)
        # Long saved-method names remain readable without spilling into neighbors.
        note_font = font(15)
        if draw.textlength(note, font=note_font) > width-28:
            note_font = font(13)
        draw.text((14, 36), note, font=note_font, fill=MUTED)
        left, top, right, bottom = 64, 68, width-18, 184
        lo, hi = bounds
        hi = max(hi, lo+.01)
        times, values = np.asarray(times), np.asarray(values)
        mask = (times >= lo) & (times <= hi)
        times, values = times[mask], values[mask]
        available = values[np.isfinite(values)].tolist()
        if fit is not None:
            available += list(fit[1])
        if threshold is not None:
            available.append(threshold)
        if ylim is None:
            ymin, ymax = (min(available), max(available)) if available else (0, 1)
            pad = max((ymax-ymin)*.12, .005)
            ymin, ymax = ymin-pad, ymax+pad
        else:
            ymin, ymax = ylim

        def xy(t, y):
            return (left+(t-lo)/(hi-lo)*(right-left), bottom-(y-ymin)/(ymax-ymin)*(bottom-top))

        for j in range(3):
            value = ymin+(ymax-ymin)*j/2
            y = xy(lo, value)[1]
            draw.line((left, y, right, y), fill=(48, 62, 80))
            draw.text((4, y-8), f"{value:.2f}", font=font(14), fill=MUTED)
        if threshold is not None:
            draw.line((*xy(lo, threshold), *xy(hi, threshold)), fill=ACTIVE, width=2)
        # Missing samples break the polyline; never invent observations in gaps.
        previous = None
        for t, y in zip(times, values):
            if not np.isfinite(y):
                previous = None
                continue
            point = xy(t, y)
            if previous is not None:
                draw.line((previous, point), fill=GREEN, width=2)
            previous = point
        if fit is not None and len(fit[0]) > 1:
            draw.line([xy(t, y) for t, y in zip(*fit)], fill=ACTIVE, width=3)
        # Draw raw samples above the fit so a close fit cannot hide the points.
        for t, y in zip(times, values):
            if np.isfinite(y):
                px, py = xy(t, y)
                draw.ellipse((px-3, py-3, px+3, py+3), fill=GREEN)
        if anchor is not None:
            t, color = anchor
            draw.line((*xy(t, ymin), *xy(t, ymax)), fill=color, width=2)
        if not np.isfinite(values).any() and fit is None:
            draw.text((left+10, top+35), "No available observations", font=font(16), fill=MUTED)
        draw.text((left, 194), f"{lo:.2f}s", font=font(15), fill=MUTED)
        label = f"{hi:.2f}s"
        draw.text((right-draw.textlength(label, font=font(15)), 194), label, font=font(15), fill=MUTED)
        return image, (lo, hi, left, top, right, bottom)

    def compose(self, tracking, now, record, *, show_outcomes=False):
        canvas = Image.new("RGB", (1920, 1080), BG)
        draw = ImageDraw.Draw(canvas)
        draw.text((32, 22), "BASKETBALL / TRACKING + ANALYSIS + COURT", font=font(34), fill=TEXT)
        draw.text((32, 72), f"Source {now:.3f}s  |  Green: observations  Orange: thresholds / saved fits  White: time", font=font(20), fill=MUTED)
        canvas.paste(tracking.crop((32, 210, 1232, 885)).resize((1120, 630)), (32, 120))
        canvas.paste(tracking.crop((1264, 210, 1888, 834)).resize((600, 600)), (1280, 120))
        if show_outcomes:
            draw_outcome_legend(draw, 1280, 728, font(18))
            draw.text((1280, 755), "Dashed ring: extrapolated | ?: uncertain", font=font(18), fill=MUTED)
        else:
            draw.text((1280, 728), "Orange: new | Blue: earlier | Diamond: extrapolated", font=font(18), fill=TEXT)
            draw.text((1280, 755), "?: uncertain | Colors do not indicate make/miss", font=font(18), fill=MUTED)
        plots, current = self.panels(now)
        status = shot_progress(current["shot"]["shot_id"] if current else None, self.selected_order)
        draw.text((32, 757), status, font=font(20), fill=TEXT)
        for j, (image, axes) in enumerate(plots):
            x, y = 32+j*464, 804
            canvas.paste(image, (x, y))
            lo, hi, left, top, right, bottom = axes
            if lo <= now <= hi:
                cursor = x+left+(now-lo)/(hi-lo)*(right-left)
                draw.line((cursor, y+top, cursor, y+bottom), fill=TEXT, width=2)
        detail = "Pose measurements replayed; event times and fits are saved results" if self.provenance["pose_replayed"] else "Fit-only panels have no raw pose observations"
        draw.text((32, 1044), f"Calibration: {self.calibration_status} | Offline | {detail}", font=font(18), fill=ACTIVE)
        return canvas
