"""Compare reference-frame fits on one fixed, held-out sideline per session."""

from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .artifacts import write_new
from .auto_arc import find_free_throw_arc
from .auto_court import reference_person_box
from .auto_project import _overlapping_samples, _p90, _reference_sources
from .court_lines import DEFAULT_MAX_PX, evidence_image, save_image
from .custom_court import MODEL
from .geometry import transform
from .line_geometry import line_errors, refine_homography

COMBINATIONS = {
    "A": (),
    "B": ("outer_arc",),
    "C": ("free_throw_arc",),
    "D": ("outer_arc", "free_throw_arc"),
}
ERRORS = (ValueError, OSError, np.linalg.LinAlgError, cv2.error)
STRAIGHT_MAX_PX = 5


def _detect_semicircle(target):
    feature = "free_throw_arc"
    try:
        if "outer_arc" not in target["court"]:
            raise ValueError("A straight-line H and detected three-point arc are required")
        reference = target["reference"]
        mask = np.ones(reference.shape[:2], dtype=bool)
        box = reference_person_box(target["handoff"], target["manifest"])
        if box is not None:
            x1, y1, x2, y2 = map(int, box)
            mask[max(0, y1 - 10):y2 + 11, max(0, x1 - 10):x2 + 11] = False
        observed, _ = find_free_throw_arc(reference, target["calibration"]["camera_search"],
                                           target["observations"]["outer_arc"], mask)
        points = np.asarray(observed["image"])
        # Near the crossing, isolated dark pixels can leave the painted semicircle.
        # Use the longest uninterrupted run at the detector's column spacing.
        gaps = np.diff(points[:, 0])
        runs = np.split(points, np.flatnonzero(gaps > 1.5 * np.median(gaps)) + 1)
        trace = max(runs, key=len)
        if len(trace) < 12:
            raise ValueError("Detected semicircle has no continuous run of 12 samples")
        target["court"][feature] = transform(target["H"], trace)
        target["observations"][feature] = {"role": "check", "image": trace.tolist()}
        return {"detected": len(points), "continuous": len(trace), "candidate_points_image": points.tolist()}
    except ERRORS as error:
        return {"reason": str(error)}


def _prepare_evidence(session, targets, feature):
    target = targets[session]
    try:
        if feature not in target["court"]:
            raise ValueError(f"No usable {feature} detection or straight-line H")
        metadata, curve, samples = _overlapping_samples(
            target, feature, _reference_sources(session, targets, feature))
        if "reason" in metadata:
            return metadata, None, None
        metadata.pop("passed")
        return {**metadata, "points_image": samples.tolist(),
                "reference_curve_court": curve.tolist()}, curve, samples
    except ERRORS as error:
        return {"reason": str(error)}, None, None


def _evaluate(target, group, features, evidence, baseline):
    seed = target["H"]
    straights = {name: marking for name, marking in target["observations"].items()
                 if marking["role"] == "fit"}
    fit = dict(straights)
    report = {"group": group, "fit_features": [*straights, *features],
              "status": "unavailable", "right_sideline_p90_px": None, "delta_from_a_px": None}
    checked, sideline, side_samples = evidence["right_sideline"]
    H = None
    projected = {}
    try:
        if seed is None:
            raise ValueError(target["calibration"].get("reason", "No usable straight-line H"))
        fit_curves = {}
        for feature in features:
            metadata, curve, points = evidence[feature]
            if curve is None:
                raise ValueError(f"{feature}: {metadata['reason']}")
            fit[feature] = {"role": "fit", "image": points.tolist()}
            fit_curves[feature] = curve
        H = seed
        if fit_curves:
            H, _ = refine_homography(seed, fit, target["reference"].shape[1::-1], fit_curves=fit_curves)
        marking_errors = line_errors(H, straights)
        report["straight_fit_passed"] = all(row["p90_px"] <= STRAIGHT_MAX_PX
                                             for row in marking_errors.values())
        inverse = np.linalg.inv(H)
        for feature, curve in fit_curves.items():
            projected[feature] = transform(inverse, curve)
            points = evidence[feature][2]
            marking_errors[feature] = {"p90_px": _p90(points, projected[feature]), "samples": len(points)}
        report.update(source_to_court_homography=H.tolist(), fit_markings=marking_errors)
        if sideline is None:
            raise ValueError(f"right_sideline: {checked['reason']}")
        projected["right_sideline"] = transform(inverse, sideline)
        p90 = _p90(side_samples, projected["right_sideline"])
        passed = report["straight_fit_passed"] and p90 <= DEFAULT_MAX_PX
        report.update(status="passed" if passed else "rejected", right_sideline_p90_px=p90,
                      delta_from_a_px=p90 - (p90 if baseline is None else baseline))
    except ERRORS as error:
        report["reason"] = str(error)

    display = dict(fit if H is not None else straights)
    if side_samples is not None:
        display["right_sideline"] = {"role": "check", "image": side_samples.tolist()}
    label = f"{group} | {report['status'].upper()} | Gold: sketch | Pink: transfer | Blue: check"
    if report["right_sideline_p90_px"] is not None:
        label += f" | Sideline P90: {report['right_sideline_p90_px']:.1f} px"
    overlay = evidence_image(target["reference"], H, display, label)
    for curve in projected.values():
        xy = np.rint(np.clip(curve, -2**27, 2**27)).astype(np.int32)
        cv2.polylines(overlay, [xy], False, (235, 40, 205), 2, cv2.LINE_AA)
    return report, overlay


def compare(targets, destinations, summary):
    detections = {session: _detect_semicircle(target) for session, target in targets.items()}
    reports = {}
    for session, target in targets.items():
        evidence = {feature: _prepare_evidence(session, targets, feature)
                    for feature in ("outer_arc", "free_throw_arc", "right_sideline")}
        report = {"session": session, "court_model": MODEL,
                  "straight_p90_limit_image_px": STRAIGHT_MAX_PX,
                  "sideline_p90_limit_image_px": DEFAULT_MAX_PX,
                  "semicircle_detection": detections[session],
                  "evidence": {name: value[0] for name, value in evidence.items()}, "groups": {}}
        destination = destinations[session]
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".constraint-comparison-", dir=destination.parent) as temp:
            pending = Path(temp) / destination.name
            pending.mkdir()
            baseline = None
            for group, features in COMBINATIONS.items():
                variant, overlay = _evaluate(target, group, features, evidence, baseline)
                if group == "A":
                    baseline = variant["right_sideline_p90_px"]
                variant["overlay"] = f"{group}_line_overlay.png"
                save_image(pending / variant["overlay"], overlay)
                report["groups"][group] = variant
            write_new(pending / "constraint_comparison.json", report)
            pending.rename(destination)
        reports[session] = report
    write_new(summary, {"additional_fit_markings": COMBINATIONS, "sessions": reports})
    return reports
