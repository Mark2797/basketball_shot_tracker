"""Validate automatic court H against an arc and a sideline from other sessions."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .artifacts import stage2_output_dir, write_new
from .auto_court import analyze, reference_person_box
from .auto_sideline import find_right_sideline
from .court_lines import DEFAULT_MAX_PX, evidence_image, save_image
from .court_model import export_projection
from .custom_court import MODEL, SIZE
from .geometry import transform
from .line_geometry import line_errors, offsets_to_polyline, projected_segments, refine_homography

SESSIONS = tuple(f"session_{number:02d}{suffix}" for number in (1, 2, 3) for suffix in ("", "-2"))
FEATURES = ("outer_arc", "right_sideline")


def _observed(session_dir):
    handoff = session_dir / "stage1_output"
    manifest, reference, calibration, observations = analyze(handoff)
    side_error = None
    try:
        side = find_right_sideline(reference, calibration["camera_search"],
                                  reference_person_box(handoff, manifest))
        observations["right_sideline"] = {"role": "check", "image": side.tolist()}
    except (ValueError, OSError, cv2.error) as error:
        side_error = str(error)
    matrix = calibration.get("candidate_image_to_court")
    H = np.asarray(matrix) if matrix is not None and calibration["status"] != "inconsistent_fit" else None
    court = {}
    if H is not None:
        for key in FEATURES:
            if key in observations:
                court[key] = transform(H, observations[key]["image"])
    return {"handoff": handoff, "manifest": manifest, "reference": reference,
            "calibration": calibration, "observations": observations,
            "H": H, "court": court, "side_error": side_error}


def _transfer(sources, feature):
    """Use only the interval all reference sessions actually observe."""
    points = [source["court"][feature] for source in sources]
    axis = 1 if feature == "right_sideline" else 0
    if len(points) < 2:
        raise ValueError(f"Not enough independent reference sessions for {feature}")
    low = max(p[:, axis].min() for p in points)
    high = min(p[:, axis].max() for p in points)
    if high - low < (30 if feature == "free_throw_arc" else 40):
        raise ValueError(f"Reference {feature} observations have too little overlap")
    if axis == 0:
        if feature == "free_throw_arc":
            # Raster rounding can reorder neighboring samples of the short
            # semicircle. A sizable fold still indicates an unreliable trace.
            if any(np.any(np.diff(p[:, 0]) < -4) for p in points):
                raise ValueError("Reference free-throw arc folds in court coordinates")
            points = [p[np.unique(p[:, 0], return_index=True)[1]] for p in points]
        if any(np.any(np.diff(p[:, 0]) <= 0) for p in points):
            raise ValueError("Reference arc observations do not follow a single horizontal direction")
        grid = np.linspace(low, high, 220)
        curve = np.column_stack((grid, np.median(
            [np.interp(grid, p[:, 0], p[:, 1]) for p in points], axis=0)))
    else:
        # Each raw stripe supplies a line, with each reference session
        # contributing equally regardless of how much of the line was visible.
        slope, intercept = np.median([np.polyfit(p[:, 1], p[:, 0], 1) for p in points], axis=0)
        ends = np.array([low, high])
        curve = np.column_stack((slope * ends + intercept, ends))
    return curve, axis, low, high


def _overlapping_samples(target, feature, sources):
    curve, axis, low, high = _transfer(sources, feature)
    observed = np.asarray(target["observations"][feature]["image"])
    projected = target["court"][feature][:, axis]
    margin = 5 if feature == "outer_arc" else 0
    selected = observed[(projected > low + margin) & (projected < high - margin)]
    height, width = target["reference"].shape[:2]
    dimension, minimum_count, minimum_span = {
        "outer_arc": (0, max(20, len(observed) * .5), width * .15),
        "free_throw_arc": (0, 12, width * .035),
        "right_sideline": (1, max(10, len(observed) * .5), height * .055),
    }[feature]
    metrics = {"reference_sessions": [s["calibration"]["session"] for s in sources],
               "scored": len(selected), "detected": len(observed),
               "template_interval": [float(low), float(high)],
               "threshold_image_px": DEFAULT_MAX_PX, "passed": False}
    if (len(selected) < minimum_count
            or np.ptp(selected[:, dimension]) < minimum_span):
        metrics["reason"] = "Insufficient target samples in the reference overlap"
    return metrics, curve, selected


def _p90(samples, line):
    residuals = np.linalg.norm(offsets_to_polyline(samples, line), axis=1)
    return float(np.percentile(residuals, 90))


def _check(target, feature, sources):
    metrics, curve, selected = _overlapping_samples(target, feature, sources)
    H = target["H"]
    template = transform(np.linalg.inv(H), curve)
    if "reason" not in metrics:
        metrics["transferred_p90_px"] = _p90(selected, template)
        metrics["drawn_p90_px"] = _p90(selected, projected_segments(H, [feature])[feature])
        metrics["passed"] = metrics["transferred_p90_px"] <= DEFAULT_MAX_PX
    return metrics, template, selected


def _reference_sources(session, targets, feature):
    camera = targets[session]["calibration"]["camera_search"]
    group = session.split("-")[0]
    return [source for name, source in targets.items()
            if name.split("-")[0] != group and feature in source["court"]
            and (feature == "outer_arc" or source["calibration"]["camera_search"] == camera)]


def _evaluate(session, targets):
    target = targets[session]
    report = {"session": session, "status": "rejected", "court_model": MODEL,
              "method": "straight_marking_fit_with_transferred_arc_and_sideline_checks",
              "threshold_image_px": DEFAULT_MAX_PX, "checks": {},
              "fit_markings": target["calibration"].get("refined", {})}
    curves = {}
    used = {}
    for feature in FEATURES:
        sources = _reference_sources(session, targets, feature)
        if feature not in target["court"]:
            report["checks"][feature] = {"passed": False, "reason": (
                target["side_error"] if feature == "right_sideline" and target["side_error"] else
                target["calibration"].get("reason", "Missing independently detected marking or H"))}
            continue
        try:
            report["checks"][feature], curves[feature], used[feature] = _check(target, feature, sources)
        except (ValueError, np.linalg.LinAlgError) as error:
            report["checks"][feature] = {"passed": False, "reason": str(error)}
    if all(check["passed"] for check in report["checks"].values()):
        report["status"] = "passed"
    return report, curves, used


def _evaluate_arc_fit(session, targets):
    target = targets[session]
    seed = target["H"]
    report = {
        "session": session, "court_model": MODEL, "status": "rejected",
        "method": "reference_frame_straights_and_transferred_arc",
        "export_calibration_status": "automatic_arc_fit_sideline_check_passed",
        "threshold_image_px": DEFAULT_MAX_PX, "checks": {},
        "straight_only_h": None if seed is None else seed.tolist(),
        "straight_plus_arc_h": None,
    }
    curves, used = {}, {}
    fitted = {key: value for key, value in target["observations"].items() if value["role"] == "fit"}
    refined = None
    straight_passed = False
    try:
        if "outer_arc" not in target["court"]:
            raise ValueError(target["calibration"].get("reason", "Missing detected outer arc or straight-line H"))
        metadata, arc, samples = _overlapping_samples(
            target, "outer_arc", _reference_sources(session, targets, "outer_arc"))
        if "reason" in metadata:
            raise ValueError(metadata["reason"])
        extended = {**fitted, "outer_arc": {"role": "fit", "image": samples.tolist()}}
        refined, loss = refine_homography(seed, extended, target["reference"].shape[1::-1],
                                          fit_curves={"outer_arc": arc})
        fitted = extended
        report["straight_plus_arc_h"] = refined.tolist()
        report["straight_markings_after"] = line_errors(refined, {
            key: value for key, value in fitted.items() if key != "outer_arc"})
        straight_passed = all(row["p90_px"] <= 5 for row in report["straight_markings_after"].values())
        report["straight_fit_passed"] = straight_passed
        if not straight_passed:
            report["reason"] = "Straight marking P90 exceeded 5 image pixels after fitting the arc"
        curves["outer_arc"] = transform(np.linalg.inv(refined), arc)
        metadata.pop("passed")
        report["arc_fit"] = {**metadata, **loss, "points_image": samples.tolist(),
                             "before_p90_px": _p90(samples, transform(np.linalg.inv(seed), arc)),
                             "after_p90_px": _p90(samples, curves["outer_arc"])}
    except (ValueError, np.linalg.LinAlgError, cv2.error) as error:
        report["reason"] = str(error)

    feature = "right_sideline"
    try:
        if feature not in target["court"]:
            raise ValueError(target["side_error"] or "Missing independently detected right sideline or straight-line H")
        metrics, sideline, points = _overlapping_samples(
            target, feature, _reference_sources(session, targets, feature))
        if "reason" not in metrics:
            # Freeze the observed points and reference segment using the straight-only H.
            before_line = transform(np.linalg.inv(seed), sideline)
            metrics["before_p90_px"] = _p90(points, before_line)
            metrics["points_image"] = points.tolist()
            metrics["reference_line_court"] = sideline.tolist()
            used[feature] = points
            curves[feature] = before_line
            if refined is not None:
                curves[feature] = transform(np.linalg.inv(refined), sideline)
                after = _p90(points, curves[feature])
                metrics.update(transferred_p90_px=after, delta_p90_px=after - metrics["before_p90_px"],
                               passed=after <= DEFAULT_MAX_PX)
        report["checks"][feature] = metrics
    except (ValueError, np.linalg.LinAlgError, cv2.error) as error:
        report["checks"][feature] = {"passed": False, "reason": str(error)}

    if straight_passed and report["checks"][feature]["passed"]:
        report["status"] = "passed"
    H = seed if refined is None else refined
    return {**target, "H": H, "observations": {**target["observations"], **fitted}}, report, curves, used


def _write(target, report, curves, used, destination, *, background=None, support=None):
    H = target["H"]
    fit = {key: value for key, value in target["observations"].items() if value["role"] == "fit"}
    display = {**fit, **{key: {"role": "check", "image": points.tolist()}
                         for key, points in used.items() if len(points)}}
    image = evidence_image(target["reference"] if background is None else background, H, display,
                           f"{report['status'].upper()} | Gold: sketch | Pink: transfer | Blue: check")
    for curve in curves.values():
        cv2.polylines(image, [np.rint(curve).astype(np.int32)], False, (235, 40, 205), 2, cv2.LINE_AA)
    side = report["checks"].get("right_sideline", {})
    if "delta_p90_px" in side:
        before_line = transform(np.linalg.inv(report["straight_only_h"]), side["reference_line_court"])
        cv2.polylines(image, [np.rint(before_line).astype(np.int32)], False, (255, 255, 255), 2, cv2.LINE_AA)
        label = f"Right sideline P90: {side['before_p90_px']:.1f} -> {side['transferred_p90_px']:.1f} px | White: before"
        cv2.putText(image, label, (20, 55), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2, cv2.LINE_AA)
    with TemporaryDirectory(prefix=".automatic-project-", dir=destination.parent) as temp:
        pending = Path(temp) / destination.name
        if report["status"] == "passed":
            fit_points = [(point, None) for entry in fit.values() for point in entry["image"]]
            validation_points = np.vstack(list(used.values()))
            annotation = {"session": report["session"], "model": MODEL, "plane_size": list(SIZE),
                          "source_image_size": list(target["reference"].shape[1::-1]),
                          "method": report["method"], "observations": target["observations"]}
            check_gate = {"enforced": True, "threshold_court_px": None,
                          "threshold_image_px": DEFAULT_MAX_PX, "passed": True}
            export_projection(target["handoff"], target["manifest"], target["reference"],
                              pending, H, annotation, [], fit_points, fit_points,
                              report.get("export_calibration_status", "automatic_arc_sideline_check_passed"),
                              check_gate, [], [],
                              line_validation=report, link_directory=destination, quiet=True,
                              validation_points=validation_points)
        write_new(pending / "line_validation.json", report)
        save_image(pending / "line_validation_overlay.png", image)
        if background is not None:
            save_image(pending / "court_background.png", background)
        if support is not None:
            save_image(pending / "background_support.png", support.astype(np.uint8) * 255)
        pending.rename(destination)


def run(root, name, *, multiframe=False, fit_arc=False, compare_constraints=False, output_root=None):
    if sum((multiframe, fit_arc, compare_constraints)) > 1:
        raise ValueError("Choose only one calibration mode")
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("Run name must be one directory name")
    destinations = {session: (Path(output_root) / session if output_root is not None
                              else stage2_output_dir(session)) / "runs" / name for session in SESSIONS}
    summary = root / "court_template" / name / "summary.json"
    for path in [*destinations.values(), summary.parent]:
        if path.exists():
            raise FileExistsError(f"Choose a new run name: {path} exists")
    if multiframe:
        from .multiframe_court import collect, evaluate

        targets = collect(root, SESSIONS)
    else:
        targets = {session: _observed(root / session) for session in SESSIONS}
    if compare_constraints:
        from .constraint_comparison import compare

        return compare(targets, destinations, summary)
    reports = {}
    for session, target in targets.items():
        destination = destinations[session]
        destination.parent.mkdir(parents=True, exist_ok=True)
        if multiframe:
            target, report, curves, used = evaluate(session, targets)
            _write(target, report, curves, used, destination, background=target["background"],
                   support=target["support"])
        else:
            if fit_arc:
                target, report, curves, used = _evaluate_arc_fit(session, targets)
            else:
                report, curves, used = _evaluate(session, targets)
            _write(target, report, curves, used, destination)
        count = len(target["manifest"]["shots"]) if report["status"] == "passed" else 0
        reports[session] = {**report, "exported_candidates": count}
        metrics = ", ".join(f"{key} {value['transferred_p90_px']:.1f} px"
                            if value.get("transferred_p90_px") is not None else f"{key} unavailable"
                            for key, value in report["checks"].items())
        print(f"{session}: {report['status']} ({metrics}); exported {count}")
    write_new(summary, {"sessions": reports})
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("run_name")
    parser.add_argument("--output-root", type=Path, help="Custom parent directory for session outputs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--multiframe", action="store_true", help="Build a masked clip background and fit the arc")
    mode.add_argument("--fit-arc", action="store_true", help="Fit the detected arc in each reference frame and check the right sideline")
    mode.add_argument("--compare-constraints", action="store_true",
                      help="Compare four combinations of reference-frame markings")
    args = parser.parse_args()
    try:
        run(args.root, args.run_name, multiframe=args.multiframe, fit_arc=args.fit_arc,
            compare_constraints=args.compare_constraints, output_root=args.output_root)
    except (ValueError, OSError, np.linalg.LinAlgError, cv2.error) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
