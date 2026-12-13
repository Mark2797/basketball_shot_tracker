"""Fit a wider court area from a masked Stage 1 clip background."""

import cv2
import numpy as np

from .auto_arc import find_free_throw_arc, find_outer_arc
from .auto_court import detect_markings, reference_person_box, seed_from_lines
from .auto_project import _observed, _transfer
from .auto_sideline import find_right_sideline
from .court_background import MIN_FRAMES, build_background
from .court_lines import DEFAULT_MAX_PX
from .custom_court import MODEL
from .geometry import transform
from .line_geometry import line_errors, offsets_to_polyline, refine_homography

CHECKS = ("right_sideline", "free_throw_arc")
VARIANTS = ("single_frame", "background_straights", "background_straights_and_arc")
ERRORS = (ValueError, OSError, cv2.error, np.linalg.LinAlgError)


def _find_checks(image, camera, support, outer):
    observations, errors = {}, {}
    try:
        side = find_right_sideline(image, camera, support=support)
        observations["right_sideline"] = {"role": "check", "image": side.tolist()}
    except ERRORS as error:
        errors["right_sideline"] = str(error)
    if outer is not None:
        try:
            observations["free_throw_arc"], _ = find_free_throw_arc(image, camera, outer, support)
        except ERRORS as error:
            errors["free_throw_arc"] = str(error)
    else:
        errors["free_throw_arc"] = "Detect the outer stripe to distinguish the inner arc"
    return observations, errors


def _prepare(directory):
    single = _observed(directory)
    camera = single["calibration"]["camera_search"]
    reference = single["reference"]
    handoff, manifest = single["handoff"], single["manifest"]
    person = reference_person_box(handoff, manifest)
    background, support, evidence = build_background(handoff, manifest, reference, camera, person)
    # A single-frame observation from a different session is still independent
    # evidence when that session cannot build a sufficiently supported background.
    reference_support = np.ones(reference.shape[:2], bool)
    if person is not None:
        x1, y1, x2, y2 = person
        reference_support[max(0, int(y1) - 10):int(y2) + 11, max(0, int(x1) - 10):int(x2) + 11] = False
    if single["H"] is not None and "outer_arc" in single["observations"]:
        try:
            inner, _ = find_free_throw_arc(reference, camera, single["observations"]["outer_arc"],
                                           reference_support)
            single["observations"]["free_throw_arc"] = inner
            single["court"]["free_throw_arc"] = transform(single["H"], inner["image"])
        except ERRORS:
            pass

    target = {**single, "background": background, "support": support, "background_evidence": evidence,
              "single": single, "H": None, "observations": {}, "court": {}, "detection_errors": {}}
    if evidence["accepted"] < MIN_FRAMES:
        target["background_error"] = f"Only {evidence['accepted']} stable frames, need {MIN_FRAMES}"
        return target
    try:
        detected, observations = detect_markings(background, camera, support)
        seed, _ = seed_from_lines(detected, reference.shape[1::-1])
        matrix, _ = refine_homography(seed, observations, reference.shape[1::-1])
        if any(error["p90_px"] > 5 for error in line_errors(matrix, observations).values()):
            raise ValueError("Automatic straight markings are inconsistent")
    except ERRORS as error:
        target["background_error"] = str(error)
        return target

    try:
        observations["outer_arc"], _ = find_outer_arc(background, camera, support=support)
    except ERRORS as error:
        target["detection_errors"]["outer_arc"] = str(error)
    checks, errors = _find_checks(background, camera, support, observations.get("outer_arc"))
    observations.update(checks)
    target.update(H=matrix, observations=observations,
                  court={name: transform(matrix, observations[name]["image"])
                         for name in ("outer_arc", *CHECKS) if name in observations})
    target["detection_errors"].update(errors)
    return target


def collect(root, sessions):
    targets = {}
    for session in sessions:
        targets[session] = _prepare(root / session)
        count = targets[session]["background_evidence"]["accepted"]
        print(f"{session}: {count} stable background frames", flush=True)
    return targets


def _sources(session, targets, feature):
    camera = targets[session]["calibration"]["camera_search"]
    group = session.split("-")[0]
    candidates = {}
    for name, candidate in targets.items():
        if name.split("-")[0] == group:
            continue
        if feature == "right_sideline" and candidate["calibration"]["camera_search"] != camera:
            continue
        if feature in candidate["court"]:
            candidates[name] = (candidate, "background")
        elif feature in candidate["single"]["court"]:
            candidates[name] = (candidate["single"], "single_frame")
    return candidates


def _overlap(session, targets, target, feature):
    sources = _sources(session, targets, feature)
    curve, axis, low, high = _transfer([item[0] for item in sources.values()], feature)
    points = np.asarray(target["observations"][feature]["image"])
    coordinates = target["court"][feature][:, axis]
    margin = 5 if feature == "outer_arc" else 0
    samples = points[(coordinates > low + margin) & (coordinates < high - margin)]
    width, height = target["reference"].shape[1::-1]
    min_count, span = {"outer_arc": (20, width * .15),
                       "free_throw_arc": (12, width * .035),
                       "right_sideline": (10, height * .055)}[feature]
    metadata = {"reference_sessions": list(sources), "reference_inputs": {
                    name: item[1] for name, item in sources.items()},
                "scored": len(samples), "detected": len(points),
                "template_interval": [float(low), float(high)]}
    if len(samples) < max(min_count, len(points) * .5) or np.ptp(samples[:, axis]) < span:
        raise ValueError(f"Insufficient overlap for {feature} ({len(samples)}/{len(points)} samples)")
    metadata["image_bounds"] = [samples.min(axis=0).tolist(), samples.max(axis=0).tolist()]
    return curve, samples, metadata


def _p90(H, samples, curve):
    predicted = transform(np.linalg.inv(H), curve)
    return float(np.percentile(np.linalg.norm(offsets_to_polyline(samples, predicted), axis=1), 90))


def evaluate(session, targets):
    prepared = targets[session]
    # Freeze the points and template interval before comparing any of the Hs.
    evidence = prepared if prepared["H"] is not None else prepared["single"]
    report = {"session": session, "court_model": MODEL, "status": "rejected",
              "method": "multiframe_background_straights_and_transferred_arc",
              "export_calibration_status": "automatic_multiframe_check_passed",
              "threshold_image_px": DEFAULT_MAX_PX, "background": prepared["background_evidence"],
              "reason": prepared.get("background_error"), "checks": {}, "arc_fit": {},
              "comparison": {variant: {} for variant in VARIANTS},
              "comparison_observation_input": "background" if evidence is prepared else "single_frame"}
    hypotheses = dict(zip(VARIANTS, (prepared["single"]["H"], prepared["H"], None)))
    fit = {key: value for key, value in prepared["observations"].items() if value["role"] == "fit"}
    if prepared["H"] is not None:
        try:
            if "outer_arc" not in prepared["court"]:
                raise ValueError(prepared["detection_errors"].get("outer_arc", "Outer arc unavailable"))
            arc_model, fit_samples, metadata = _overlap(session, targets, prepared, "outer_arc")
            extended = {**fit, "outer_arc": {"role": "fit", "image": fit_samples.tolist()}}
            refined, loss = refine_homography(prepared["H"], extended, prepared["reference"].shape[1::-1],
                                              fit_curves={"outer_arc": arc_model})
            straight_metrics = line_errors(refined, fit)
            if any(metrics["p90_px"] > 5 for metrics in straight_metrics.values()):
                raise ValueError("The wider fit made the straight marking alignment inconsistent")
            hypotheses[VARIANTS[-1]] = refined
            fit = extended
            report["arc_fit"] = {**metadata, **loss,
                                 "initial_p90_px": _p90(prepared["H"], fit_samples, arc_model),
                                 "refined_p90_px": _p90(refined, fit_samples, arc_model)}
        except ERRORS as error:
            report["reason"] = str(error)

    curves, used = {}, {}
    selected_H = hypotheses[VARIANTS[-1]]
    for feature in CHECKS:
        try:
            if feature not in evidence["court"]:
                raise ValueError(prepared["detection_errors"].get(feature, "Independent marking unavailable"))
            curve, points, metadata = _overlap(session, targets, evidence, feature)
            used[feature] = points
            for variant, H in hypotheses.items():
                if H is not None:
                    report["comparison"][variant][feature] = _p90(H, points, curve)
            metric = report["comparison"][VARIANTS[-1]].get(feature)
            report["checks"][feature] = {**metadata, "transferred_p90_px": metric,
                                          "passed": metric is not None and metric <= DEFAULT_MAX_PX}
            display_H = selected_H if selected_H is not None else evidence["H"]
            curves[feature] = transform(np.linalg.inv(display_H), curve)
        except ERRORS as error:
            report["checks"][feature] = {"passed": False, "reason": str(error)}

    if all(check["passed"] for check in report["checks"].values()):
        report["status"] = "passed"
    display_H = selected_H if selected_H is not None else evidence["H"]
    observations = {**prepared["observations"], **fit}
    return {**prepared, "H": display_H, "observations": observations}, report, curves, used
