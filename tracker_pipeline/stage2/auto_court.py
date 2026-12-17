"""Detect and verify court geometry from a single reference frame."""

from pathlib import Path

import cv2
import numpy as np

from .artifacts import source_provenance, write_new
from .auto_court_geometry import calibrate
from .court_lines import evidence_image, read_json, reference_hash, save_image
from .court_model import template_spec
from .custom_court import MODEL, SIZE
from .geometry import load_handoff, transform


def reference_detections(handoff, manifest):
    """Return tracked detections only for the matching source and frame."""
    tracking = Path(handoff).parent / "tracking"
    cache_path = tracking / "tracked_detections.json"
    frame_id = manifest["reference_frame"].get("source_frame_id")
    if frame_id is None or not cache_path.is_file():
        return {}
    run_path = tracking / "run.json"
    if (not run_path.is_file() or
            read_json(run_path).get("source_sha256") != manifest.get("source_sha256")):
        return {}
    data = read_json(cache_path)
    if data.get("metadata") != manifest["metadata"]:
        return {}
    return next((frame for frame in data["frames"] if frame["frame_id"] == frame_id), {})


def detection_box(detection):
    bbox = (detection or {}).get("bbox")
    if bbox is not None:
        bbox = np.asarray(bbox, dtype=float)
        if bbox.shape == (4,) and np.isfinite(bbox).all() and np.all(bbox[:2] < bbox[2:]):
            return bbox.tolist()
    return None


def project_reference(handoff, destination, *, session):
    """Export relative shot positions after a held-out marking passes."""
    manifest, reference = load_handoff(handoff)
    spec = template_spec(MODEL)
    H = hull = validation_hull = None
    if manifest["shots"]:
        detections = reference_detections(handoff, manifest)
        report, observations = calibrate(reference, detection_box(detections.get("person")),
                                         detection_box(detections.get("hoop")))
        status = "failed"
        if report["status"] == "court_check_passed":
            status = "automatic_court_check_passed"
            H = np.asarray(report["candidate_image_to_court"])
            fit = [p for marking in observations.values() if marking["role"] == "fit"
                   for p in marking["image"]]
            checks = [p for marking in observations.values() if marking["role"] == "check"
                      for p in marking["image"]]
            hull = cv2.convexHull(np.asarray(fit, np.float32))
            validation_hull = cv2.convexHull(np.asarray(fit + checks, np.float32))
    else:
        status = "skipped_no_shots"
        observations = {}
        report = {"method": "automatic_court_geometry", "status": status, "independent_validation": None}
    report.update(session=session, model=MODEL, observations=observations,
                  projection_status=status, reference_sha256=reference_hash(handoff, manifest))
    destination.mkdir(parents=True, exist_ok=False)
    write_new(destination / "line_validation.json", report)
    overlay = evidence_image(reference, H, observations, status)
    save_image(destination / "line_validation_overlay.png", overlay)

    rows = []
    for shot in manifest["shots"]:
        original = shot.get("ground_contact_point")
        row = {k: shot.get(k) for k in ("shot_id", "original_shot_id", "candidate_id", "release",
                                        "keyframe", "point_method", "localization_status",
                                        "first_source_timestamp", "last_source_timestamp")}
        row.update(session=session, calibration_status=status,
                   source_time_s=shot["keyframe"]["source_timestamp"],
                   image_x=original[0] if original is not None else None,
                   image_y=original[1] if original is not None else None,
                   release_frame=shot["release"]["source_frame_id"],
                   court_x_relative=None, court_y_relative=None, outside_fit_hull=None,
                   outside_validation_hull=None, outside_template_canvas=None, outside_half_court=None)
        if H is not None and original is not None:
            try:
                x, y = map(float, transform(H, [original])[0])
            except ValueError as exc:
                row["projection_error"] = str(exc)
            else:
                row.update(court_x_relative=(x - 500) / 900, court_y_relative=(y - 100) / 900,
                           outside_fit_hull=cv2.pointPolygonTest(hull, tuple(map(float, original)), False) < 0,
                           outside_validation_hull=cv2.pointPolygonTest(
                               validation_hull, tuple(map(float, original)), False) < 0,
                           outside_template_canvas=not (0 <= x < SIZE[0] and 0 <= y < SIZE[1]))
        rows.append(row)
    projection = dict(schema_version="1.0", session=session, court_model=MODEL, court_units=spec["units"],
                      coordinate_origin="baseline_center; x right, y into court", coordinate_fields=spec["fields"],
                      calibration_status=status, camera=None, method=report["method"],
                      source_to_court_homography=H.tolist() if H is not None else None,
                      shots=rows, **source_provenance(handoff, manifest, destination))
    path = destination / "court_projection.json"
    write_new(path, projection)
    return path
