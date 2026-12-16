"""Automatic line calibration for the two fixed gym camera setups."""

from pathlib import Path

import cv2
import numpy as np

from .artifacts import write_new
from .auto_arc import find_outer_arc
from .court_lines import DEFAULT_MAX_PX, evidence_image, read_json, reference_hash, save_image
from .custom_court import MODEL, SIZE
from .geometry import load_handoff
from .line_geometry import SEGMENTS, line_errors, refine_homography

# Coarse fixed-view search bands: image-height intercept at image center,
# x extent for fragment centers, and native-image slope. These describe
# windows in which to look, rather than point correspondences.
SEARCH_BANDS = {
    "camera_1": {
        "baseline": ((.638, .684), (.45, .98), (.055, .11)),
        "left_lane": ((.611, .653), (.19, .44), (-.145, -.087)),
        "right_lane": ((.69, .728), (.39, .64), (-.225, -.157)),
        "free_throw_line": ((.738, .791), (.17, .41), (.106, .157)),
    },
    "camera_2": {
        "baseline": ((.394, .445), (.46, .97), (.149, .186)),
        "left_lane": ((.356, .399), (.15, .43), (-.135, -.090)),
        "right_lane": ((.446, .483), (.30, .60), (-.215, -.152)),
        "free_throw_line": ((.573, .633), (.14, .34), (.235, .283)),
    },
}


def fragments(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        raise ValueError("No straight fragments found")
    lines = lines.reshape(-1, 2, 2)
    delta = lines[:, 1] - lines[:, 0]
    length = np.linalg.norm(delta, axis=1)
    take = (length > image.shape[1] * .035) & (np.abs(delta[:, 0]) >= 1)
    lines, delta, length = lines[take], delta[take], length[take]
    slope = delta[:, 1] / delta[:, 0]
    return gray, lines, length, slope


def _sample_center(gray, slope, y_center, lines):
    height, width = gray.shape
    normals = np.array([-slope, 1.0]) / np.hypot(slope, 1)
    across = np.arange(-5, 6)[:, None] * normals
    xs = np.unique(np.rint(np.concatenate([
        np.linspace(min(a[0], b[0]) + 8, max(a[0], b[0]) - 8, 9)
        for a, b in lines
    ])).astype(int))
    pts = np.column_stack((xs, y_center + slope * (xs - width / 2)))

    def intensities(coordinates):
        x, y = np.rint(coordinates).astype(int).T
        return gray[np.clip(y, 0, height - 1), np.clip(x, 0, width - 1)].astype(float)

    obs = []
    for point in pts:
        search = point + across
        center = intensities(search)
        contrast = np.minimum(intensities(search - 4 * normals),
                              intensities(search + 4 * normals)) - center
        best = int(np.argmax(contrast - .6 * np.abs(np.arange(-5, 6))))
        if contrast[best] >= 6 and np.all(search[best] >= 0) and np.all(search[best] < [width, height]):
            obs.append(search[best])
    points = np.asarray(obs)
    if len(points) < 5 or np.ptp(points[:, 0]) < .06 * width:
        raise ValueError("Insufficient dark-paint support")
    return points


def detect_markings(image, camera, support_mask=None):
    height, width = image.shape[:2]
    gray, lines, length, slope = fragments(image)
    centers = lines.mean(axis=1)
    at_center = centers[:, 1] + slope * (width / 2 - centers[:, 0])
    detected = {}
    observations = {}
    for name, (y_band, x_band, slope_band) in SEARCH_BANDS[camera].items():
        take = np.where((at_center >= height * y_band[0]) & (at_center <= height * y_band[1])
                        & (centers[:, 0] >= width * x_band[0]) & (centers[:, 0] <= width * x_band[1])
                        & (slope >= slope_band[0]) & (slope <= slope_band[1]))[0]
        if not len(take):
            raise ValueError(f"{name}: no fragments in the search band")
        candidates = []
        for index in take:
            residual = (lines[take, :, 1] - at_center[index]
                        - slope[index] * (lines[take, :, 0] - width / 2))
            support = take[np.max(np.abs(residual), axis=1) < width * .003]
            candidates.append((length[support].sum(), index, support))
        for _, index, support in sorted(candidates, key=lambda item: item[0], reverse=True):
            try:
                pixels = _sample_center(gray, slope[index], at_center[index], lines[support])
            except ValueError:
                continue
            if support_mask is not None:
                x, y = np.rint(pixels).astype(int).T
                pixels = pixels[support_mask[np.minimum(y, height - 1), np.minimum(x, width - 1)]]
                if len(pixels) < 5 or np.ptp(pixels[:, 0]) < .06 * width:
                    continue
            vx, vy, x0, y0 = cv2.fitLine(pixels.astype(np.float32), cv2.DIST_HUBER, 0, .01, .01).ravel()
            detected[name] = np.array([vy, -vx, vx * y0 - vy * x0])
            observations[name] = {"role": "fit", "image": pixels.tolist()}
            break
        if name not in detected:
            raise ValueError(f"{name}: no coherent dark floor marking")
    return detected, observations


def seed_from_lines(detected, image_size):
    intersections = [("baseline", "left_lane"), ("baseline", "right_lane"),
                     ("free_throw_line", "right_lane"), ("free_throw_line", "left_lane")]

    def cross(a, b):
        point = np.cross(a, b)
        if abs(point[2]) < 1e-5:
            raise ValueError("Detected markings have no finite court corners")
        return point[:2] / point[2]

    template_lines = {k: np.cross(*np.column_stack((v, np.ones(2))))
                      for k, v in SEGMENTS.items() if len(v) == 2}
    source = np.array([cross(detected[a], detected[b]) for a, b in intersections], np.float32)
    target = np.array([cross(template_lines[a], template_lines[b]) for a, b in intersections])
    width, height = image_size
    if (not cv2.isContourConvex(source) or abs(cv2.contourArea(source, oriented=True)) < .006 * width * height
            or np.any(source < 0) or np.any(source >= [width, height])
            or not (source[0, 0] < source[1, 0] and source[3, 0] < source[2, 0]
                    and source[0, 1] < source[3, 1] and source[1, 1] < source[2, 1])):
        raise ValueError("Detected lane corners do not have the expected order or coverage")
    H, _ = cv2.findHomography(source, target, method=0)
    if H is None:
        raise ValueError("Could not initialize H from detected intersections")
    return H, source.tolist()


def reference_person_box(handoff, manifest):
    """Use a Stage 1 detection only if it belongs to this source frame."""
    cache_path = Path(handoff).parent / "tracking" / "tracked_detections.json"
    if not cache_path.is_file():
        return None
    data = read_json(cache_path)
    metadata = data.get("metadata", {})
    if any(metadata.get(key) != manifest["metadata"].get(key)
           for key in ("source_video", "width", "height")):
        return None
    frame_id = manifest["reference_frame"].get("source_frame_id")
    if frame_id is None:
        return None
    for frame in data.get("frames", []):
        if frame.get("frame_id") == frame_id:
            bbox = (frame.get("person") or {}).get("bbox")
            if bbox is None:
                return None
            bbox = np.asarray(bbox, dtype=float)
            if bbox.shape == (4,) and np.isfinite(bbox).all() and np.all(bbox[:2] < bbox[2:]):
                return bbox.tolist()
            return None
    return None


def analyze(handoff, camera, session):
    manifest, reference = load_handoff(handoff)
    size = reference.shape[1::-1]
    report = {"session": session, "model": MODEL, "camera_search": camera,
              "status": "detection_failed", "independent_validation": None}
    observations = {}
    if not manifest["shots"]:
        report["status"] = "skipped_no_shots"
        return manifest, reference, report, observations
    refined = None
    try:
        detected, observations = detect_markings(reference, camera)
        seed, corners = seed_from_lines(detected, size)
        refined, loss = refine_homography(seed, observations, size)
        metrics = line_errors(refined, observations)
        report.update(status="automatic_fit_unvalidated" if all(
            row["p90_px"] <= 5 for row in metrics.values()) else "inconsistent_fit",
            automatic_corners=corners, fit_loss=loss, initial=line_errors(seed, observations),
            refined=metrics, candidate_image_to_court=refined.tolist())
    except (ValueError, np.linalg.LinAlgError, cv2.error) as error:
        report["reason"] = str(error)

    if report["status"] == "automatic_fit_unvalidated":
        try:
            bbox = reference_person_box(handoff, manifest)
            arc, counts = find_outer_arc(reference, camera, bbox)
            initial = line_errors(seed, {"outer_arc": arc})["outer_arc"]
            result = line_errors(refined, {"outer_arc": arc})["outer_arc"]
            passed = result["p90_px"] <= DEFAULT_MAX_PX
            report["independent_validation"] = {
                "feature": "outer_arc", "threshold_image_px": DEFAULT_MAX_PX, "passed": passed,
                "points_image": arc["image"], "regional_sample_counts": counts,
                "person_box_masked": bbox is not None, "initial": initial, "refined": result,
            }
            observations["outer_arc"] = arc
            report["status"] = "arc_check_passed" if passed else "arc_check_failed"
        except (ValueError, OSError, np.linalg.LinAlgError, cv2.error) as error:
            report["status"] = "arc_check_insufficient"
            report["reason"] = str(error)

    return manifest, reference, report, observations


def project_reference(handoff, destination, *, session, camera):
    """Fit four lines on frame zero. The arc is only a validation feature."""
    from .artifacts import source_provenance
    from .court_model import template_spec
    from .geometry import transform

    manifest, reference, report, observations = analyze(handoff, camera, session)
    spec = template_spec(MODEL)
    status = {
        "arc_check_passed": "automatic_arc_check_passed",
        "arc_check_failed": "unvalidated_preview",
        "arc_check_insufficient": "unvalidated_preview",
        "skipped_no_shots": "skipped_no_shots",
    }.get(report["status"], "failed")
    report.update(method="fixed_view_automatic_court_lines", observations=observations,
                  projection_status=status, reference_sha256=reference_hash(handoff, manifest))
    destination.mkdir(parents=True, exist_ok=False)
    write_new(destination / "line_validation.json", report)
    H = hull = None
    if status in ("automatic_arc_check_passed", "unvalidated_preview"):
        H = np.asarray(report["candidate_image_to_court"])
        points = [p for marking in observations.values() if marking["role"] == "fit" for p in marking["image"]]
        hull = cv2.convexHull(np.asarray(points, np.float32))
    overlay = evidence_image(reference, H, observations, f"{camera} | {status}")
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
                   outside_template_canvas=None, outside_half_court=None)
        if H is not None and original is not None:
            try:
                x, y = map(float, transform(H, [original])[0])
            except ValueError as exc:
                row["projection_error"] = str(exc)
            else:
                row.update(court_x_relative=(x - 500) / 900, court_y_relative=(y - 100) / 900,
                           outside_fit_hull=cv2.pointPolygonTest(hull, tuple(map(float, original)), False) < 0,
                           outside_template_canvas=not (0 <= x < SIZE[0] and 0 <= y < SIZE[1]))
        rows.append(row)
    projection = dict(schema_version="1.0", session=session, court_model=MODEL, court_units=spec["units"],
                      coordinate_origin="baseline_center; x right, y into court", coordinate_fields=spec["fields"],
                      calibration_status=status, camera=camera, method=report["method"],
                      source_to_court_homography=H.tolist() if H is not None else None,
                      shots=rows, **source_provenance(handoff, manifest, destination))
    path = destination / "court_projection.json"
    write_new(path, projection)
    return path
