"""Automatic line calibration trial for the two fixed gym camera setups."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .artifacts import write_new
from .auto_arc import find_outer_arc
from .court_lines import DEFAULT_MAX_PX, evidence_image, output_path, read_json, reference_hash, save_image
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
    cache_path = Path(handoff).parent / "stage1_intermediate" / "tracked_detections.json"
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


def analyze(handoff, camera=None):
    manifest, reference = load_handoff(handoff)
    session = Path(handoff).parent.name
    camera = camera or ("camera_2" if session.endswith("-2") else "camera_1")
    size = reference.shape[1::-1]
    report = {"session": session, "model": MODEL, "camera_search": camera,
              "status": "detection_failed", "independent_validation": None}
    observations = {}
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


def run(handoff, destination, camera=None):
    destination = output_path(destination)
    _, reference, report, observations = analyze(handoff, camera)
    candidate = report.get("candidate_image_to_court")
    refined = np.asarray(candidate) if candidate is not None else None
    overlay = evidence_image(reference, refined, observations, report["status"].upper())
    write_new(destination / "automatic_fit.json", report)
    save_image(destination / "automatic_overlay.png", overlay)
    print(f"{report['session']}: {report['status']} ({destination})")
    return report


def project_reference(handoff, destination, *, camera, require_arc_check=False,
                      shot_id=None, outcomes_path=None):
    """Fit from one reference frame and export relative shot positions."""
    from .court_model import export_projection

    if camera not in SEARCH_BANDS:
        raise ValueError(f"Unknown camera profile: {camera}")
    destination = output_path(destination)
    manifest, reference, report, observations = analyze(handoff, camera)
    arc_passed = report["status"] == "arc_check_passed"
    lane_passed = report["status"] in {
        "arc_check_passed", "arc_check_failed", "arc_check_insufficient",
    }
    export_shots = lane_passed and (arc_passed or not require_arc_check)
    preview = export_shots and not arc_passed
    candidate = report.get("candidate_image_to_court")
    H = np.asarray(candidate) if candidate is not None else None
    report["method"] = "fixed_view_automatic_court_lines"
    report["reference_sha256"] = reference_hash(handoff, manifest)
    report["observations"] = observations
    report["projection_status"] = (
        "unvalidated_preview" if preview else "accepted" if export_shots else "rejected")
    label = "UNVALIDATED PREVIEW" if preview else report["status"].upper()
    overlay = evidence_image(reference, H, observations, label)

    with TemporaryDirectory(prefix=".auto-calibration-", dir=destination.parent) as temp:
        pending = Path(temp) / destination.name
        if export_shots:
            fit = [(point, None) for marking in observations.values() if marking["role"] == "fit"
                   for point in marking["image"]]
            annotation = {
                "session": report["session"], "model": MODEL, "plane_size": list(SIZE),
                "source_image_size": list(reference.shape[1::-1]), "camera": camera,
                "method": report["method"], "reference_sha256": report["reference_sha256"],
            }
            check_gate = {
                "enforced": not preview, "threshold_court_px": None,
                "threshold_image_px": DEFAULT_MAX_PX,
                "passed": None if report["independent_validation"] is None else arc_passed,
            }
            export_projection(
                handoff, manifest, reference, pending, H, annotation, [], fit, fit,
                "unvalidated_preview" if preview else "automatic_arc_check_passed",
                check_gate, [], [], shot_id=shot_id, outcomes_path=outcomes_path,
                preview_only=preview, line_validation=report, link_directory=destination,
                quiet=True,
            )
        write_new(pending / "line_validation.json", report)
        save_image(pending / "line_validation_overlay.png", overlay)
        pending.rename(destination)
    print(f"{report['session']}: {report['projection_status']} ({report['status']})")
    print(destination / ("run.json" if export_shots else "line_validation.json"))
    return export_shots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("handoff", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--camera", choices=SEARCH_BANDS, help="Default: choose by session suffix")
    args = parser.parse_args()
    try:
        result = run(args.handoff, args.destination, args.camera)
        if result["status"] != "arc_check_passed":
            parser.exit(2)
    except (ValueError, OSError, cv2.error) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
