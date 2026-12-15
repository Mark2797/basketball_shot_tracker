"""Manual Stage 1 image-to-court projection (custom relative court or legacy NBA).

The custom template follows the supplied sketch; its dimensions are unverified.
Legacy NBA annotations remain supported, but new annotations default to custom.
See stage2/README.md before interpreting projected positions.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from .geometry import estimate, load_handoff, mark, transform
from .artifacts import (default_outcomes_path, ensure_outcomes, relative_path,
                        shot_source, source_provenance, write_new, write_run_index)


SIZE = (1000, 1000)
PX_PER_FOOT = 18
RIM_Y = 5.25
ARC_RADIUS = 23.75
ARC_JOIN_Y = RIM_Y + float(np.sqrt(ARC_RADIUS**2 - 22**2))


def canvas_point(x, y):
    return [int(round(500 + PX_PER_FOOT * x)), int(round(920 - PX_PER_FOOT * y))]


# All positions are on painted floor markings, never on the elevated hoop.
LANDMARKS = {
    "1": ("left lane/baseline corner", (-8, 0)),
    "2": ("right lane/baseline corner", (8, 0)),
    "3": ("left lane/free-throw corner", (-8, 19)),
    "4": ("right lane/free-throw corner", (8, 19)),
    "5": ("top of free-throw circle", (0, 25)),
    "6": ("left free-throw circle/line junction", (-6, 19)),
    "7": ("right free-throw circle/line junction", (6, 19)),
    "8": ("top of three-point arc", (0, RIM_Y + ARC_RADIUS)),
    "9": ("left three-point arc/straight junction", (-22, ARC_JOIN_Y)),
    "10": ("right three-point arc/straight junction", (22, ARC_JOIN_Y)),
    "11": ("left baseline/sideline corner", (-25, 0)),
    "12": ("right baseline/sideline corner", (25, 0)),
    "13": ("left midcourt/sideline corner", (-25, 47)),
    "14": ("right midcourt/sideline corner", (25, 47)),
}


def court_image(markers=True):
    image = np.full((SIZE[1], SIZE[0], 3), 248, np.uint8)

    def line(a, b, color=(70, 70, 70), thick=2):
        cv2.line(image, tuple(canvas_point(*a)), tuple(canvas_point(*b)), color, thick, cv2.LINE_AA)

    line((-25, 0), (25, 0), thick=3)
    line((-25, 47), (25, 47), thick=3)
    line((-25, 0), (-25, 47), thick=3)
    line((25, 0), (25, 47), thick=3)
    for side in (-8, 8):
        line((side, 0), (side, 19))
    line((-8, 19), (8, 19))
    for radius, cy, start, end in ((6, 19, 0, np.pi), (4, RIM_Y, 0, np.pi)):
        angles = np.linspace(start, end, 100)
        xy = np.asarray([canvas_point(radius * np.cos(a), cy + radius * np.sin(a))
                         for a in angles], dtype=np.int32)
        cv2.polylines(image, [xy], False, (70, 70, 70), 2, cv2.LINE_AA)
    x_values = np.linspace(-22, 22, 160)
    arc = np.asarray([canvas_point(x, RIM_Y + np.sqrt(ARC_RADIUS**2 - x**2))
                      for x in x_values], dtype=np.int32)
    cv2.polylines(image, [arc], False, (70, 70, 70), 2, cv2.LINE_AA)
    for side in (-22, 22):
        line((side, 0), (side, ARC_JOIN_Y))
    if markers:
        cv2.putText(image, "NBA HALF-COURT TEMPLATE (ASSUMED)", (130, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 2)
        for key, (_, xy) in LANDMARKS.items():
            mark(image, canvas_point(*xy), key, (0, 125, 220))
    return image


def template_spec(name):
    if name in ("custom", "custom_reference_half_court_v1"):
        from . import custom_court
        return {"model": custom_court.MODEL, "landmarks": custom_court.LANDMARKS,
                "annotation_landmarks": custom_court.ANNOTATION_LANDMARKS,
                "point": custom_court.canvas_point, "image": custom_court.court_image,
                "units": "relative_court_width", "label": "CUSTOM COURT (RELATIVE)",
                "fields": ["court_x_relative", "court_y_relative"],
                "assumption": "Custom sketch proportions; actual court dimensions unverified"}
    if name in ("nba", "assumed_nba_half_court"):
        return {"model": "assumed_nba_half_court", "landmarks": LANDMARKS,
                "point": canvas_point, "image": court_image,
                "units": "feet_if_actual_court_matches_nba", "label": "NBA TEMPLATE (ASSUMED)",
                "fields": ["court_x_ft_assumed", "court_y_ft_assumed"],
                "assumption": "NBA half-court; actual gym dimensions unverified"}
    raise ValueError(f"Unknown court template: {name}")


def annotate(handoff, annotation_path, fit_count=4, check_count=1, template="custom"):
    spec = template_spec(template)
    landmarks = spec.get("annotation_landmarks", spec["landmarks"])
    if fit_count < 4 or check_count < 1 or fit_count + check_count > len(landmarks):
        raise ValueError(f"Need >=4 fit and >=1 check landmarks, at most {len(landmarks)} total")
    manifest, reference = load_handoff(handoff)
    annotation_path = Path(annotation_path)
    if annotation_path.exists():
        raise ValueError(f"Annotation already exists; choose a new filename: {annotation_path}")
    from .court_annotator import collect_pairs
    print("A single window will open. Select a numbered BUTTON, then the source floor.", flush=True)
    print(f"First {fit_count} pairs fit H; next {check_count} are independent checks.", flush=True)
    for key, (name, _) in landmarks.items():
        print(f"  {key}: {name}", flush=True)
    pairs = collect_pairs(reference, spec["image"](), landmarks, spec["point"],
                          fit_count, check_count, spec["label"])
    annotation_path.parent.mkdir(parents=True, exist_ok=True)
    annotation_path.write_text(json.dumps({
        "session": Path(handoff).parent.name,
        "source_image_size": [manifest["metadata"]["width"], manifest["metadata"]["height"]],
        "plane_size": list(SIZE),
        "model": spec["model"],
        "court_units": spec["units"],
        "model_assumption": spec["assumption"],
        "pairs": pairs,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {annotation_path}")


def read_pairs(annotation_path, manifest, session):
    with Path(annotation_path).open(encoding="utf-8") as stream:
        payload = json.load(stream)
    size = [manifest["metadata"]["width"], manifest["metadata"]["height"]]
    spec = template_spec(payload.get("model"))
    landmarks = spec["landmarks"]
    if (payload.get("session") != session or payload.get("source_image_size") != size
            or payload.get("plane_size") != list(SIZE)):
        raise ValueError("Annotation does not match this session or court model")
    entries = payload.get("pairs", [])
    if payload.get("status", "confirmed") != "confirmed":
        raise ValueError("Candidate annotations must be confirmed before projection")
    if len(entries) < 5 or len({e.get("landmark") for e in entries}) != len(entries):
        raise ValueError("Need at least five distinct named court landmarks")
    fit, check = [], []
    for i, entry in enumerate(entries):
        key = entry.get("landmark")
        if key not in landmarks or entry.get("role") not in ("fit", "check"):
            raise ValueError(f"Invalid landmark or role at pair {i + 1}")
        source = np.asarray(entry.get("image"), dtype=float)
        target = spec["point"](*landmarks[key][1])
        if (source.shape != (2,) or not np.isfinite(source).all()
                or not (0 <= source[0] < size[0] and 0 <= source[1] < size[1])
                or entry.get("plane") != target):
            raise ValueError(f"Invalid coordinate at pair {i + 1}")
        (fit if entry["role"] == "fit" else check).append((source, target))
    if len(fit) < 4 or not check:
        raise ValueError("Need at least four fit and one independent check landmarks")
    sources = np.asarray([p for p, _ in fit], np.float32)
    span = np.ptp(sources, axis=0)
    area_fraction = cv2.contourArea(cv2.convexHull(sources)) / (size[0] * size[1])
    if (len(np.unique(sources, axis=0)) != len(sources)
            or np.any(span < np.asarray(size) * [.15, .05]) or area_fraction < .005):
        raise ValueError("Fit landmarks are repeated, clustered or degenerate; spread across the visible floor")
    return fit, check, entries


def load_reusable_h(projection_path, session, image_size):
    source = json.loads(Path(projection_path).read_text(encoding="utf-8"))
    source_session = source.get("session")
    if (not isinstance(source_session, str)
            or source_session.endswith("-2") != session.endswith("-2")):
        raise ValueError("Source and target must belong to the same camera group (-2 or no suffix)")
    if (source.get("variant") != "raw" or source.get("source_coordinate_system") != "original_pixels"
            or source.get("distortion_model") is not None):
        raise ValueError("Reusing H requires a projection in original image pixels")
    annotation = source.get("annotation")
    if (not isinstance(annotation, dict) or annotation.get("session") != source_session
            or annotation.get("source_image_size") != list(image_size)
            or annotation.get("plane_size") != list(SIZE)
            or annotation.get("model") != source.get("court_model")):
        raise ValueError("Source calibration must match the target image resolution and court model")
    matrix = np.asarray(source.get("source_to_court_homography"), dtype=float)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or np.linalg.matrix_rank(matrix) != 3):
        raise ValueError("Source homography must be a finite, nonsingular 3 x 3 matrix")
    fit = [(pair["image"], pair["plane"]) for pair in annotation.get("pairs", [])
           if pair.get("role") == "fit"]
    points = np.asarray([p for p, _ in fit], dtype=np.float32)
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 4
            or not np.isfinite(points).all() or cv2.contourArea(cv2.convexHull(points)) <= 0):
        raise ValueError("Source calibration lacks a valid fit-point hull")
    return matrix, annotation, fit


def project(handoff, annotation_path, destination, shot_id=None, max_check_error=30,
            distortion_path=None, preview_only=False, outcomes_path=None, *, reuse_projection=None):
    if not np.isfinite(max_check_error) or max_check_error <= 0:
        raise ValueError("max_check_error must be positive and finite")
    manifest, reference = load_handoff(handoff)
    session = Path(handoff).parent.name
    destination = Path(destination)
    reused = reuse_projection is not None
    distortion = None
    geometry_reference = reference
    if reused:
        if annotation_path is not None or distortion_path is not None or preview_only:
            raise ValueError("Reuse H requires only the saved raw-pixel projection")
        H, annotation, fit = load_reusable_h(reuse_projection, session, reference.shape[1::-1])
        raw_fit = fit
        entries = []
        fit_error, check_error = [], []
        calibration_status = "reused_h_unvalidated"
        check_gate = {"enforced": False, "threshold_court_px": None, "passed": None}
    else:
        annotation = json.loads(Path(annotation_path).read_text(encoding="utf-8"))
        fit, check, entries = read_pairs(annotation_path, manifest, session)
        raw_fit = fit
        if distortion_path is not None:
            from .distortion import read_model, undistort_points, undistort_image
            distortion = read_model(distortion_path, session, reference.shape[1::-1])
            fit = [(undistort_points([p], distortion)[0], q) for p, q in fit]
            check = [(undistort_points([p], distortion)[0], q) for p, q in check]
            geometry_reference = undistort_image(reference, distortion)
        H, fit_error, check_error = estimate(fit, check, None if preview_only else max_check_error)
        fit_error, check_error = fit_error.tolist(), check_error.tolist()
        calibration_status = "unvalidated_preview" if preview_only else "check_gate_passed"
        check_gate = {"enforced": not preview_only, "threshold_court_px": max_check_error,
                      "passed": max(check_error) <= max_check_error}
    return export_projection(
        handoff, manifest, reference, destination, H, annotation, entries, fit, raw_fit,
        calibration_status, check_gate, fit_error, check_error,
        shot_id=shot_id, distortion=distortion, geometry_reference=geometry_reference,
        outcomes_path=outcomes_path, preview_only=preview_only, reuse_projection=reuse_projection,
    )


def export_projection(handoff, manifest, reference, destination, H, annotation, entries, fit, raw_fit,
                      calibration_status, check_gate, fit_error, check_error, *, shot_id=None,
                      distortion=None, geometry_reference=None, outcomes_path=None, preview_only=False,
                      reuse_projection=None, line_validation=None, link_directory=None, quiet=False,
                      validation_points=None):
    """Export accepted geometry or an explicitly requested legacy preview."""
    from .distortion import undistort_points

    session = Path(handoff).parent.name
    destination = Path(destination)
    link_directory = destination if link_directory is None else Path(link_directory)
    geometry_reference = reference if geometry_reference is None else geometry_reference
    reused = reuse_projection is not None
    spec = template_spec(annotation.get("model"))
    custom = spec["model"] == "custom_reference_half_court_v1"
    chosen = [s for s in manifest["shots"] if shot_id is None or s["shot_id"] == shot_id]
    if not chosen:
        raise ValueError(f"Shot ID {shot_id} is absent from {session}")
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(f"Choose a new empty output directory: {destination}")
    provenance = source_provenance(handoff, manifest, link_directory)
    outcomes_path = Path(outcomes_path) if outcomes_path is not None else default_outcomes_path(link_directory)
    if outcomes_path.resolve().is_relative_to(link_directory.resolve()):
        raise ValueError("Outcome decisions must be stored outside the per-run output directory")
    ensure_outcomes(outcomes_path, handoff, manifest, session, provenance["source_manifest_sha256"])
    destination.mkdir(parents=True, exist_ok=True)
    hull = cv2.convexHull(np.asarray([p[0] for p in fit], np.float32))
    validation_hull = None
    if validation_points is not None:
        validation_hull = cv2.convexHull(np.vstack((hull.reshape(-1, 2), validation_points)).astype(np.float32))
    overlay = geometry_reference.copy()
    chart = spec["image"](False)
    cv2.putText(chart, spec["label"], (80, 960), cv2.FONT_HERSHEY_SIMPLEX, .7, (45, 45, 45), 2)
    # Inverse-project the template for floor-line inspection in the same
    # geometry coordinates used by H (raw or corrected pixels).
    template = spec["image"](False)
    template_mask = (np.min(template, axis=2) < 180).astype(np.uint8) * 255
    line_mask = cv2.warpPerspective(template_mask, np.linalg.inv(H),
                                    (reference.shape[1], reference.shape[0]))
    line_overlay = geometry_reference.copy()
    visible = line_mask > 100
    line_overlay[visible] = (line_overlay[visible] * .35 + np.array([0, 180, 255]) * .65).astype(np.uint8)
    for entry in entries:
        xy = entry["image"] if distortion is None else undistort_points([entry["image"]], distortion)[0]
        mark(overlay, xy, entry["landmark"], (0, 150, 0))
    rows = []
    for shot in chosen:
        original = shot.get("ground_contact_point")
        point = None
        outside = None
        if original is not None:
            geometry_point = np.asarray(original, dtype=float)
            if geometry_point.shape != (2,) or not np.isfinite(geometry_point).all():
                raise ValueError(f"Invalid ground point for shot {shot['shot_id']}")
            if distortion is not None:
                geometry_point = undistort_points([original], distortion)[0]
            point = transform(H, [geometry_point])[0]
            outside = cv2.pointPolygonTest(hull, tuple(map(float, geometry_point)), False) < 0
            color = (0, 100, 220) if shot["localization_status"] == "uncertain" else (175, 90, 30)
            if outside:
                color = (40, 40, 200)
            mark(overlay, geometry_point, shot["shot_id"], color)
            if 0 <= point[0] < SIZE[0] and 0 <= point[1] < SIZE[1]:
                mark(chart, point, shot["shot_id"], color)
        x_field, y_field = spec["fields"]
        coordinates = {x_field: None, y_field: None}
        if point is not None:
            coordinates = {x_field: (float(point[0]) - 500) / (900 if custom else PX_PER_FOOT),
                           y_field: ((float(point[1]) - 100) / 900 if custom else
                                     (920 - float(point[1])) / PX_PER_FOOT)}
        rows.append({
            "session": session, "shot_id": shot["shot_id"],
            "source_time_s": shot["keyframe"]["source_timestamp"],
            "image_x": None if original is None else float(original[0]),
            "image_y": None if original is None else float(original[1]),
            **coordinates,
            "localization_status": shot["localization_status"],
            "outside_fit_hull": outside,
            "outside_template_canvas": None if point is None else not (0 <= point[0] < SIZE[0] and 0 <= point[1] < SIZE[1]),
            "outside_half_court": None if point is None or custom else not (
                50 <= point[0] <= 950 and 74 <= point[1] <= 920),
            "calibration_status": calibration_status,
        })
        if validation_hull is not None:
            rows[-1]["outside_validation_hull"] = (None if point is None else
                cv2.pointPolygonTest(validation_hull, tuple(map(float, geometry_point)), False) < 0)
    report = {
        "schema_version": "1.0",
        "session": session,
        **provenance,
        "outcomes_path": relative_path(outcomes_path, link_directory),
        "court_model": spec["model"],
        "court_units": spec["units"],
        "coordinate_fields": spec["fields"],
        "coordinate_origin": "baseline_center; x right, y into court",
        "model_assumption": spec["assumption"],
        "variant": "raw" if distortion is None else "estimated_distortion",
        "calibration_status": calibration_status,
        "check_gate": check_gate,
        "source_coordinate_system": "original_pixels" if distortion is None else "undistorted_pixels_same_K",
        "distortion_model": distortion,
        "annotation": annotation,
        "source_to_court_homography": H.tolist(),
        "check_landmarks": [e["landmark"] for e in entries if e["role"] == "check"],
        "fit_coverage_image_fraction": float(cv2.contourArea(cv2.convexHull(np.asarray([p for p, _ in raw_fit], np.float32))) / (reference.shape[0] * reference.shape[1])),
        "fit_error_court_pixels": fit_error,
        "held_out_error_court_pixels": check_error,
        "shots": [{**row, **shot_source(shot)} for row, shot in zip(rows, chosen)],
    }
    if reused:
        report["homography_source"] = {
            "session": annotation["session"],
            "projection_path": relative_path(reuse_projection, link_directory),
        }
    if line_validation is not None:
        report["held_out_line_validation"] = line_validation
    write_new(destination / "calibration.json", annotation)
    (destination / "court_projection.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (destination / "shot_locations.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name, image in (("source_overlay.png", overlay), ("court_chart.png", chart),
                        ("court_lines_overlay.png", line_overlay)):
        if preview_only or reused:
            label = ("REUSED H - TARGET ALIGNMENT NOT VALIDATED" if reused
                     else "UNVALIDATED PREVIEW - CHECK GATE NOT ENFORCED")
            cv2.putText(image, label,
                        (20, image.shape[0] - (85 if name == "court_chart.png" else 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 0, 200), 2)
        if not cv2.imwrite(str(destination / name), image):
            raise OSError(f"Could not write {name}")
    if distortion is not None:
        if not cv2.imwrite(str(destination / "undistorted_reference.png"), geometry_reference):
            raise OSError("Could not write undistorted reference")
    write_run_index(destination, report, outcomes_path, line_validation=line_validation is not None,
                    link_directory=link_directory)
    if quiet:
        return
    if reused:
        print(f"{session}: {len(rows)} shots; used H from {annotation['session']}. Inspect target floor alignment.")
    elif line_validation is None:
        print(f"{session}: {len(rows)} shots; held-out error {max(check_error):.1f} court pixels")
    else:
        print(f"{session}: {len(rows)} shots; independent floor-line checks passed")
    if preview_only:
        print("UNVALIDATED PREVIEW: check errors recorded, acceptance gate not enforced.")
    print(f"Outside calibration hull: {sum(row['outside_fit_hull'] is True for row in rows)}")
    print(f"Results: {destination}")
    print(f"Positions JSON: {destination / 'court_projection.json'}")
    print(f"Shared outcomes: {outcomes_path}")
    print(f"Run index: {destination / 'run.json'}")


def main():
    from .auto_court import SEARCH_BANDS, project_reference

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    annotation = commands.add_parser("annotate", help="Match five visible floor landmarks")
    annotation.add_argument("handoff", type=Path)
    annotation.add_argument("annotation_json", type=Path)
    annotation.add_argument("--fit-count", type=int, default=4)
    annotation.add_argument("--check-count", type=int, default=1)
    annotation.add_argument("--template", choices=("custom", "nba"), default="custom",
                            help="Default: supplied sketch in relative units; nba keeps the legacy model")
    projection = commands.add_parser("project", help="Project Stage 1 ground points")
    projection.add_argument("handoff", type=Path)
    projection.add_argument("annotation_json", type=Path)
    projection.add_argument("destination", type=Path)
    projection.add_argument("--shot-id", type=int)
    projection.add_argument("--max-check-error", type=float, default=30)
    projection.add_argument("--distortion", type=Path)
    projection.add_argument("--preview-only", action="store_true",
                            help="Output a labeled unvalidated preview even when check errors exceed the gate")
    projection.add_argument("--outcomes", type=Path,
                            help="Shared outcome JSON outside the run; default: session/shot_outcomes.json when using runs/<name>")
    automatic = commands.add_parser("auto-project", help="Fit H from the reference image and project ground points")
    automatic.add_argument("handoff", type=Path)
    automatic.add_argument("destination", type=Path)
    automatic.add_argument("--camera", choices=SEARCH_BANDS, required=True)
    automatic.add_argument("--shot-id", type=int)
    automatic.add_argument("--outcomes", type=Path)
    automatic.add_argument("--require-arc-check", action="store_true",
                           help="Reject instead of exporting a preview when the outer arc check fails")
    reuse = commands.add_parser("reuse-h", help="Apply a saved raw-image H without fitting target landmarks")
    reuse.add_argument("handoff", type=Path)
    reuse.add_argument("source_projection", type=Path)
    reuse.add_argument("destination", type=Path)
    reuse.add_argument("--outcomes", type=Path)
    report = commands.add_parser("report", help="Join a saved court projection with Make/Miss outcomes")
    report.add_argument("projection", type=Path)
    report.add_argument("destination", type=Path)
    report.add_argument("--outcomes", type=Path, help="Override the outcome JSON path recorded by the projection")
    args = parser.parse_args()
    try:
        if args.command == "annotate":
            annotate(args.handoff, args.annotation_json, args.fit_count, args.check_count, args.template)
        elif args.command == "report":
            from .outcome_report import export_report
            print(export_report(args.projection, args.destination, args.outcomes))
        elif args.command == "reuse-h":
            project(args.handoff, None, args.destination, outcomes_path=args.outcomes,
                    reuse_projection=args.source_projection)
        elif args.command == "auto-project":
            if not project_reference(args.handoff, args.destination, camera=args.camera,
                                     require_arc_check=args.require_arc_check,
                                     shot_id=args.shot_id, outcomes_path=args.outcomes):
                parser.exit(2)
        else:
            if not np.isfinite(args.max_check_error) or args.max_check_error <= 0:
                raise ValueError("--max-check-error must be positive and finite")
            project(args.handoff, args.annotation_json, args.destination,
                    args.shot_id, args.max_check_error, args.distortion, args.preview_only, args.outcomes)
    except (ValueError, OSError, KeyboardInterrupt, cv2.error) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
