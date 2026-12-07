"""Manual image-to-relative-court homography for a single Stage 1 session.

Legacy rectangle CLI. The current workflow uses stage2.court_model.
Shared functions now live in stage2.geometry.
"""

import argparse
import csv
import json
from pathlib import Path

from ..geometry import estimate, load_handoff, mark, transform

import cv2
import numpy as np

PLANE_SIZE = (1000, 700)  # Relative pixels; no NBA or physical dimensions.
RECTANGLE_POINTS = (
    ("A: far left corner", [200, 150], "fit"),
    ("B: far right corner", [800, 150], "fit"),
    ("C: near right corner", [800, 550], "fit"),
    ("D: near left corner", [200, 550], "fit"),
    ("E: midpoint of far edge", [500, 150], "check"),
)




def plane_image():
    width, height = PLANE_SIZE
    image = np.full((height, width, 3), 248, dtype=np.uint8)
    for x in range(0, width, 100):
        cv2.line(image, (x, 0), (x, height - 1), (225, 225, 225), 1)
    for y in range(0, height, 100):
        cv2.line(image, (0, y), (width - 1, y), (225, 225, 225), 1)
    cv2.putText(image, "RELATIVE FLOOR PLAN - NOT FEET", (18, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (35, 35, 35), 2)
    corners = np.asarray([item[1] for item in RECTANGLE_POINTS[:4]], dtype=np.int32)
    cv2.polylines(image, [corners], True, (45, 45, 45), 3)
    for label, xy, role in RECTANGLE_POINTS:
        mark(image, xy, label.split(":")[0],
             (0, 150, 0) if role == "fit" else (0, 100, 220))
    cv2.putText(image, "Choose ONE real floor rectangle", (170, 630),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (35, 35, 35), 2)
    return image




def annotate(handoff, annotation_path):
    manifest, reference = load_handoff(handoff)
    annotation_path = Path(annotation_path)
    if annotation_path.exists():
        raise ValueError(f"Annotation file exists; choose a new filename: {annotation_path}")
    reference_view = reference.copy()
    plan_view = plane_image()
    clicked = []
    windows = ("Source reference", "Relative floor plan")

    def click(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked.append([x, y])

    pairs = []
    try:
        for window in windows:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(windows[0], click)
        cv2.putText(reference_view, "Click source points A B C D E; Esc cancels",
                    (18, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 220), 2)
        for index, (label, target, role) in enumerate(RECTANGLE_POINTS):
            clicked.clear()
            print(f"{index + 1}/5: click {label} on the SOURCE floor. "
                  "Do not click the diagram. Esc cancels.")
            while not clicked:
                cv2.imshow(windows[0], reference_view)
                cv2.imshow(windows[1], plan_view)
                if cv2.waitKey(30) == 27:
                    raise KeyboardInterrupt("Cancelled; nothing was saved")
            mark(reference_view, clicked[0], label.split(":")[0],
                 (0, 150, 0) if role == "fit" else (0, 100, 220))
            pairs.append({"role": role, "image": clicked[0], "plane": target})
    finally:
        cv2.destroyAllWindows()
    annotation_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "session": Path(handoff).parent.name,
        "source_image_size": [manifest["metadata"]["width"], manifest["metadata"]["height"]],
        "plane_size": list(PLANE_SIZE),
        "units": "relative_plan_pixels",
        "template": "one_real_floor_rectangle_and_far_edge_midpoint",
        "pairs": pairs,
    }
    annotation_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {annotation_path}")


def read_pairs(annotation_path, manifest, session):
    with Path(annotation_path).open(encoding="utf-8") as stream:
        payload = json.load(stream)
    size = [manifest["metadata"]["width"], manifest["metadata"]["height"]]
    if (payload.get("session") != session or payload.get("source_image_size") != size
            or payload.get("plane_size") != list(PLANE_SIZE)):
        raise ValueError("Annotation session or image/canvas size does not match handoff")
    fit, check = [], []
    for i, entry in enumerate(payload.get("pairs", [])):
        source, target = (np.asarray(entry.get(key), dtype=np.float64) for key in ("image", "plane"))
        if (source.shape != (2,) or target.shape != (2,) or not np.isfinite(source).all()
                or not np.isfinite(target).all()):
            raise ValueError(f"Invalid point pair {i + 1}")
        if not (0 <= source[0] < size[0] and 0 <= source[1] < size[1]
                and 0 <= target[0] < PLANE_SIZE[0] and 0 <= target[1] < PLANE_SIZE[1]):
            raise ValueError(f"Point pair {i + 1} is outside an image")
        role = entry.get("role")
        if role == "fit":
            fit.append((source, target))
        elif role == "check":
            check.append((source, target))
        else:
            raise ValueError(f"Point pair {i + 1} has no valid role")
    if len(fit) < 4 or not check:
        raise ValueError("At least four fit pairs and one check pair are required")
    return fit, check






def project_shots(handoff, annotation_path, destination, shot_id=None, max_check_error=20):
    manifest, reference = load_handoff(handoff)
    session = Path(handoff).parent.name
    fit, check = read_pairs(annotation_path, manifest, session)
    H, fit_error, check_error = estimate(fit, check, max_check_error)
    chosen = [shot for shot in manifest["shots"] if shot_id is None or shot["shot_id"] == shot_id]
    if not chosen:
        raise ValueError(f"Shot ID {shot_id} is absent from {session}")
    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(f"Choose a new empty output directory: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    hull = cv2.convexHull(np.asarray([pair[0] for pair in fit], dtype=np.float32))
    source_overlay = reference.copy()
    chart = plane_image()
    for index, (source, target) in enumerate(fit):
        mark(source_overlay, source, f"F{index + 1}", (0, 150, 0))
        mark(chart, target, f"F{index + 1}", (0, 150, 0))
    for index, (source, target) in enumerate(check):
        mark(source_overlay, source, f"C{index + 1}", (0, 100, 220))
        mark(chart, target, f"C{index + 1}", (0, 100, 220))
        mark(chart, transform(H, [source])[0], "pred", (170, 0, 150))
    rows = []
    for shot in chosen:
        original = shot["ground_contact_point"]
        projected = None
        outside_hull = None
        if original is not None:
            original = np.asarray(original, dtype=np.float64)
            projected = transform(H, [original])[0].tolist()
            outside_hull = cv2.pointPolygonTest(hull, tuple(original), False) < 0
            color = (0, 100, 220) if shot["localization_status"] == "uncertain" else (175, 90, 30)
            if outside_hull:
                color = (40, 40, 200)
            mark(source_overlay, original, shot["shot_id"], color)
            mark(chart, projected, shot["shot_id"], color)
        rows.append({
            "session": session,
            "shot_id": shot["shot_id"],
            "source_time_s": shot["keyframe"]["source_timestamp"],
            "image_x": None if original is None else float(original[0]),
            "image_y": None if original is None else float(original[1]),
            "relative_x": None if projected is None else projected[0],
            "relative_y": None if projected is None else projected[1],
            "localization_status": shot["localization_status"],
            "outside_fit_hull": outside_hull,
        })
    report = {
        "session": session,
        "units": "relative_plan_pixels_not_physical_distance",
        "source_to_plan_homography": H.tolist(),
        "fit_error_relative_pixels": fit_error.tolist(),
        "held_out_error_relative_pixels": check_error.tolist(),
        "shots": rows,
    }
    (destination / "court_projection.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    with (destination / "shot_locations.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name, image in (("source_overlay.png", source_overlay), ("relative_shot_chart.png", chart)):
        if not cv2.imwrite(str(destination / name), image):
            raise OSError(f"Could not write {name}")
    if shot_id is not None:
        frame_path = Path(handoff) / chosen[0]["shot_frame_path"]
        shot_frame = cv2.imread(str(frame_path))
        if shot_frame is None or shot_frame.shape[:2] != reference.shape[:2]:
            raise ValueError(f"Missing or wrongly sized shot frame: {frame_path}")
        if chosen[0]["ground_contact_point"] is not None:
            mark(shot_frame, chosen[0]["ground_contact_point"], f"shot {shot_id}", (0, 0, 255))
        if not cv2.imwrite(str(destination / "shot_frame_point.png"), shot_frame):
            raise OSError("Could not write shot_frame_point.png")
    print(f"{session}: {len(rows)} shot(s); held-out error {max(check_error):.2f} relative pixels")
    print(f"Results: {destination}")


def overlay_floor(handoff, annotation_path, destination, max_check_error=20):
    """Rectify only the annotated floor quadrilateral onto the relative plan."""
    manifest, reference = load_handoff(handoff)
    session = Path(handoff).parent.name
    fit, check = read_pairs(annotation_path, manifest, session)
    H, _, check_error = estimate(fit, check, max_check_error)
    destination = Path(destination)
    if destination.exists():
        raise ValueError(f"Overlay file already exists; choose a new path: {destination}")

    warped = cv2.warpPerspective(reference, H, PLANE_SIZE)
    plan = plane_image()
    corners = np.asarray([item[1] for item in RECTANGLE_POINTS[:4]], np.int32)
    target_mask = np.zeros(plan.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(target_mask, corners, 255)
    result = plan.copy()
    blended = cv2.addWeighted(warped, 0.7, plan, 0.3, 0)
    result[target_mask > 0] = blended[target_mask > 0]
    cv2.polylines(result, [corners], True, (0, 180, 0), 2, cv2.LINE_AA)
    expected_e = tuple(map(int, check[0][1]))
    projected_e = tuple(np.rint(transform(H, [check[0][0]])[0]).astype(int))
    cv2.line(result, expected_e, projected_e, (160, 0, 160), 2, cv2.LINE_AA)
    cv2.circle(result, expected_e, 7, (0, 100, 220), -1, cv2.LINE_AA)
    cv2.circle(result, projected_e, 7, (180, 0, 150), -1, cv2.LINE_AA)
    cv2.putText(result, "E: orange=expected, purple=projected", (18, 658),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 2)
    cv2.putText(result, f"Held-out error: {max(check_error):.1f} relative px",
                (18, 680), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 2)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), result):
        raise OSError(f"Could not write overlay: {destination}")
    print(f"Saved floor overlay: {destination} (check error {max(check_error):.1f} relative px)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    annotation = commands.add_parser("annotate", help="Mark one visible floor rectangle on the source image")
    annotation.add_argument("handoff", type=Path)
    annotation.add_argument("annotation_json", type=Path)
    overlay = commands.add_parser("overlay", help="Warp the marked floor area onto the relative plan")
    overlay.add_argument("handoff", type=Path)
    overlay.add_argument("annotation_json", type=Path)
    overlay.add_argument("destination_png", type=Path)
    overlay.add_argument("--max-check-error", type=float, default=20.0)
    projection = commands.add_parser("project", help="Project Stage 1 ground points after calibration")
    projection.add_argument("handoff", type=Path)
    projection.add_argument("annotation_json", type=Path)
    projection.add_argument("destination", type=Path)
    projection.add_argument("--shot-id", type=int, help="Show one shot first; omit for all shots")
    projection.add_argument("--max-check-error", type=float, default=20.0)
    args = parser.parse_args()
    try:
        if args.command == "annotate":
            annotate(args.handoff, args.annotation_json)
        else:
            if not np.isfinite(args.max_check_error) or args.max_check_error <= 0:
                raise ValueError("--max-check-error must be positive and finite")
            if args.command == "overlay":
                overlay_floor(args.handoff, args.annotation_json, args.destination_png,
                              args.max_check_error)
            else:
                project_shots(args.handoff, args.annotation_json, args.destination,
                              args.shot_id, args.max_check_error)
    except (ValueError, OSError, KeyboardInterrupt, cv2.error) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
