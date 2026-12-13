"""Compare the drawn arc with an image-derived arc on separate sessions."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from .artifacts import stage2_output_dir, write_new
from .court_lines import output_path, read_json, save_image
from .geometry import load_handoff, transform
from .line_geometry import offsets_to_polyline, projected_segments


def _load(session_dir, trial, output_root=None):
    output = Path(output_root) / session_dir.name if output_root is not None else stage2_output_dir(session_dir.name)
    path = output / "diagnostics" / trial / "automatic_fit.json"
    report = read_json(path)
    check = report.get("independent_validation")
    if report.get("session") != session_dir.name or not check or check.get("feature") != "outer_arc":
        raise ValueError(f"{session_dir.name} has no automatic outer arc observation")
    H = np.asarray(report["candidate_image_to_court"])
    points = np.asarray(check["points_image"])
    court = transform(H, points)
    if np.any(np.diff(court[:, 0]) <= 0):
        raise ValueError(f"{session_dir.name} arc does not run monotonically across the template")
    return H, points, court


def _p90(points, line):
    offsets = offsets_to_polyline(points, line)
    return float(np.percentile(np.linalg.norm(offsets, axis=1), 90))


def _comparison_overlay(reference, session, original, estimated, points, shown):
    height, width = reference.shape[:2]
    scale = min(1, 960 / width)
    image = cv2.resize(reference, (round(width * scale), round(height * scale)))
    for curve, color in ((original, (35, 215, 255)), (estimated, (235, 40, 205))):
        cv2.polylines(image, [np.rint(curve * scale).astype(np.int32)], False, color, 2, cv2.LINE_AA)
    for x, y in np.rint(points[shown] * scale).astype(int):
        cv2.circle(image, (x, y), 3, (255, 170, 20), -1, cv2.LINE_AA)
    cv2.rectangle(image, (0, 0), (image.shape[1], 32), (28, 28, 28), -1)
    cv2.putText(image, f"{session}  Yellow: sketch  Pink: image-derived  Blue: scored arc samples",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, .48, (250, 250, 250), 1, cv2.LINE_AA)
    return image


def compare(root, destination, trial, learn, evaluate, *, output_root=None):
    if (len(set(learn)) < 2 or len(set(learn + evaluate)) != len(learn + evaluate)):
        raise ValueError("Use at least two reference sessions and distinct evaluation sessions")

    # Transfer arc pixels from reference sessions only. The tested H is
    # unchanged and the tested frame never contributes to the learned curve.
    samples = [_load(root / name, trial, output_root)[2] for name in learn]
    left = max(points[0, 0] for points in samples)
    right = min(points[-1, 0] for points in samples)
    if right - left < 100:
        raise ValueError("The reference sessions have too little visible arc in common")
    grid = np.linspace(left, right, 220)
    shared = np.column_stack((grid, np.median([np.interp(grid, p[:, 0], p[:, 1])
                                              for p in samples], axis=0)))
    metrics = {}
    panels = []
    for name in evaluate:
        H, image_points, court = _load(root / name, trial, output_root)
        observed = (court[:, 0] > left + 5) & (court[:, 0] < right - 5)
        count = int(observed.sum())
        if count < 15:
            metrics[name] = {"status": "insufficient_overlap", "scored": count,
                             "detected": len(image_points)}
            continue
        original = projected_segments(H, ["outer_arc"])["outer_arc"]
        estimated = transform(np.linalg.inv(H), shared)
        check_points = image_points[observed]
        metrics[name] = {"status": "compared", "scored": count, "detected": len(image_points),
                         "drawn_arc_p90_px": _p90(check_points, original),
                         "transferred_arc_p90_px": _p90(check_points, estimated)}
        _, reference = load_handoff(root / name / "stage1_output")
        panels.append(_comparison_overlay(reference, name, original, estimated, image_points, observed))

    destination = output_path(destination)
    write_new(destination / "arc_comparison.json", {
        "reference_sessions": learn, "trial": trial, "arc_template_pixel_x_range": [left, right],
        "comparison_margin_template_px": 5, "by_session": metrics,
    })
    if panels:
        shape = max(panel.shape[0] for panel in panels), max(panel.shape[1] for panel in panels), 3
        tiles = []
        for panel in panels:
            tile = np.zeros(shape, np.uint8)
            tile[:panel.shape[0], :panel.shape[1]] = panel
            tiles.append(tile)
        if len(tiles) % 2:
            tiles.append(np.zeros(shape, np.uint8))
        save_image(destination / "arc_comparison.png", np.vstack(
            [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--trial", default="automatic_line_trial_v2")
    parser.add_argument("--output-root", type=Path, help="Custom parent directory for session outputs")
    parser.add_argument("--learn", nargs="+", required=True)
    parser.add_argument("--evaluate", nargs="+", required=True)
    args = parser.parse_args()
    try:
        results = compare(args.root, args.destination, args.trial, args.learn, args.evaluate, output_root=args.output_root)
        for session, result in results.items():
            if result["status"] == "compared":
                print(f"{session}: {result['drawn_arc_p90_px']:.1f} -> "
                      f"{result['transferred_arc_p90_px']:.1f} px "
                      f"({result['scored']}/{result['detected']} samples)")
            else:
                print(f"{session}: {result['status']}")
    except (ValueError, OSError, np.linalg.LinAlgError, cv2.error) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
