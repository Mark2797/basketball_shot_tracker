"""Estimate a restricted radial model from manually sampled straight floor lines.

No camera calibration is claimed. K is a fixed coordinate convention; only k1
is estimated. Run with --help for line annotation and estimation commands.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .geometry import load_handoff
from .artifacts import write_new


def make_model(size, k1, session):
    w, h = map(int, size)
    f = max(w, h)
    return {"model": "estimated_radial_k1", "status": "estimated",
            "session": session, "source_image_size": [w, h],
            "camera_matrix": [[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]],
            "dist_coeffs": [float(k1), 0, 0, 0, 0],
            "warning": "Estimated image correction, not measured phone intrinsics; K fixed, only k1 fitted."}


def read_model(path, session, size):
    model = json.loads(Path(path).read_text(encoding="utf-8"))
    if (model.get("model") != "estimated_radial_k1" or model.get("status") != "estimated"
            or model.get("session") != session or model.get("source_image_size") != list(size)):
        raise ValueError("Distortion model is not a usable estimate for this session/image size")
    k = np.asarray(model.get("camera_matrix"), float)
    d = np.asarray(model.get("dist_coeffs"), float)
    if d.shape != (5,) or not np.isfinite(d).all() or abs(d[0]) > .4 or np.any(d[1:] != 0):
        raise ValueError("Expected bounded k1-only distortion coefficients")
    expected = np.asarray(make_model(size, d[0], session)["camera_matrix"])
    if k.shape != (3, 3) or not np.array_equal(k, expected):
        raise ValueError("Expected fixed centered K with fx=fy=max(width,height)")
    # Exercise the entire supported field before accepting an imported model.
    w, h = size
    xx, yy = np.meshgrid(np.linspace(0, w - 1, 9), np.linspace(0, h - 1, 7))
    undistort_points(np.column_stack((xx.ravel(), yy.ravel())), model)
    return model


def undistort_points(points, model):
    p = np.asarray(points, np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or not len(p) or not np.isfinite(p).all():
        raise ValueError("Expected finite Nx2 image points")
    k = np.asarray(model["camera_matrix"], float)
    d = np.asarray(model["dist_coeffs"], float)
    if k.shape != (3, 3) or d.shape != (5,) or not np.isfinite(k).all() or not np.isfinite(d).all():
        raise ValueError("Invalid radial model")
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-12)
    if hasattr(cv2, "undistortPointsIter"):
        out = cv2.undistortPointsIter(p.reshape(-1, 1, 2), k, d, None, k, criteria)
    else:  # OpenCV 5 folds the criteria overload into undistortPoints.
        out = cv2.undistortPoints(p.reshape(-1, 1, 2), k, d, P=k, criteria=criteria)
    out = out.reshape(-1, 2)
    norm = (out - k[:2, 2]) / np.diag(k)[:2]
    r2 = np.sum(norm ** 2, axis=1)
    reconstructed = norm * (1 + d[0] * r2[:, None]) * np.diag(k)[:2] + k[:2, 2]
    if (not np.isfinite(out).all() or np.any(1 + 3 * d[0] * r2 <= 0)
            or np.max(np.linalg.norm(reconstructed - p, axis=1)) > .05):
        raise ValueError("Radial correction is non-invertible or fails round-trip validation")
    return out


def undistort_image(image, model):
    k = np.asarray(model["camera_matrix"], float)
    return cv2.undistort(image, k, np.asarray(model["dist_coeffs"], float), None, k)


def line_residual(points):
    centered = np.asarray(points) - np.mean(points, axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    return centered @ vt[-1]


def read_lines(path, session, size):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_lines_payload(payload, session, size)


def validate_lines_payload(payload, session=None, size=None):
    session = payload["session"] if session is None else session
    size = payload["source_image_size"] if size is None else size
    if (payload.get("session") != session or payload.get("source_image_size") != list(size)
            or payload.get("status") != "confirmed"):
        raise ValueError("Confirm straight-line annotations for this session/size first")
    lines = payload.get("lines", [])
    if len({x.get("label") for x in lines}) != len(lines):
        raise ValueError("Line labels must be unique")
    for line in lines:
        p = np.asarray(line.get("points"), float)
        if (line.get("role") not in ("fit", "check") or not line.get("label")
                or p.ndim != 2 or p.shape[1] != 2 or len(p) < 5 or not np.isfinite(p).all()
                or np.any(p < 0) or np.any(p >= np.asarray(size))
                or len(np.unique(p, axis=0)) != len(p)
                or np.linalg.norm(np.ptp(p, axis=0)) < 150):
            raise ValueError("Each straight line needs a label, role and >=5 distinct in-bounds points spanning >=150 px")
    fit = [x for x in lines if x["role"] == "fit"]
    check = [x for x in lines if x["role"] == "check"]
    if len(fit) < 3 or len(check) < 2:
        raise ValueError("Need >=3 fit and >=2 independent check straight lines")
    spread = np.ptp(np.concatenate([x["points"] for x in fit]), axis=0)
    if np.any(spread < np.asarray(size) * [.5, .3]):
        raise ValueError("Fit lines must span at least 50% width and 30% height")
    return payload


def objective(k1, lines, size, session):
    try:
        model = make_model(size, k1, session)
        # Each line receives equal weight regardless of how many samples it has.
        return float(np.mean([np.mean(line_residual(undistort_points(x["points"], model)) ** 2)
                              for x in lines]))
    except ValueError:
        return float("inf")


def solve(lines, size, session):
    grid = np.linspace(-.4, .4, 161)
    scores = [objective(k, lines, size, session) for k in grid]
    idx = int(np.argmin(scores))
    if not np.isfinite(scores[idx]):
        raise ValueError("No invertible radial correction in the supported range")
    a, b = grid[max(0, idx - 1)], grid[min(len(grid) - 1, idx + 1)]
    for _ in range(40):
        left, right = a + (b - a) / 3, b - (b - a) / 3
        if objective(left, lines, size, session) < objective(right, lines, size, session):
            b = right
        else:
            a = left
    return float((a + b) / 2)


def estimate_lines(payload):
    validate_lines_payload(payload)
    size, session = payload["source_image_size"], payload["session"]
    fit = [x for x in payload["lines"] if x["role"] == "fit"]
    k1 = solve(fit, size, session)
    model = make_model(size, k1, session)
    loo = [solve(fit[:i] + fit[i + 1:], size, session) for i in range(len(fit))]
    baseline = objective(0, fit, size, session)
    optimum = objective(k1, fit, size, session)
    sensitivity = min(objective(k1 + delta, fit, size, session) - optimum for delta in [-.02, .02])
    reasons = []
    if abs(k1) > .395:
        reasons.append("Optimum reaches k1 search boundary")
    if max(abs(x - k1) for x in loo) > .08:
        reasons.append("Unstable across leave-one-fit-line-out estimates")
    if not np.isfinite(sensitivity) or sensitivity < .0001:
        reasons.append("Straight lines do not constrain k1 sufficiently")
    if not np.isfinite(sensitivity):
        sensitivity = None
    try:
        w, h = size
        xx, yy = np.meshgrid(np.linspace(0, w - 1, 9), np.linspace(0, h - 1, 7))
        undistort_points(np.column_stack((xx.ravel(), yy.ravel())), model)
    except ValueError as error:
        reasons.append(str(error))
    details = []
    for line in payload["lines"]:
        before = float(np.sqrt(np.mean(line_residual(line["points"]) ** 2)))
        try:
            after = float(np.sqrt(np.mean(line_residual(undistort_points(line["points"], model)) ** 2)))
        except ValueError as error:
            after = None
            reasons.append(f"Invalid mapping on {line['label']}: {error}")
        details.append({"label": line["label"], "role": line["role"],
                        "raw_rms_px": before, "corrected_rms_px": after})
    report = {"session": session, "source_image_size": size,
              "status": "unreliable" if reasons else "estimated",
              "candidate_k1": k1, "fit_mse_raw": baseline, "fit_mse_corrected": optimum,
              "leave_one_line_out_k1": loo, "sensitivity_mse_at_delta_0_02": sensitivity,
              "rejection_reasons": reasons, "lines": details,
              "line_annotation": payload,
              "policy": {"k1_bounds": [-.4, .4], "max_leave_one_out_delta": .08,
                         "min_sensitivity_mse": .0001},
              "warning": "Empirical stability gates, not a measured calibration or accuracy guarantee. Check lines never tune k1."}
    return (None if reasons else model), report


def annotate_lines(handoff, path, fit_count=3, check_count=2):
    if fit_count < 3 or check_count < 2:
        raise ValueError("Need >=3 fit and >=2 check lines")
    manifest, image = load_handoff(handoff)
    if Path(path).exists():
        raise ValueError("Choose a new annotation filename")
    window = "Straight floor lines: click samples; Enter ends line; u undo; Esc cancels"
    points = []
    lines = []

    def click(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append([x, y])

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, click)
    try:
        while len(lines) < fit_count + check_count:
            role = "fit" if len(lines) < fit_count else "check"
            view = image.copy()
            for item in lines:
                cv2.polylines(view, [np.asarray(item["points"], np.int32)], False, (0, 150, 0), 2)
            for point in points:
                cv2.circle(view, tuple(point), 4, (0, 0, 255), -1)
            cv2.putText(view, f"Line {len(lines)+1}: {role}; >=5 points along ONE straight painted edge",
                        (15, 35), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 220), 2)
            cv2.imshow(window, view)
            key = cv2.waitKey(30) & 255
            if key == 27:
                raise KeyboardInterrupt("Cancelled; nothing saved")
            if key == ord("u") and points:
                points.pop()
            if key in (10, 13) and len(points) >= 5:
                lines.append({"label": f"L{len(lines)+1}", "role": role, "points": points.copy()})
                points.clear()
    finally:
        cv2.destroyAllWindows()
    payload = {"session": Path(handoff).parent.name, "status": "confirmed",
               "source_image_size": [manifest["metadata"]["width"], manifest["metadata"]["height"]],
               "lines": lines}
    validate_lines_payload(payload)
    write_new(path, payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ann = commands.add_parser("annotate-lines")
    ann.add_argument("handoff", type=Path)
    ann.add_argument("annotation_json", type=Path)
    ann.add_argument("--fit-count", type=int, default=3)
    ann.add_argument("--check-count", type=int, default=2)
    est = commands.add_parser("estimate")
    est.add_argument("handoff", type=Path)
    est.add_argument("line_annotation", type=Path)
    est.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "annotate-lines":
            annotate_lines(args.handoff, args.annotation_json, args.fit_count, args.check_count)
        else:
            manifest, image = load_handoff(args.handoff)
            payload = read_lines(args.line_annotation, args.handoff.parent.name, image.shape[1::-1])
            if args.destination.exists() and any(args.destination.iterdir()):
                raise ValueError("Choose a new empty destination")
            model, report = estimate_lines(payload)
            write_new(args.destination / "line_report.json", report)
            if model is None:
                parser.exit(2, f"Unreliable estimate; inspect {args.destination / 'line_report.json'}\n")
            write_new(args.destination / "distortion.json", model)
            if not cv2.imwrite(str(args.destination / "undistorted_reference.png"), undistort_image(image, model)):
                raise OSError("Could not write preview")
            print(f"Estimated k1={model['dist_coeffs'][0]:.6f}; inspect held-out line residuals")
    except (ValueError, OSError, KeyboardInterrupt, cv2.error) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
