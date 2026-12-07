"""Compare raw and estimated-distortion projections with identical annotations."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .artifacts import write_new


def compare(raw_dir, corrected_dir, line_report_path, destination):
    raw_dir, corrected_dir, destination = map(Path, (raw_dir, corrected_dir, destination))
    raw = json.loads((raw_dir / "court_projection.json").read_text())
    corrected = json.loads((corrected_dir / "court_projection.json").read_text())
    lines = json.loads(Path(line_report_path).read_text())
    if (raw.get("variant") != "raw" or corrected.get("variant") != "estimated_distortion"
            or raw["session"] != corrected["session"] or lines["session"] != raw["session"]
            or raw["annotation"] != corrected["annotation"]
            or lines.get("status") != "estimated"
            or lines["candidate_k1"] != corrected["distortion_model"]["dist_coeffs"][0]):
        raise ValueError("Comparison requires same session, identical annotations and the matching line estimate")
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("Choose a new empty comparison directory")
    first = {row["shot_id"]: row for row in raw["shots"]}
    second = {row["shot_id"]: row for row in corrected["shots"]}
    fields = raw.get("coordinate_fields", ["court_x_ft_assumed", "court_y_ft_assumed"])
    if raw.get("source_manifest_sha256") != corrected.get("source_manifest_sha256"):
        raise ValueError("Both projections must use the same Stage 1 manifest version")
    if fields != corrected.get("coordinate_fields", ["court_x_ft_assumed", "court_y_ft_assumed"]):
        raise ValueError("Both projections must use the same coordinate units")
    if fields not in (["court_x_ft_assumed", "court_y_ft_assumed"],
                      ["court_x_relative", "court_y_relative"]):
        raise ValueError("Unknown court coordinate fields")
    relative = fields[0] == "court_x_relative"
    shift_field = "shift_relative_units" if relative else "shift_ft_assumed"
    assumption = raw.get("model_assumption", "NBA dimensions assumed")
    preview_only = any(x.get("calibration_status") == "unvalidated_preview" for x in (raw, corrected))
    if preview_only:
        assumption += "; UNVALIDATED PREVIEW - check gate not enforced for at least one input"
    if first.keys() != second.keys():
        raise ValueError("Both projections must contain identical shot IDs")
    shifts = []
    for sid, a in first.items():
        b = second[sid]
        if any(a[k] != b[k] for k in ("image_x", "image_y", "source_time_s", "localization_status")):
            raise ValueError("Stage 1 inputs changed between projections")
        valid = all(a[k] is not None and b[k] is not None for k in fields)
        shifts.append({"shot_id": sid, "localization_status": a["localization_status"],
                       shift_field: None if not valid else float(np.hypot(
                           b[fields[0]] - a[fields[0]], b[fields[1]] - a[fields[1]])),
                       "raw_outside_fit_hull": a["outside_fit_hull"],
                       "corrected_outside_fit_hull": b["outside_fit_hull"]})
    checks = [{"landmark": key, "raw_error_court_px": a, "corrected_error_court_px": b}
              for key, a, b in zip(raw["check_landmarks"], raw["held_out_error_court_pixels"],
                                   corrected["held_out_error_court_pixels"])]
    report = {"session": raw["session"], "court_checks": checks,
              "court_units": raw.get("court_units", "feet_if_actual_court_matches_nba"),
              "model_assumption": assumption,
              "contains_unvalidated_preview": preview_only,
              "line_checks": [x for x in lines["lines"] if x["role"] == "check"],
              "shots": shifts,
              "warning": "Position changes and calibration residuals are not shot localization accuracy."}
    a = cv2.imread(str(raw_dir / "court_chart.png"))
    b = cv2.imread(str(corrected_dir / "court_chart.png"))
    if a is None or b is None or a.shape != b.shape:
        raise ValueError("Missing or incompatible court charts")
    cv2.putText(a, "RAW", (30, 990), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    cv2.putText(b, "ESTIMATED DISTORTION", (30, 990), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    if preview_only:
        for chart in (a, b):
            cv2.putText(chart, "UNVALIDATED PREVIEW", (30, 880), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 0, 200), 2)
    write_new(destination / "comparison.json", report)
    if not cv2.imwrite(str(destination / "comparison.png"), np.hstack((a, b))):
        raise OSError("Could not write comparison image")
    text = [f"# {raw['session']}: raw vs estimated distortion", "",
            assumption + ". No shot-position accuracy claim.", "",
            "| Court check | Raw error (court px) | Corrected error (court px) |",
            "|---|---:|---:|"]
    text += [f"| {x['landmark']} | {x['raw_error_court_px']:.3f} | {x['corrected_error_court_px']:.3f} |" for x in checks]
    text += ["", "| Held-out line | Raw RMS (px) | Corrected RMS (px) |", "|---|---:|---:|"]
    text += [f"| {x['label']} | {x['raw_rms_px']:.3f} | {x['corrected_rms_px']:.3f} |" for x in report["line_checks"]]
    with (destination / "comparison.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(text) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw_dir", "corrected_dir", "line_report", "destination"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        compare(args.raw_dir, args.corrected_dir, args.line_report, args.destination)
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
