"""Compare new results with the six original sessions, without running inference."""
import argparse
import hashlib
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def check_session(root, expected):
    final = root / "final"
    report = json.loads((final / "shot_results.json").read_bytes())
    differences = []
    if report["source_video_sha256"] != expected["video_sha256"]:
        return ["source video differs"]
    for key in ("camera", "calibration_status"):
        if report[key] != expected[key]:
            differences.append(key)
    if hashlib.sha256((final / "court_outcomes.png").read_bytes()).hexdigest() != expected["chart_sha256"]:
        differences.append("chart bytes")
    if len(report["shots"]) != len(expected["shots"]):
        differences.append("shot count")
    for row, old in zip(report["shots"], expected["shots"]):
        actual = [row["shot_id"], row["first_source_timestamp"], row["last_source_timestamp"],
                  row["release_frame"], row["keyframe"]["source_frame_id"]]
        if actual != old[:5]:
            differences.append(f"shot {old[0]} ID or timing")
        if row["outcome"]["label"] != old[7]:
            differences.append(f"shot {old[0]} outcome")
        for field, value in zip(("court_x_relative", "court_y_relative"), old[5:7]):
            if not close(row[field], value):
                differences.append(f"shot {old[0]} {field}")
    projection = root / "intermediate/stage2/court_calibration/court_projection.json"
    if projection.exists():
        data = json.loads(projection.read_bytes())
        matrix = data["source_to_court_homography"]
        if data["method"] != expected["method"] or not matrix or not all(
                close(a, b) for x, y in zip(matrix, expected["homography"], strict=True)
                for a, b in zip(x, y, strict=True)):
            differences.append("homography")
    else:
        print(f"{root.name}  No intermediate projection, checking final results only")
    return differences


def close(a, b):
    return a == b or (a is not None and b is not None and math.isclose(a, b, abs_tol=1e-8, rel_tol=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=REPO / "outputs" / "legacy_fixed_view")
    args = parser.parse_args()
    baseline = json.loads((REPO / "evaluation/baseline.json").read_bytes())
    failed = False
    for session, expected in baseline["sessions"].items():
        try:
            differences = check_session(args.root / session, expected)
        except (OSError, ValueError, KeyError) as exc:
            differences = [str(exc)]
        failed |= bool(differences)
        print(session, ", ".join(differences) if differences else "OK")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
