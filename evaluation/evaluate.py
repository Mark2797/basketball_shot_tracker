"""Evaluate final shot exports using manual Excel logs, without running inference."""
import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from .handdrawn import compare_sketch
from .matching import labels_from_excel, match_shots, read_predictions
from .metrics import LABELS, score, split_for
from .visualization import comparison, confusion, percent

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def evaluate_session(path, log):
    session = path.parent.parent.name
    predictions, annotations = path.read_bytes(), log.read_bytes()
    shots, status = read_predictions(predictions, session)
    labels = labels_from_excel(annotations)
    report = match_shots(shots, labels)
    report.update(session=session, split=split_for(session), calibration_status=status,
                  prediction_sha256=hashlib.sha256(predictions).hexdigest(),
                  annotation_sha256=hashlib.sha256(annotations).hexdigest(),
                  annotation_file=log.name, metrics=score([report]))
    return report


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def publish(destination, reports, summary, annotations):
    directory = Path(destination)
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as temp:
        pending = Path(temp)
        for session, report in reports.items():
            folder = pending / session
            folder.mkdir()
            sketch = annotations / f"{session}.mp4.pdf"
            if sketch.is_file():
                if shutil.which("pdftoppm"):
                    pdf = sketch.read_bytes()
                    try:
                        compare_sketch(report, pdf, folder / "handdrawn_comparison.png")
                    except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
                        warnings.warn(f"Skipped {sketch.name} - {exc}")
                    else:
                        report["sketch"] = dict(file=sketch.name, sha256=hashlib.sha256(pdf).hexdigest())
                else:
                    warnings.warn(f"Install Poppler (pdftoppm) to compare {sketch.name}")
            save_json(folder / "evaluation.json", report)
            comparison(report, folder / "court_outcomes_comparison.png")
        confusion(summary["overall"], pending / "confusion_matrix.png")
        save_json(pending / "summary.json", summary)
        rows = []
        for group, entries in (("session", summary["sessions"]), ("split", summary["splits"]),
                               ("overall", {"overall": summary["overall"]})):
            for name, metrics in entries.items():
                row = dict(scope=group, name=name, split=split_for(name) if group == "session" else "", **metrics)
                matrix = row.pop("confusion_matrix")
                row.update({f"actual_{a}_predicted_{p}": matrix[a][p] for a in LABELS for p in LABELS})
                rows.append(row)
        with (pending / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        for item in pending.rglob("*"):
            if item.is_file():
                target = directory / item.relative_to(pending)
                target.parent.mkdir(parents=True, exist_ok=True)
                item.replace(target)


def evaluate(predictions, annotations, destination, session=None):
    predictions, annotations = Path(predictions), Path(annotations)
    if session is not None:
        if not session or Path(session).name != session or session in (".", ".."):
            raise ValueError("Expected one session folder name")
        paths = [predictions / session / "final/shot_results.json"]
    else:
        paths = sorted(predictions.glob("*/final/shot_results.json"))
    if not paths:
        raise ValueError(f"No <session>/final/shot_results.json found in {predictions}")
    reports, skipped = {}, []
    for path in paths:
        name = path.parent.parent.name
        log = annotations / f"{name}.mp4_log.xlsx"
        if not log.is_file() and session is None:
            skipped.append(name)
            continue
        try:
            reports[name] = evaluate_session(path, log)
        except (ValueError, TypeError, KeyError, AttributeError, BadZipFile) as exc:
            raise ValueError(f"Invalid data for {name} - {exc}") from exc
    if not reports:
        raise ValueError(f"No matching <session>.mp4_log.xlsx files in {annotations}")
    groups = {}
    for report in reports.values():
        groups.setdefault(report["split"], []).append(report)
    summary = dict(matching="Greedy descending overlap, including the final annotated second",
                   skipped_without_annotations=skipped,
                   sessions={s: r["metrics"] for s, r in reports.items()},
                   splits={key: score(group) for key, group in groups.items()},
                   overall=score(reports.values()))
    publish(destination, reports, summary, annotations)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=ROOT / "outputs")
    parser.add_argument("--annotations", type=Path, default=ROOT / "data/annotations")
    parser.add_argument("--session", help="Evaluate a single session folder")
    parser.add_argument("--output", type=Path, help="Destination for evaluation reports")
    args = parser.parse_args(argv)
    # Keep one-off evaluations separate from the published batch.
    destination = args.output
    if destination is None:
        if args.session:
            destination = HERE / "runs" / args.session
        elif args.predictions.resolve() != (ROOT / "outputs").resolve() or args.annotations.resolve() != (ROOT / "data/annotations").resolve():
            destination = HERE / "runs" / "batch"
        else:
            destination = HERE / "results"
    try:
        summary = evaluate(args.predictions, args.annotations, destination, args.session)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if summary["skipped_without_annotations"]:
        print("Skipped sessions without Excel logs:", ", ".join(summary["skipped_without_annotations"]))
    for name, m in [*summary["sessions"].items(), *summary["splits"].items(), ("overall", summary["overall"])]:
        print(f"{name:16} {m['correct']:>3}/{m['tp']:<3} matched correct   "
              f"F1 {percent(m['f1']):>6}   Make/Miss {percent(m['classification_accuracy']):>6}   "
              f"End-to-end {percent(m['end_to_end_accuracy']):>6}")
    print(f"Saved reports to {destination}")


if __name__ == "__main__":
    main()
