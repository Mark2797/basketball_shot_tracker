"""Join a saved court projection and its session's results for presentation."""

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from .artifacts import relative_path, write_new


OUTCOME_COLORS = {"make": (70, 145, 23), "miss": (47, 45, 196), "unknown": (105, 108, 115)}
INK = (43, 43, 43)
PAPER = (248, 248, 248)
FONT = cv2.FONT_HERSHEY_SIMPLEX
TOP = 86


def read_document(path):
    content = path.read_bytes()
    document = json.loads(content)
    if document.get("schema_version") != "1.0":
        raise ValueError(f"Expected schema 1.0 in {path}")
    return document, hashlib.sha256(content).hexdigest()


def shot_index(document, name):
    indexed = {}
    for shot in document["shots"]:
        shot_id = shot.get("shot_id")
        if type(shot_id) is not int or shot_id <= 0 or shot_id in indexed:
            raise ValueError(f"Invalid or duplicate shot ID in {name}: {shot_id}")
        indexed[shot_id] = shot
    return indexed


def read_outcomes(path, session, manifest_hash):
    outcomes, digest = read_document(path)
    if outcomes.get("session") != session or outcomes.get("source_manifest_sha256") != manifest_hash:
        raise ValueError("Outcomes do not match the projection session and exact Stage 1 manifest")
    return outcomes, digest


def joined_shots(projection, outcomes, manifest, coordinate_fields):
    expected = shot_index(manifest, "Stage 1 manifest")
    positions = shot_index(projection, "projection")
    decisions = shot_index(outcomes, "outcomes")
    if not positions.keys() <= expected.keys():
        raise ValueError("Projection contains a shot ID absent from the Stage 1 manifest")
    if decisions.keys() != expected.keys():
        raise ValueError("Outcomes must cover all retained Stage 1 shot IDs")
    rows = []
    for shot_id, position in positions.items():
        if position.get("session") != projection["session"]:
            raise ValueError(f"Projection shot {shot_id} is from a different session")
        x, y = (position.get(field) for field in coordinate_fields)
        if (x is None) != (y is None) or (x is not None and not all(
                type(v) in (int, float) and math.isfinite(v) for v in (x, y))):
            raise ValueError(f"Invalid court coordinate pair for shot {shot_id}")
        decision = decisions[shot_id]
        result = decision["outcome"]
        if result.get("label") not in OUTCOME_COLORS:
            raise ValueError(f"Invalid outcome label for shot {shot_id}")
        if decision.get("attempt_status") not in ("unreviewed", "valid", "invalid"):
            raise ValueError(f"Invalid attempt status for shot {shot_id}")
        rows.append({**position, "attempt_status": decision["attempt_status"], "outcome": result})
    return rows


def drawable(row, fields):
    return (row["attempt_status"] != "invalid" and row.get(fields[0]) is not None and
            not row.get("outside_template_canvas"))


def extrapolated(row):
    return row.get("outside_validation_hull", row.get("outside_fit_hull")) is True


def dashed_ring(image, center):
    for start in range(0, 360, 60):
        cv2.ellipse(image, center, (14, 14), 0, start, start + 36, INK, 1, cv2.LINE_AA)


def marker(image, center, label, outside=False):
    x, y = center
    color = OUTCOME_COLORS[label]
    if label == "make":
        cv2.circle(image, center, 8, PAPER, -1, cv2.LINE_AA)
        cv2.circle(image, center, 8, color, 3, cv2.LINE_AA)
    elif label == "miss":
        for a, b in (((x - 7, y - 7), (x + 7, y + 7)), ((x - 7, y + 7), (x + 7, y - 7))):
            cv2.line(image, a, b, PAPER, 6, cv2.LINE_AA)
            cv2.line(image, a, b, color, 3, cv2.LINE_AA)
    else:
        cv2.rectangle(image, (x - 7, y - 7), (x + 7, y + 7), PAPER, -1, cv2.LINE_AA)
        cv2.rectangle(image, (x - 7, y - 7), (x + 7, y + 7), color, 3, cv2.LINE_AA)
    if outside:
        dashed_ring(image, center)


def draw_chart(spec, report):
    court = spec["image"](False)
    height, width = court.shape[:2]
    image = cv2.copyMakeBorder(court, TOP, 109, 0, 0, cv2.BORDER_CONSTANT, value=PAPER)
    title = "No retained shots" if report["calibration_status"] == "skipped_no_shots" else "Shot outcomes"
    cv2.putText(image, f"{report['session']}  |  {title}", (45, 55), FONT, 1.02, INK, 2, cv2.LINE_AA)
    fields = report["coordinate_fields"]
    drawn = []
    for row in report["shots"]:
        if drawable(row, fields):
            x, y = spec["point"](*(row[field] for field in fields))
            center = (x, TOP + y)
            marker(image, center, row["outcome"]["label"], extrapolated(row))
            drawn.append((center, row))
    occupied = [(x - 14, y - 14, x + 14, y + 14) for (x, y), _ in drawn]
    for (x, y), row in drawn:
        text = str(row["shot_id"]) + ("?" if row["localization_status"] == "uncertain" else "")
        ((w, h), _) = cv2.getTextSize(text, FONT, .55, 1)
        options = ((lx, y + dy) for dy in (-13, 21, -30, 38, -47, 55)
                   for lx in (x + 17, x - 17 - w))
        for lx, ly in options:
            box = (lx - 2, ly - h - 2, lx + w + 2, ly + 4)
            if (0 <= box[0] < box[2] < width and TOP <= box[1] < box[3] < TOP + height and
                    all(box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3] for b in occupied)):
                occupied.append(box)
                break
        else:
            lx = min(max(2, x + 17), width - w - 2)
            ly = min(max(TOP + h, y - 13), TOP + height - 3)
        cv2.putText(image, text, (lx, ly), FONT, .55, PAPER, 4, cv2.LINE_AA)
        cv2.putText(image, text, (lx, ly), FONT, .55, INK, 1, cv2.LINE_AA)

    y = TOP + height + 12
    cv2.line(image, (45, y - 8), (width - 45, y - 8), (212, 212, 212), 1, cv2.LINE_AA)
    for x, label in ((58, "make"), (170, "miss"), (272, "unknown")):
        marker(image, (x, y + 13), label)
        cv2.putText(image, label.capitalize(), (x + 17, y + 20), FONT, .58, INK, 1, cv2.LINE_AA)
    dashed_ring(image, (399, y + 13))
    cv2.putText(image, "Extrapolated (outside calibration coverage)", (420, y + 20),
                FONT, .58, INK, 1, cv2.LINE_AA)
    cv2.putText(image, "?  Uncertain location", (793, y + 20), FONT, .58, INK, 1, cv2.LINE_AA)
    cv2.putText(image, spec["label"], (45, y + 51), FONT, .57, INK, 1, cv2.LINE_AA)
    totals = report["summary"]
    cv2.putText(image, f"{len(drawn)} of {len(report['shots'])} candidates plotted  |  "
                f"{totals['invalid']} invalid  |  {totals['position_not_drawable']} without a drawable position",
                (45, y + 77), FONT, .56, INK, 1, cv2.LINE_AA)
    return image


def write_csv(path, report):
    fields = ("session", "shot_id", "original_shot_id", "candidate_id", "source_time_s", "release_time_s",
              "image_x", "image_y", *report["coordinate_fields"], "localization_status", "outside_fit_hull",
              "outside_validation_hull", "outside_template_canvas", "outside_half_court", "calibration_status",
              "attempt_status", "outcome_label", "outcome_method", "outcome_confidence", "outcome_evidence")
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in report["shots"]:
            outcome = row["outcome"]
            writer.writerow({**row, "release_time_s": (row.get("release") or {}).get("source_timestamp"),
                             "outcome_label": outcome["label"], "outcome_method": outcome.get("method"),
                             "outcome_confidence": outcome.get("confidence"),
                             "outcome_evidence": json.dumps(outcome.get("evidence", []), ensure_ascii=False)})


def export_report(projection_path, destination, outcomes_path=None):
    from .court_model import template_spec

    projection_path = Path(projection_path).resolve()
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"Choose a new output directory: {destination}")
    projection, projection_hash = read_document(projection_path)
    manifest_path = projection_path.parent / projection["source_manifest_path"]
    manifest, manifest_hash = read_document(manifest_path)
    if manifest_hash != projection.get("source_manifest_sha256"):
        raise ValueError("Projection does not match the exact Stage 1 manifest")
    outcomes_path = (Path(outcomes_path) if outcomes_path is not None else
                     projection_path.parent / projection["outcomes_path"])
    outcomes, outcomes_hash = read_outcomes(outcomes_path, projection["session"], manifest_hash)
    spec = template_spec(projection["court_model"])
    fields = spec["fields"]
    if projection.get("coordinate_fields") != fields:
        raise ValueError("Projection coordinates do not match the court template")
    rows = joined_shots(projection, outcomes, manifest, fields)
    included = [row for row in rows if row["attempt_status"] != "invalid"]
    counts = Counter(row["outcome"]["label"] for row in included)
    summary = {**{label: counts[label] for label in OUTCOME_COLORS}, "invalid": len(rows) - len(included),
               "position_not_drawable": sum(not drawable(row, fields) for row in included)}
    provenance = {"source_manifest_path": relative_path(manifest_path, destination),
                  "source_manifest_sha256": manifest_hash,
                  "projection_path": relative_path(projection_path, destination),
                  "projection_sha256": projection_hash,
                  "outcomes_path": relative_path(outcomes_path, destination), "outcomes_sha256": outcomes_hash}
    report = {**{key: projection.get(key) for key in ("schema_version", "session", "court_model", "court_units",
                                                     "coordinate_fields", "coordinate_origin", "calibration_status",
                                                     "check_gate", "source_assets_path_base")},
              **provenance, "summary": summary, "shots": rows}
    return publish_report(destination, spec, report, provenance)


def export_empty_report(manifest_path, outcomes_path, destination, session):
    from .court_model import template_spec

    destination = Path(destination)
    manifest, manifest_hash = read_document(Path(manifest_path))
    outcomes, outcomes_hash = read_outcomes(Path(outcomes_path), session, manifest_hash)
    if manifest["shots"] or outcomes["shots"]:
        raise ValueError("An empty report requires a handoff with no retained shots")
    spec = template_spec("custom")
    provenance = {"source_manifest_path": relative_path(manifest_path, destination),
                  "source_manifest_sha256": manifest_hash,
                  "outcomes_path": relative_path(outcomes_path, destination), "outcomes_sha256": outcomes_hash}
    report = {"schema_version": "1.0", "session": session, "court_model": spec["model"],
              "court_units": spec["units"], "coordinate_fields": spec["fields"],
              "coordinate_origin": "baseline_center; x right, y into court", "check_gate": None,
              "calibration_status": "skipped_no_shots", **provenance,
              "summary": dict(make=0, miss=0, unknown=0, invalid=0, position_not_drawable=0), "shots": []}
    return publish_report(destination, spec, report, provenance)


def publish_report(destination, spec, report, provenance):
    if destination.exists():
        raise FileExistsError(f"Choose a new output directory: {destination}")
    artifacts = {"results": "shot_results.json", "coordinates": "shot_results.csv", "chart": "court_outcomes.png"}
    index = {"schema_version": "1.0", "session": report["session"], **provenance,
             "calibration_status": report["calibration_status"], "shot_count": len(report["shots"]), "artifacts": artifacts}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".outcome-report-", dir=destination.parent) as temp:
        pending = Path(temp) / destination.name
        write_new(pending / artifacts["results"], report)
        write_csv(pending / artifacts["coordinates"], report)
        if not cv2.imwrite(str(pending / artifacts["chart"]), draw_chart(spec, report)):
            raise OSError("Could not save the outcome chart")
        write_new(pending / "run.json", index)
        pending.rename(destination)
    return destination / "run.json"
