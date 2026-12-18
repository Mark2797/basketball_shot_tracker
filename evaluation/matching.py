"""Read final predictions and human labels. All times are in source seconds."""
import json
import math
from datetime import time, timedelta
from io import BytesIO

from openpyxl import load_workbook


def seconds(value):
    if isinstance(value, time):
        value = timedelta(hours=value.hour, minutes=value.minute, seconds=value.second,
                          microseconds=value.microsecond)
    if isinstance(value, timedelta):
        value = value.total_seconds()
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid timestamp {value!r}")
    return value


def attempt(start, end, label):
    start, end = seconds(start), seconds(end)
    label = str(label).strip().lower()
    if end < start or label not in ("make", "miss"):
        raise ValueError(f"Invalid interval or outcome ({start}, {end}, {label})")
    return dict(start=start, end=end, label=label)


def labels_from_excel(content):
    workbook = load_workbook(BytesIO(content), read_only=True, data_only=True)
    try:
        rows = workbook.active.iter_rows(max_col=3, values_only=True)
        header = [str(x).strip().lower() for x in next(rows, ())]
        if header != ["start time", "end time", "make/miss"]:
            raise ValueError("Expected Excel columns Start Time, End Time, Make/Miss")
        labels = []
        for number, row in enumerate(rows, 2):
            if all(v is None for v in row):
                continue
            try:
                labels.append(dict(row=number, **attempt(*row)))
            except ValueError as exc:
                raise ValueError(f"Excel row {number} - {exc}") from exc
        return labels
    finally:
        workbook.close()


def read_predictions(content, session):
    data = json.loads(content)
    if data.get("schema_version") != "1.0" or data.get("session") != session:
        raise ValueError("Expected a matching session and shot_results schema 1.0")
    shots = []
    seen = set()
    for row in data["shots"]:
        sid = row["shot_id"]
        if type(sid) is not int or sid <= 0 or sid in seen:
            raise ValueError(f"Invalid or duplicate shot ID {sid}")
        seen.add(sid)
        shot = attempt(row["first_source_timestamp"], row["last_source_timestamp"], row["outcome"]["label"])
        x, y = row.get("court_x_relative"), row.get("court_y_relative")
        if (x is not None or y is not None) and not all(
                type(v) in (int, float) and math.isfinite(v) for v in (x, y)):
            raise ValueError(f"Invalid coordinates for shot {sid}")
        # Older exports only measured the hull of the fitted markings.
        fit = row.get("outside_fit_hull")
        validation = row.get("outside_validation_hull", fit)
        shots.append(dict(shot, shot_id=sid, x=x, y=y, outside_fit_hull=fit,
                          outside_validation_hull=row.get("outside_validation_hull"),
                          extrapolated=validation is True,
                          uncertain=row.get("localization_status") == "uncertain"))
    return shots, data["calibration_status"]


def match_shots(shots, labels):
    """Reproduce the original longest-overlap greedy match, including its index tie break."""
    candidates = []
    for i, shot in enumerate(shots):
        for j, label in enumerate(labels):
            # Log endpoints include the entire recorded final second.
            overlap = min(shot["end"], label["end"] + 1) - max(shot["start"], label["start"])
            if overlap > 0:
                candidates.append((overlap, i, j))
    assigned, used = {}, set()
    for overlap, i, j in sorted(candidates, reverse=True):
        if i not in assigned and j not in used:
            assigned[i] = dict(prediction=shots[i], annotation=labels[j], overlap_seconds=overlap,
                               correct=shots[i]["label"] == labels[j]["label"])
            used.add(j)
    return dict(matches=[assigned[i] for i in sorted(assigned)],
                false_positives=[s for i, s in enumerate(shots) if i not in assigned],
                false_negatives=[a for j, a in enumerate(labels) if j not in used])
