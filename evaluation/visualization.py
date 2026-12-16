"""Offline charts. Both court panels share the prediction's position and shot ID."""
from functools import lru_cache
import math
from pathlib import Path
import textwrap

from PIL import Image, ImageDraw, ImageFont

from tracker_pipeline.stage2.custom_court import canvas_point, court_image
from .metrics import LABELS

INK = "#172d40"
MUTED = "#486073"
TEAL = "#00685e"
ORANGE = "#a94c0a"
COLORS = {"make": "#00835e", "miss": "#c33548"}


@lru_cache(None)
def font(size, bold=False):
    for path in (f"/System/Library/Fonts/Supplemental/Arial{' Bold' if bold else ''}.ttf",
                 f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def text(draw, x, y, value, size=22, color=INK, bold=False, anchor="lm"):
    draw.text((x, y), value, fill=color, font=font(size, bold), anchor=anchor)


def percent(value):
    return f"{value:.1%}" if value is not None else "N/A"


def confusion(metrics, path):
    image = Image.new("RGB", (920, 680), "white")
    draw = ImageDraw.Draw(image)
    text(draw, 52, 55, "Make / Miss confusion matrix", 38, bold=True)
    text(draw, 52, 108, f"{metrics['correct']} correct out of {metrics['tp']} matched shots", 25, MUTED)
    text(draw, 860, 68, percent(metrics["classification_accuracy"]), 46, TEAL, True, "rm")
    for i, label in enumerate(LABELS):
        text(draw, 383+318*i, 182, f"Predicted {label}", 23, bold=True, anchor="mm")
        text(draw, 52, 295+174*i, f"Actual {label}", 23, bold=True)
        for j, prediction in enumerate(LABELS):
            x, y = 230+318*j, 213+174*i
            good = i == j
            draw.rectangle((x, y, x+306, y+162), fill=TEAL if good else "#fbeade")
            count = metrics["confusion_matrix"][label][prediction]
            text(draw, x+153, y+81, str(count), 62, "white" if good else ORANGE, True, "mm")
    text(draw, 52, 615, f"Excluded from matrix     {metrics['fp']} unmatched predictions     {metrics['fn']} missed attempts",
         22, MUTED)
    image.save(path)


def positions(shots):
    """Keep markers at their original points and move labels to avoid collisions."""
    points = {}
    for s in shots:
        if s["x"] is None:
            continue
        x, y = canvas_point(s["x"], s["y"])
        if 0 <= x < 1000 and 0 <= y < 1000:
            points[s["shot_id"]] = (x, y)
    return points


def draw_panel(points, labels, highlights, shots):
    image = Image.fromarray(court_image(False)[:, :, ::-1])
    draw = ImageDraw.Draw(image)
    occupied = [(x-14, y-14, x+14, y+14) for x, y in points.values()]
    for sid, (x, y) in points.items():
        tag = str(sid) + ("?" if shots[sid]["uncertain"] else "")
        w = int(font(19, True).getlength(tag) / 2) + 4
        for distance in range(30, 1000, 12):
            for i in range(16):
                angle = i * math.pi / 8
                a, b = round(x+distance*math.cos(angle)), round(y+distance*math.sin(angle))
                box = a-w, b-12, a+w, b+12
                if not (w < a < 1000-w and 12 < b < 988):
                    continue
                if all(box[2] < l or box[0] > r or box[3] < t or box[1] > bottom
                       for l, t, r, bottom in occupied):
                    break
            else:
                continue
            break
        occupied.append(box)
        if sid not in labels:
            continue
        draw.line((x, y, a, b), MUTED, 1)
        draw.rounded_rectangle(box, radius=5, fill=ORANGE if sid in highlights else "white")
        text(draw, a, b, tag, 19, "white" if sid in highlights else INK, True, "mm")
    for sid, label in labels.items():
        if sid not in points:
            continue
        x, y = points[sid]
        if shots[sid]["extrapolated"]:
            for deg in range(0, 360, 60):
                draw.arc((x-14, y-14, x+14, y+14), deg, deg+36, INK, 2)
        if label == "make":
            draw.ellipse((x-8, y-8, x+8, y+8), "white", COLORS[label], 4)
        else:
            for v in (-7, 7):
                draw.line((x-v, y-7, x+v, y+7), COLORS[label], 5)
    return image


def comparison(report, path):
    m = report["metrics"]
    matches = report["matches"]
    shots = {p["prediction"]["shot_id"]: p["prediction"] for p in matches}
    shots.update({s["shot_id"]: s for s in report["false_positives"]})
    points = positions(shots.values())
    predictions = {k: s["label"] for k, s in sorted(shots.items())}
    actual = {p["prediction"]["shot_id"]: p["annotation"]["label"] for p in matches}
    highlights = {k for k in predictions if predictions[k] != actual.get(k)}
    notes = []
    for label, truth in (("make", "miss"), ("miss", "make")):
        ids = [str(k) for k in actual if predictions[k] == label and actual[k] != label]
        if ids:
            notes.append(f"Predicted {label}, actual {truth}     Shot IDs " + ", ".join(ids))
    for s in report["false_positives"]:
        notes.append(f"Unmatched prediction     Shot {s['shot_id']} ({s['label']}) at {s['start']:g}–{s['end']:g} s")
    for a in report["false_negatives"]:
        notes.append(f"Missed attempt     {a['start']:g}–{a['end']:g} s ({a['label']}, Excel row {a['row']})")
    if shots.keys() - points.keys():
        notes.append("No drawable position for shots " + ", ".join(map(str, sorted(shots.keys()-points.keys()))))
    lines = [line for note in notes for line in textwrap.wrap(note, 105)] or ["No disagreements or unmatched attempts."]
    height = min(1000, max([780] + [y+120 for _, y in points.values()]))
    panel_height = round(836 * height / 1000)
    footer = 205 + panel_height
    image = Image.new("RGB", (1800, footer+169+34*len(lines)), "white")
    draw = ImageDraw.Draw(image)
    text(draw, 48, 57, f"{report['session']}    /    Make and miss comparison", 38, bold=True)
    text(draw, 1752, 57, f"{m['correct']} / {m['tp']} correct among matches", 29, TEAL, True, "rm")
    text(draw, 48, 111, "Both panels use predicted locations. Excel provides time and outcome only. Missed shots have no position.", 24, MUTED)
    for x, title, labels in [(48, "System predictions", predictions), (916, "Manual labels on matched shots", actual)]:
        text(draw, x, 176, title, 28, bold=True)
        values = list(labels.values())
        text(draw, x+836, 176, f"{values.count('make')} make   /   {values.count('miss')} miss", 22, MUTED, anchor="rm")
        panel = draw_panel(points, labels, highlights, shots)
        image.paste(panel.crop((0, 0, 1000, height)).resize((836, panel_height), Image.Resampling.LANCZOS), (x, 205))
    text(draw, 48, footer+43, "Green circle = make     Red cross = miss     Dashed ring = extrapolated     ? = uncertain", 21, MUTED)
    text(draw, 1752, footer+43, "Calibration   " + report["calibration_status"], 20, MUTED, anchor="rm")
    draw.line((48, footer+79, 1752, footer+79), "#cdd7df", 2)
    text(draw, 48, footer+117, "Disagreements and unmatched attempts", 24, ORANGE, True)
    for i, line in enumerate(lines):
        text(draw, 48, footer+159+i*34, line, 22)
    image.save(path)
