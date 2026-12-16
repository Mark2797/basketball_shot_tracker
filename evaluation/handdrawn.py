"""Compare the original handwritten shot map with independently projected shots."""
from io import BytesIO
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw

from tracker_pipeline.stage2.custom_court import BASELINE_Y, WIDTH_PX
from .visualization import MUTED, TEAL, draw_panel, positions, text


def render_sketch(pdf):
    """Register the single-page log using its long, horizontal black baseline."""
    result = subprocess.run(
        ["pdftoppm", "-f", "1", "-singlefile", "-scale-to", "2800", "-png", "-"],
        input=pdf, capture_output=True, timeout=30, check=False,
    )
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace").strip())
    page = Image.open(BytesIO(result.stdout)).convert("RGB")
    pixels = np.asarray(page)
    dark = (pixels.max(axis=2) < 110).astype(np.uint8)
    # Suppress text and vertical strokes before measuring the baseline endpoints.
    kernel = np.ones((1, page.width // 3), np.uint8)
    horizontal = cv2.morphologyEx(dark, cv2.MORPH_OPEN, kernel)
    y = int(horizontal.sum(axis=1).argmax())
    xs = np.flatnonzero(horizontal[y])
    if not len(xs):
        raise ValueError("Could not locate the court baseline")
    left, right = int(xs[0]), int(xs[-1])
    center = (left + right) / 2
    rows = np.flatnonzero(horizontal[:, int(center)])
    y = float(np.median(rows))
    scale = (right - left) / WIDTH_PX
    # Use a single scale factor to preserve all handwriting and court proportions.
    panel = page.transform((1000, 1000), Image.Transform.AFFINE,
                           (scale, 0, center - 500 * scale, 0, scale, y - BASELINE_Y * scale),
                           resample=Image.Resampling.BICUBIC, fillcolor="white")
    return panel


def compare_sketch(report, pdf, path):
    manual = render_sketch(pdf)
    attempts = [m["prediction"] for m in report["matches"]] + report["false_positives"]
    shots = {s["shot_id"]: s for s in sorted(attempts, key=lambda s: s["shot_id"])}
    points = positions(shots.values())
    predicted = draw_panel(points, {k: s["label"] for k, s in shots.items()}, set(), shots)
    h = min(1000, max([785] + [y+110 for _, y in points.values()]))
    # Remove the page heading above the baseline in both panels.
    top = BASELINE_Y - 45
    image = Image.new("RGB", (2140, h-top+355), "white")
    draw = ImageDraw.Draw(image)
    text(draw, 50, 58, f"{report['session']}    /    Shot locations", 42, bold=True)
    text(draw, 2090, 58, report["session"] + ".mp4.pdf", 24, MUTED, anchor="rm")
    draw.line((50, 107, 2090, 107), "#cdd7df", 2)
    text(draw, 50, 155, "System predictions", 31, bold=True)
    text(draw, 1050, 155, f"{len(points)} of {len(shots)} plotted", 23, TEAL, True, "rm")
    text(draw, 1090, 155, "Original hand-drawn annotations", 31, bold=True)
    for x, panel in ((50, predicted), (1090, manual)):
        image.paste(panel.crop((0, top, 1000, h)), (x, 200))
        draw.rectangle((x, 200, x+999, 199+h-top), outline="#d5dfe6", width=2)
    footer = 200+h-top
    outside = sum(shots[k]["extrapolated"] for k in points)
    text(draw, 50, footer+48, f"Dashed ring = extrapolated ({outside})     ? = uncertain position", 24, MUTED)
    text(draw, 1090, footer+48, "Green circle = make      Red cross = miss", 24, MUTED)
    text(draw, 50, footer+105, "Calibration   " + report["calibration_status"], 23, MUTED)
    text(draw, 1090, footer+105, "Visual comparison only. The sketch has no per-shot IDs.", 23, MUTED)
    image.save(path)
