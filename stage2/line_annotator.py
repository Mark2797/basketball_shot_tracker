"""Review proposed floor markings and independently mark complete check features."""

import copy

import cv2
import numpy as np

from .artifacts import write_new
from .court_lines import CHECK_COLOR, FIT_COLOR, MODEL_COLOR, validate_observations
from .custom_court import court_image
from .line_geometry import SEGMENTS, projected_segments


def review_markings(reference, seed, data, destination):
    names = list(SEGMENTS)
    curves = projected_segments(seed, names)
    proposals = data["proposals"]
    observations = copy.deepcopy(data["observations"])
    template = cv2.resize(court_image(False), (300, 300))
    source_size = (850, round(reference.shape[0] * 850 / reference.shape[1]))
    window = "Court lines"
    index = 0
    message = "Choose a marking at right. Inspect every candidate before accepting."
    show_proposals = True

    def current():
        return observations.setdefault(names[index], {"role": "fit", "image": []})

    def click(event, x, y, flags, param):
        nonlocal index, message, show_proposals
        if event == cv2.EVENT_LBUTTONDOWN and 870 <= x <= 1170 and 390 <= y < 390 + 28 * len(names):
            index = (y - 390) // 28
            show_proposals = True
            return
        if not (10 <= x < 10 + source_size[0] and 80 <= y < 80 + source_size[1]):
            return
        point = np.array([(x - 10) * reference.shape[1] / source_size[0],
                          (y - 80) * reference.shape[0] / source_size[1]])
        marking = current()
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(marking["image"]) < 200 and point.tolist() not in marking["image"]:
                marking["image"].append(point.tolist())
        if event == cv2.EVENT_RBUTTONDOWN and marking["image"]:
            distances = np.linalg.norm(np.asarray(marking["image"]) - point, axis=1)
            if np.min(distances) <= 22 * reference.shape[1] / source_size[0]:
                marking["image"].pop(int(np.argmin(distances)))
            else:
                message = "Right click near a saved sample to remove it."

    def render():
        name = names[index]
        marking = observations.get(name, {"role": "fit", "image": []})
        is_fit = marking["role"] == "fit"
        color = FIT_COLOR if is_fit else CHECK_COLOR
        canvas = np.full((633, 1180, 3), 37, np.uint8)
        image = cv2.resize(reference, source_size)
        image_scale = np.asarray(source_size) / reference.shape[1::-1]
        if is_fit and show_proposals:
            xy = np.rint(np.clip(curves[name] * image_scale, -2**27, 2**27)).astype(np.int32)
            cv2.polylines(image, [xy], False, MODEL_COLOR, 1, cv2.LINE_AA)
            for point in proposals.get(name, []):
                cv2.circle(image, tuple(np.rint(point * image_scale).astype(int)), 3,
                           MODEL_COLOR, 1, cv2.LINE_AA)
        for point in marking["image"]:
            cv2.circle(image, tuple(np.rint(point * image_scale).astype(int)), 4, color, -1, cv2.LINE_AA)
        canvas[80:80+source_size[1], 10:10+source_size[0]] = image
        detail = template.copy()
        highlight = np.rint(SEGMENTS[name] * .3).astype(np.int32)
        cv2.polylines(detail, [highlight], False, color, 3, cv2.LINE_AA)
        canvas[80:380, 870:1170] = detail
        for i, key in enumerate(names):
            y = 390 + i * 28
            item = observations.get(key, {})
            if i == index:
                cv2.rectangle(canvas, (870, y), (1170, y+25), (77, 77, 77), -1)
            count = len(item.get("image", []))
            row_color = CHECK_COLOR if item.get("role") == "check" else FIT_COLOR
            _label(canvas, f"{key}  [{item.get('role', 'fit')}]  {count} pts", 880, y+17, row_color)
        _label(canvas, f"{data['session']}   {name}   {marking['role'].upper()}", 10, 24)
        _label(canvas, "Left click add | Right click remove | A accept proposals | V hide/show | X clear", 10, 46)
        _label(canvas, "C mark for independent check | F mark for fit | S save | Esc cancel", 10, 68)
        _label(canvas, message, 10, 610)
        return canvas

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    try:
        cv2.imshow(window, render())
        cv2.setMouseCallback(window, click)
        while True:
            cv2.imshow(window, render())
            code = cv2.waitKey(30) & 255
            key = chr(code).lower()
            if code == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                raise KeyboardInterrupt("Review cancelled")
            if key in ("c", "f"):
                role = "check" if key == "c" else "fit"
                if current()["role"] != role:
                    observations[names[index]] = {"role": role, "image": []}
                    message = ("Mark the visible check line directly on the floor."
                               if role == "check" else "Fit role selected. Previous samples cleared.")
            if key == "a" and current()["role"] == "fit":
                points = proposals.get(names[index], [])
                if points:
                    current()["image"] = copy.deepcopy(points)
                    message = "Candidates copied. Right click off-line points to remove them."
            if key == "x":
                current()["image"] = []
            if key == "v":
                show_proposals = not show_proposals
            if key == "s":
                confirmed = {**data, "review_status": "confirmed",
                             "observations": {name: item for name, item in observations.items()
                                              if item["image"]}}
                try:
                    fitted, _ = validate_observations(confirmed, reference.shape[1::-1])
                    if len(fitted) < 3:
                        raise ValueError("Confirm at least three fit markings before saving.")
                    write_new(destination, confirmed)
                    print(f"Saved {destination}")
                    return
                except ValueError as error:
                    message = str(error)
    finally:
        cv2.destroyWindow(window)


def _label(image, text, x, y, color=(235, 235, 235)):
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .49, color, 1, cv2.LINE_AA)
