"""Clean relative template reconstructed from the supplied court sketch.

Only floor geometry is used, never the O/X shot outcomes. The proportions are
illustrative, not a measured regulation court. x=0 is the baseline center;
y increases into the court; one relative unit equals the drawn court width.
"""

import cv2
import numpy as np

MODEL = "custom_reference_half_court_v1"
SIZE = (1000, 1000)
BASELINE_Y = 100
WIDTH_PX = 900
# Coordinates measured from the supplied sketch's line layout (not shot marks).
SKETCH_CENTER_X = 296
SKETCH_BASELINE_Y = 56
SKETCH_WIDTH = 404


def relative(x, y):
    return ((x - SKETCH_CENTER_X) / SKETCH_WIDTH,
            (y - SKETCH_BASELINE_Y) / SKETCH_WIDTH)


def canvas_point(x, y):
    return [int(round(500 + WIDTH_PX * x)), int(round(BASELINE_Y + WIDTH_PX * y))]


ARC_RADIUS = 190
ARC_CENTER_Y = 74
ARC_DX = float(np.sqrt(ARC_RADIUS ** 2 - (SKETCH_BASELINE_Y - ARC_CENTER_Y) ** 2))
LANDMARKS = {
    "1": ("left lane / baseline corner", relative(249, 56)),
    "2": ("right lane / baseline corner", relative(343, 56)),
    "3": ("left lane / free-throw line / circle junction", relative(249, 215)),
    "4": ("right lane / free-throw line / circle junction", relative(343, 215)),
    "5": ("free-throw circle apex toward baseline", relative(296, 168)),
    "6": ("free-throw circle apex away from baseline", relative(296, 262)),
    "7": ("left outer arc / baseline junction", relative(296 - ARC_DX, 56)),
    "8": ("right outer arc / baseline junction", relative(296 + ARC_DX, 56)),
    "9": ("left sideline / baseline corner", relative(94, 56)),
    "10": ("right sideline / baseline corner", relative(498, 56)),
}
# Keep point 5 readable in previously saved annotations, but do not offer a
# landmark on the half-circle removed from the current drawing.
ANNOTATION_LANDMARKS = {key: value for key, value in LANDMARKS.items() if key != "5"}


def court_image(markers=True):
    image = np.full((SIZE[1], SIZE[0], 3), 248, np.uint8)

    def point(x, y):
        return tuple(canvas_point(*relative(x, y)))

    def line(a, b, thickness=3):
        cv2.line(image, point(*a), point(*b), (35, 35, 35), thickness, cv2.LINE_AA)

    line((94, 56), (498, 56), 4)
    line((94, 56), (94, 333), 4)
    line((498, 56), (498, 333), 4)
    # Short open ends reproduce the sketch, not a claimed midcourt boundary.
    line((94, 333), (112, 333), 4)
    line((480, 333), (498, 333), 4)
    line((249, 56), (249, 215))
    line((343, 56), (343, 215))
    line((249, 215), (343, 215))
    center = point(296, 215)
    radius = int(round(WIDTH_PX * 47 / SKETCH_WIDTH))
    cv2.ellipse(image, center, (radius, radius), 0, 0, 180,
                (35, 35, 35), 3, cv2.LINE_AA)
    start = float(np.arcsin((56 - ARC_CENTER_Y) / ARC_RADIUS))
    angles = np.linspace(start, np.pi - start, 400)
    arc = np.array([point(296 + ARC_RADIUS * np.cos(a), ARC_CENTER_Y + ARC_RADIUS * np.sin(a))
                    for a in angles], np.int32)
    cv2.polylines(image, [arc], False, (35, 35, 35), 4, cv2.LINE_AA)
    for y in (96, 137, 170, 202):
        line((241, y), (249, y), 2)
        line((343, y), (351, y), 2)
    if markers:
        cv2.putText(image, "CUSTOM COURT - RELATIVE UNITS", (110, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, .8, (35, 35, 35), 2)
        cv2.putText(image, "Sketch proportions; actual dimensions unverified", (90, 940),
                    cv2.FONT_HERSHEY_SIMPLEX, .6, (60, 60, 60), 1)
        for key, (_, xy) in ANNOTATION_LANDMARKS.items():
            x, y = canvas_point(*xy)
            cv2.circle(image, (x, y), 6, (0, 125, 220), -1, cv2.LINE_AA)
            cv2.putText(image, key, (x+10, y-8), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 125, 220), 1)
    return image
