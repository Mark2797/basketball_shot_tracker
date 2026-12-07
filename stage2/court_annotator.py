"""Single fixed-scale OpenCV court annotator with explicit landmark buttons."""

import cv2
import numpy as np


class CourtAnnotationSession:
    """Display coordinates are explicit; original image pixels are saved."""

    source_origin = (20, 110)
    plan_origin = (760, 110)
    source_width = 720
    plan_width = 400
    button_y = 575
    button_width = 160
    button_height = 42

    def __init__(self, reference, template, landmarks, canvas_point, fit_count, check_count,
                 template_label="NBA TEMPLATE (ASSUMED)"):
        self.reference = reference
        self.template = template
        self.landmarks = landmarks
        self.template_label = template_label
        self.canvas_point = canvas_point
        self.fit_count = fit_count
        self.total = fit_count + check_count
        self.source_scale = self.source_width / reference.shape[1]
        self.plan_scale = self.plan_width / template.shape[1]
        self.pairs = []
        self.pending = None
        self.message = "Click a numbered BUTTON below, then the matching floor point."

    @property
    def complete(self):
        return len(self.pairs) == self.total

    def button_rect(self, index):
        return (20 + (index % 7) * (self.button_width + 4),
                self.button_y + (index // 7) * (self.button_height + 4),
                self.button_width, self.button_height)

    def select(self, key):
        if key in {x["landmark"] for x in self.pairs}:
            self.pending = None
            self.message = f"Landmark {key} already used. Choose another or press U to undo."
            return
        self.pending = key
        self.message = f"Now click SOURCE floor: {key} - {self.landmarks[key][0]}"

    def click(self, x, y):
        if self.complete:
            return
        for index, key in enumerate(self.landmarks):
            bx, by, bw, bh = self.button_rect(index)
            if bx <= x < bx + bw and by <= y < by + bh:
                self.select(key)
                return
        px, py = self.plan_origin
        if px <= x < px + self.plan_width and py <= y < py + self.plan_width:
            options = [(np.linalg.norm(np.array([x - px, y - py]) -
                                      np.asarray(self.canvas_point(*xy)) * self.plan_scale), key)
                       for key, (_, xy) in self.landmarks.items()]
            distance, key = min(options)
            if distance <= 16:
                self.select(key)
            else:
                self.message = "No marker here. Use a numbered BUTTON below."
            return
        sx, sy = self.source_origin
        height = round(self.reference.shape[0] * self.source_scale)
        if sx <= x < sx + self.source_width and sy <= y < sy + height:
            if self.pending is None:
                self.message = "First choose a numbered BUTTON below; then click the source."
                return
            point = [(x - sx) / self.source_scale, (y - sy) / self.source_scale]
            key = self.pending
            self.pairs.append({"role": "fit" if len(self.pairs) < self.fit_count else "check",
                               "landmark": key, "image": point,
                               "plane": self.canvas_point(*self.landmarks[key][1])})
            self.pending = None
            self.message = f"Recorded {key}. Choose the next numbered BUTTON. U undoes the last pair."
            return
        self.message = "Click a numbered BUTTON below, then a point inside the source image."

    def undo(self):
        if self.pending is not None:
            self.pending = None
        elif self.pairs:
            self.pairs.pop()
        self.message = "Undone. Choose a numbered BUTTON, then its matching source floor point."

    def render(self):
        canvas = np.full((695, 1180, 3), 245, np.uint8)
        role = "FIT" if len(self.pairs) < self.fit_count else "CHECK"
        cv2.putText(canvas, f"Pair {len(self.pairs)+1}/{self.total} ({role}) | U: undo | Esc: cancel without saving",
                    (20, 28), cv2.FONT_HERSHEY_SIMPLEX, .65, (35, 35, 35), 2)
        cv2.putText(canvas, self.message, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 40, 180), 1)
        cv2.putText(canvas, "SOURCE - click the physical floor landmark", (20, 96),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, (30, 30, 30), 1)
        cv2.putText(canvas, self.template_label, (760, 96),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, (30, 30, 30), 1)
        source_height = round(self.reference.shape[0] * self.source_scale)
        source = cv2.resize(self.reference, (self.source_width, source_height))
        plan = cv2.resize(self.template, (self.plan_width, self.plan_width))
        for pair in self.pairs:
            p = tuple(np.rint(np.asarray(pair["image"]) * self.source_scale).astype(int))
            cv2.circle(source, p, 4, (0, 140, 0), -1)
            cv2.putText(source, pair["landmark"], (p[0]+6, p[1]-6), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 110, 0), 1)
        sx, sy = self.source_origin
        px, py = self.plan_origin
        canvas[sy:sy+source_height, sx:sx+self.source_width] = source
        canvas[py:py+self.plan_width, px:px+self.plan_width] = plan
        used = {x["landmark"] for x in self.pairs}
        for index, key in enumerate(self.landmarks):
            x, y, w, h = self.button_rect(index)
            color = (165, 210, 165) if key in used else ((70, 210, 245) if key == self.pending else (215, 215, 215))
            cv2.rectangle(canvas, (x, y), (x+w-1, y+h-1), color, -1)
            cv2.putText(canvas, f"{key}" + (" used" if key in used else " select"),
                        (x+15, y+27), cv2.FONT_HERSHEY_SIMPLEX, .6, (25, 25, 25), 1)
        cv2.putText(canvas, "Use real floor landmarks only. Cancel if the template point cannot be identified.",
                    (20, 685), cv2.FONT_HERSHEY_SIMPLEX, .5, (50, 50, 50), 1)
        return canvas


def collect_pairs(reference, template, landmarks, canvas_point, fit_count, check_count,
                  template_label="NBA TEMPLATE (ASSUMED)"):
    state = CourtAnnotationSession(reference, template, landmarks, canvas_point, fit_count, check_count,
                                   template_label)
    window = "Court annotation - select a numbered button, then source floor"
    # A fixed display size avoids ambiguity between native/resized coordinates.
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)

    def on_mouse(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            state.click(x, y)
            print(state.message, flush=True)

    try:
        cv2.imshow(window, state.render())
        cv2.setMouseCallback(window, on_mouse)
        while not state.complete:
            cv2.imshow(window, state.render())
            key = cv2.waitKey(30) & 255
            if key == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                raise KeyboardInterrupt("Cancelled; nothing was saved")
            if key in (ord("u"), ord("U"), 8, 127):
                state.undo()
    finally:
        cv2.destroyWindow(window)
    return state.pairs
