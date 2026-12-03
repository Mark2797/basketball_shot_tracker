"""Stage 1 raw object detection for single-shooter basketball videos."""

import os

# Set before importing Ultralytics or loading checkpoints.
os.environ["ULTRALYTICS_SAFE_LOAD"] = "1"
os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"

import json
from contextlib import closing
from pathlib import Path


class ObjectDetector:
    """Generate unassociated person, ball, and hoop candidates per frame."""

    def __init__(self, model_dir, device=None):
        import torch
        from ultralytics import YOLO

        model_dir = Path(model_dir)
        person_path = model_dir / "yolo11m.pt"
        basketball_path = model_dir / "basketball_yolov8.pt"

        for path in (person_path, basketball_path):
            if not path.is_file():
                raise FileNotFoundError(path)

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"

        self.device = device
        self.configuration = {
            "person_imgsz": 640,
            "basketball_imgsz": 1920,
            "person_conf": 0.50,
            "ball_conf": 0.15,
            "hoop_conf": 0.50,
            "roi_model": "YOLO11m",
            "roi_imgsz": 640,
            "roi_conf": 0.15,
        }
        self.person_model = YOLO(person_path).to(device)
        self.basketball_model = YOLO(basketball_path).to(device)

    @staticmethod
    def extract_detections(result, class_id, confidence, label, source):
        detections = []
        for box in result.boxes:
            if int(box.cls.item()) != class_id:
                continue
            score = float(box.conf.item())
            if score < confidence:
                continue
            detections.append({
                "class": label,
                "confidence": score,
                "bbox": box.xyxy[0].cpu().tolist(),
                "source": source,
            })
        return detections

    @staticmethod
    def get_person_roi(image, person_bbox):
        x1, y1, x2, y2 = person_bbox
        height = y2 - y1
        if height <= 0 or x2 <= x1:
            return None
        center_x = (x1 + x2) / 2
        left = max(0, int(center_x - height))
        right = min(image.shape[1], int(center_x + height))
        top = max(0, int(y1 - 0.65 * height))
        bottom = min(image.shape[0], int(y2 + 0.10 * height))
        if right <= left or bottom <= top:
            return None
        return left, top, right, bottom

    def _predict(self, model, image, classes, imgsz, conf):
        return model.predict(
            source=image,
            classes=classes,
            imgsz=imgsz,
            conf=conf,
            device=self.device,
            verbose=False,
        )[0].cpu()

    def detect(self, frame):
        """Return all five candidate lists in original-image xyxy coordinates."""
        cfg = self.configuration
        coco = self._predict(
            self.person_model, frame, [0, 32], cfg["person_imgsz"],
            min(cfg["person_conf"], cfg["ball_conf"]),
        )
        custom = self._predict(
            self.basketball_model, frame, [0, 1], cfg["basketball_imgsz"],
            min(cfg["ball_conf"], cfg["hoop_conf"]),
        )
        persons = self.extract_detections(
            coco, 0, cfg["person_conf"], "person", "YOLO11m"
        )
        primary_balls = self.extract_detections(
            custom, 0, cfg["ball_conf"], "primary_ball", "Basketball YOLOv8"
        )
        fallback_balls = self.extract_detections(
            coco, 32, cfg["ball_conf"], "fallback_ball", "YOLO11m"
        )
        hoops = self.extract_detections(
            custom, 1, cfg["hoop_conf"], "hoop", "Basketball YOLOv8"
        )

        roi_balls = []
        if persons:
            person = max(persons, key=lambda d: d["confidence"])
            roi = self.get_person_roi(frame, person["bbox"])
            if roi is not None:
                left, top, right, bottom = roi
                crop = frame[top:bottom, left:right]
                if crop.size > 0:
                    result = self._predict(
                        self.person_model, crop, [32], cfg["roi_imgsz"],
                        cfg["roi_conf"],
                    )
                    roi_balls = self.extract_detections(
                        result, 32, cfg["roi_conf"], "roi_ball", "YOLO11m ROI"
                    )
                    for ball in roi_balls:
                        x1, y1, x2, y2 = ball["bbox"]
                        ball["bbox"] = [
                            x1 + left, y1 + top, x2 + left, y2 + top
                        ]

        return {
            "persons": persons,
            "primary_balls": primary_balls,
            "fallback_balls": fallback_balls,
            "hoops": hoops,
            "roi_balls": roi_balls,
        }

    def detect_sample(self, sample):
        """Process one VideoProcessor sample, preserving its global identity."""
        return {
            "frame_id": sample["frame_id"],
            "timestamp": sample["timestamp"],
            **self.detect(sample["image"]),
        }

    def iter_detections(self, video, start_time=0.0, end_time=None):
        """Yield raw detections without retaining decoded video images."""
        with closing(video.frames(start_time=start_time, end_time=end_time)) as frames:
            for sample in frames:
                yield self.detect_sample(sample)

    def process_video(self, video, start_time=0.0, end_time=None, progress_every=0):
        """Collect the raw detection cache for the requested time interval."""
        metadata = video.get_metadata()
        frames = []
        for record in self.iter_detections(video, start_time, end_time):
            frames.append(record)
            if progress_every > 0 and len(frames) % progress_every == 0:
                print(f"Processed {len(frames)} frames")
        if not frames:
            raise ValueError("No frames processed in the requested interval")
        return {
            "metadata": metadata,
            "start_time": start_time,
            "end_time": end_time,
            "configuration": dict(self.configuration),
            "frames": frames,
        }

    @staticmethod
    def save_cache(payload, output_path):
        """Write a raw detection cache using the existing JSON schema."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, allow_nan=False)
        return output_path

    @staticmethod
    def load_cache(path):
        """Load cached detections without running inference."""
        with Path(path).open(encoding="utf-8") as f:
            return json.load(f)
