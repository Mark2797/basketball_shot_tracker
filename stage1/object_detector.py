"""Phase 2: generate raw object candidates for single-shooter basketball videos.

Two pretrained models provide full-frame detections, and a person-centered
ROI pass provides complementary ball candidates. All retained bounding boxes
are exported in source-image pixel coordinates (xyxy). Association and
cross-source merging are deferred to Phase 3 so inference can be cached and
reused independently of tracking experiments.
"""

import os

# Set before importing Ultralytics or loading checkpoints.
os.environ["ULTRALYTICS_SAFE_LOAD"] = "1"
os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"

import json
from contextlib import closing
from pathlib import Path


class ObjectDetector:
    """Generate and cache unassociated person, ball, and hoop candidates.

    The basketball-specific YOLOv8 is the primary ball and hoop detector;
    COCO-pretrained YOLO11m supplies person and complementary ball detections.
    The same YOLO11m instance is reused for the optional ROI pass.
    """

    def __init__(self, model_dir, device=None):
        """Load pretrained weights and configure the inference device.

        Args:
            model_dir (str or Path): Directory containing yolo11m.pt and
                basketball_yolov8.pt.
            device (str or None): Explicit PyTorch device. If None, prefer CUDA,
                then Apple MPS, then CPU.

        Raises:
            FileNotFoundError: If either checkpoint is missing.
        """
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
        # Use a larger inference size for the custom model to preserve small
        # ball and hoop details. Retain lower-confidence ball candidates for
        # later temporal association instead of discarding them prematurely.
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
        """Filter one YOLO result by class and minimum confidence.

        Args:
            result: Ultralytics Results object for a single image.
            class_id (int): Model-specific class index to retain.
            confidence (float): Inclusive confidence threshold.
            label (str): Label used in the output cache.
            source (str): Inference-pass identifier for downstream association.

        Returns:
            list[dict]: Records containing class, confidence, bbox, and source.
                Boxes are xyxy pixels in the input image's coordinate system;
                ROI boxes must be translated by the caller.
        """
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
        """Construct a scale-adaptive crop around a detected person.

        Args:
            image: Full-frame image array of shape (H, W, C).
            person_bbox: Person bounding box in full-frame xyxy pixels.

        Returns:
            tuple or None: Integer (left, top, right, bottom) slice bounds,
                clipped to the image, or None for a degenerate box or crop.

        The crop scales with person height and includes additional space above
        and beside the shooter to capture the ball during possession and release.
        """
        x1, y1, x2, y2 = person_bbox
        height = y2 - y1
        if height <= 0 or x2 <= x1:
            return None
        # Expand horizontally by one person height on each side of the center,
        # with extra room above the person and a smaller margin below.
        center_x = (x1 + x2) / 2
        left = max(0, int(center_x - height))
        right = min(image.shape[1], int(center_x + height))
        top = max(0, int(y1 - 0.65 * height))
        bottom = min(image.shape[0], int(y2 + 0.10 * height))
        if right <= left or bottom <= top:
            return None
        return left, top, right, bottom

    def _predict(self, model, image, classes, imgsz, conf):
        """Run one model on one image and return its first CPU Results object.

        The classes, inference image size, and confidence floor are supplied
        by the calling pass. Ultralytics maps detections back to the input
        image (full frame or crop) rather than the resized model tensor.
        """
        return model.predict(
            source=image,
            classes=classes,
            imgsz=imgsz,
            conf=conf,
            device=self.device,
            verbose=False,
        )[0].cpu()

    def detect(self, frame):
        """Run all applicable detection passes for one BGR frame.

        Args:
            frame: Original BGR image array with shape (H, W, 3).

        Returns:
            dict: Five candidate lists: persons, primary_balls (YOLOv8),
                fallback_balls (YOLO11m full frame), hoops (YOLOv8), and
                roi_balls (YOLO11m crop). All boxes are full-frame xyxy pixels.
                An empty list means no retained candidates for that pass.

        The ROI pass runs whenever a valid person crop exists, even if a
        full-frame ball candidate is already available. No cross-pass ranking
        or temporal association is performed here.
        """
        cfg = self.configuration
        # Run each full-frame model once at the lowest relevant confidence
        # threshold, then apply individual class thresholds to its results.
        coco = self._predict(
            self.person_model, frame, [0, 32], cfg["person_imgsz"],
            min(cfg["person_conf"], cfg["ball_conf"]),
        )
        custom = self._predict(
            self.basketball_model, frame, [0, 1], cfg["basketball_imgsz"],
            min(cfg["ball_conf"], cfg["hoop_conf"]),
        )
        # COCO IDs: person=0, sports ball=32. Custom IDs: basketball=0, hoop=1.
        # "Fallback" identifies a complementary source, not a conditional pass.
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

        # Cropping magnifies the ball relative to the model input. Retain
        # full-frame passes because the ball can leave the ROI during flight.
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
                    # YOLO returns crop-local coordinates; add the crop origin so all
                    # candidates share the same full-frame coordinate system.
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
        """Detect objects in one VideoProcessor sample.

        Returns a JSON-compatible frame record with the original frame_id and
        source-relative timestamp, plus the five candidate lists. The decoded
        image is not included in the record.
        """
        return {
            "frame_id": sample["frame_id"],
            "timestamp": sample["timestamp"],
            **self.detect(sample["image"]),
        }

    def iter_detections(self, video, start_time=0.0, end_time=None):
        """Stream detection records for [start_time, end_time), in seconds.

        Args:
            video: VideoProcessor instance (or compatible frame provider).
            start_time (float): Inclusive start relative to the source.
            end_time (float or None): Exclusive end, or None for the full tail.

        Yields:
            dict: One raw detection record per decoded frame, in source order.
        """
        # Close the frame generator (and its container) if iteration ends early.
        with closing(video.frames(start_time=start_time, end_time=end_time)) as frames:
            for sample in frames:
                yield self.detect_sample(sample)

    def process_video(self, video, start_time=0.0, end_time=None, progress_every=0):
        """Collect a raw detection cache for a source-relative time interval.

        Args:
            video: VideoProcessor instance (or compatible frame provider).
            start_time (float): Inclusive start in seconds.
            end_time (float or None): Exclusive end in seconds.
            progress_every (int): Print progress every N processed frames;
                nonpositive values disable progress reporting.

        Returns:
            dict: Video metadata, requested interval, detection configuration,
                and ordered frame records (without decoded images).

        Raises:
            ValueError: If the interval yields no frames.
        """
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
        """Write the raw detection payload as UTF-8 JSON.

        Create parent directories if necessary and return the output Path.
        Non-finite floats are rejected by JSON serialization to keep the
        cache interoperable with downstream tools.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, allow_nan=False)
        return output_path

    @staticmethod
    def load_cache(path):
        """Read an existing JSON cache without running model inference.

        Returns the deserialized payload; this method does not validate its
        schema or compare it with the current detector configuration.
        """
        with Path(path).open(encoding="utf-8") as f:
            return json.load(f)
