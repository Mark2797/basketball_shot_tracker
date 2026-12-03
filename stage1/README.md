# Basketball Shot Tracker — Stage 1 Pipeline

**CSCI 5561 Final Project**  
Object Detection, Shot Identification, and Shot Frame Estimation

## 1. Goal and Scope

Adapt OmniScorer's Stage 1 to a fixed-camera basketball practice video containing exactly one shooter and one basketball. Identify each shot attempt, extract its video clip, and provide bounding boxes and a representative shot frame for Stage 2. Each input is a manually selected, continuous segment of the recording with no internal cuts; segments containing additional people or basketballs are excluded before processing.

| Input | Output |
|---|---|
| Continuous single-shooter shooting-session MP4 | Individual shot clips and representative shot frames |
| One shooter, one basketball, and one target hoop | Shooter, basketball, and hoop bounding boxes |
| Nominally fixed camera; minor vibration and other visible hoops may be present | Frame indices, timestamps, and detection metadata |

**Stage 2 handles:** Make/Miss classification, court calibration, homography, and 2D shot localization. Stage 1 does not classify shot outcomes.

## 2. Overall Pipeline

```mermaid
flowchart TD
    A[Continuous single-shooter, single-ball video] --> B[Video preprocessing: Decode every frame]
    subgraph S1[Stage 1]
        B --> C1[YOLO11m: Person and ball detection]
        B --> C2[Basketball YOLOv8: Ball and hoop detection]
        C1 --> R[Expanded person ROI crop]
        B --> R
        R --> C3[YOLO11m: ROI ball detection]
        C3 --> T[Restore original image coordinates]
        C1 --> Q[Raw detection cache]
        C2 --> Q
        T --> Q
        Q --> D[Dynamic hoop localization]
        Q --> E[Single-ball association and tracking]
        D --> F
        E --> F[Rule-based shot attempt detection]
        F --> G[Shot clip extraction]
        F --> H[Pre-takeoff shot frame estimation]
        G --> I[Export clips, frames and bounding boxes]
        H --> I
    end
    I --> J[Stage 2: Make/Miss and court mapping]
    J --> K[2D shot chart]
```

## 3. Pretrained Models

| Model | Weights | Target classes |
|---|---|---|
| [YOLO11m](https://docs.ultralytics.com/models/yolo11/) | `yolo11m.pt` | `person` (COCO class 0), `sports ball` (COCO class 32) |
| [Basketball-specific YOLOv8](https://github.com/avishah3/AI-Basketball-Shot-Detection-Tracker) | [`best.pt`](https://github.com/avishah3/AI-Basketball-Shot-Detection-Tracker/blob/master/best.pt), renamed `basketball_yolov8.pt` | `Basketball` (0), `Basketball Hoop` (1) |

The same YOLO11m weights are reused for full-frame and ROI inference. Basketball YOLOv8 provides the primary full-frame ball detections and hoop detections; YOLO11m provides person detections and complementary ball candidates.

Use pretrained weights without initial fine-tuning. No SAM, pose estimation, full trajectory reconstruction, or multi-object tracking framework is required for the baseline.

Use the normal `YOLO(path)` interface with `ULTRALYTICS_SAFE_LOAD=1` and `TORCH_FORCE_WEIGHTS_ONLY_LOAD=1` set before importing Ultralytics. Verify the source and usage permission of third-party weights.

## 4. Pipeline Details

### 4.1 Video Preprocessing and Object Detection

Use a manually selected continuous video segment containing only one shooter and one basketball, without concatenating disjoint portions of the recording. Treat this segment as the source video for all subsequent processing.

Use PyAV to decode video and read FPS, resolution, duration, and frame timestamps. Convert decoded frames to BGR arrays for OpenCV and model inference. Process every frame within the selected time interval, without frame skipping or temporal resampling. Assign zero-based frame indices relative to the input segment and normalize decoded timestamps relative to its first frame, preserving the original inter-frame timing, including for variable-frame-rate footage.

For each decoded frame, run the following detection passes:

| Model | Input | `imgsz` | Retained classes and minimum confidence |
|---|---|---:|---|
| YOLO11m | Full frame | 640 | Person: 0.50; sports ball: 0.15 |
| Basketball YOLOv8 | Full frame | 1920 | Basketball: 0.15; hoop: 0.50 |
| YOLO11m | Expanded person ROI | 640 | Sports ball: 0.15 |

Run each full-frame model once per frame with inference confidence 0.15, then apply the class-specific thresholds. Run ROI inference on every frame with a valid person ROI, regardless of whether either full-frame model already detected a ball. This keeps detection independent of downstream tracking decisions.

#### Person-centered ROI detection

Select the highest-confidence person detection for ROI construction under the single-shooter assumption. Let its bounding box be `(x1, y1, x2, y2)`, its height be `h = y2 - y1`, and its horizontal center be `cx = (x1 + x2) / 2`. For an image of width `W` and height `H`, use the expanded crop:

```text
left   = max(0, int(cx - h))
right  = min(W, int(cx + h))
top    = max(0, int(y1 - 0.65 * h))
bottom = min(H, int(y2 + 0.10 * h))
```

Crop the original frame using these bounds. The expansion includes space beside and above the shooter for possession, dribbling, and early release. If no valid person box or nonempty crop exists, skip ROI inference for that frame.

Run YOLO11m on the crop with `classes=[32]` and `imgsz=640`. Ultralytics returns boxes in the original crop's coordinate system, so restore each box to the full-frame coordinate system using the crop origin:

```text
(x1_roi + left, y1_roi + top, x2_roi + left, y2_roi + top)
```

ROI detection supplements rather than replaces full-frame detection, which remains necessary when the ball moves away from the shooter. The crop is only a detector input; the original video and shot frames are not spatially cropped.

#### Raw detection cache

Preserve all retained detections from the three passes before cross-source duplicate removal, single-ball association, or tracking. Store `class`, `bbox`, `confidence`, and `source` for each detection, together with the frame index and timestamp. All boxes use original-image pixel coordinates in `xyxy` format, including restored ROI boxes. Use separate candidate lists for `persons`, `primary_balls`, `fallback_balls`, `hoops`, and `roi_balls`. An empty list denotes no retained detections for that source.

### 4.2 Dynamic Hoop Localization

1. Use the first 1–3 seconds to identify the target hoop; allow manual target selection if multiple hoops are visible.
2. Detect basketballs and hoops together on every frame with the basketball-specific model. Associate hoop detections with the previous target using spatial proximity, overlap, and confidence.
3. Optionally smooth the associated boxes over the latest 3–5 valid frames to reduce detector jitter. Avoid smoothing across large camera shifts.
4. For brief detection gaps, reuse the last valid hoop box (mark it as `fallback`); after the gap limit, output `null` until the target is reacquired.

Save the raw detection and the selected hoop box per frame. Record whether the box includes the rim, net, or both. Use the current hoop box for shot attempt detection and Stage 2. When the hoop is missing, omit hoop-dependent evidence rather than inventing its location. Dynamic hoop detection compensates for small image shifts but does not itself correct the court homography. Stage 2 should check camera stability and recalibrate if necessary.

### 4.3 Single-Ball Association and Tracking

The input contains only one physical basketball and one shooter. Multiple candidate boxes can still occur because the three detection passes may detect the same ball, produce partial boxes, or return false positives. Use lightweight single-object association rather than multi-ball identity tracking or background-ball filtering.

Select the shooter from the retained person candidates using confidence and, when needed, consistency with the previous shooter box. Record `null` if no plausible person detection is available.

Combine basketball candidates from Basketball YOLOv8 full-frame detection, YOLO11m full-frame detection, and YOLO11m ROI detection. Consolidate duplicate boxes using spatial overlap and center proximity while preserving source information. Keep spatially distinct candidates separate until association; confidence scores from different models are not directly comparable.

Initialize or reacquire the ball using plausible candidates near the shooter, supported by temporal consistency. Once initialized, associate candidates with the previous or predicted ball center using a displacement gate that accounts for elapsed time. Do not require the ball to remain near the shooter during flight or impose a minimum image-area rule to distinguish foreground and background balls. If no candidate is plausible, report a missing observation rather than forcing a selection.

```mermaid
flowchart TD
    A[YOLOv8 full-frame ball candidates] --> M[Combine and consolidate duplicate candidates]
    A2[YOLO11m full-frame ball candidates] --> M
    A3[YOLO11m ROI ball candidates] --> M
    M --> E{Existing ball track?}
    E -->|No| F[Find plausible candidate near shooter]
    E -->|Yes| G[Find plausible match to previous or predicted position]
    F --> B{Plausible candidate found?}
    G --> B
    B -->|Yes| H[Update track with observed ball bbox]
    B -->|No| I[Missing observation]
    I --> J[Retain track for short gaps; reset after prolonged loss]
```

Retain tracking state for short gaps to support reassociation. After prolonged loss, reset the track and reacquire near the shooter. Optionally interpolate short gaps bounded by reliable observations and label interpolated positions separately from actual detections. Keep missing observations as `null` unless an explicitly labeled estimate is available. A stationary ball held by the shooter is valid. No fixed background-ball coordinates or OR-based background-ball filtering are required.

### 4.4 Shot Attempt Detection

Use a rule-based finite state machine (FSM) over consecutive frames:

- **Possession:** the ball is near the shooter bounding box.
- **Upward motion:** the ball's image y-coordinate decreases consistently over several frames.
- **Release:** the ball separates from the shooter and remains separated briefly.
- **Hoop direction:** motion toward the hoop supports the detection but is not mandatory (airballs must also count).

```mermaid
stateDiagram-v2
    [*] --> Searching
    Searching --> Possession: Ball near shooter
    Possession --> Candidate: Sustained upward motion
    Candidate --> Possession: No release / dribble
    Candidate --> ShotConfirmed: Upward release confirmed
    ShotConfirmed --> InFlight: Record shot ID and release frame
    InFlight --> Searching: Flight ends or timeout
    InFlight --> Possession: Possession regained after flight
```

Use a short motion window and require sustained motion rather than a single-frame change. The FSM prevents duplicate counts from rebounds and records attempts independently of their outcomes. Reject expired or unsupported candidates; do not require contact with the hoop.

### 4.5 Shot Clip Extraction and Shot Frame Estimation

**Clip:** Extract the original full-frame footage, without ROI cropping. Start 1 second before the estimated release and end 3 seconds after it. Clamp to video bounds; extend or trim as needed to cover the complete flight without confusing adjacent attempts.

**Shot frame:** Estimate the last grounded position before takeoff, following OmniScorer's definition. Start with a frame 0.2 seconds before release, then improve by checking when the shooter box's bottom begins moving upward. This is an approximation, not an exact takeoff detector.

```text
                   Shot frame      Release                  Outcome region
                        |             |                            |
Time  ------------------+-------------+----------------------------+------->
        |<--- 1 second before ------->|<--------- 3 seconds after ------->|
        |<------------------------ Shot clip ---------------------------->|
```

Use the shooter bounding box's bottom center as the estimated ground position:

```text
 (x1, y1) +-------------+
          |             |
          |   Shooter   |
          |             |
          +------*------+  (x2, y2)
                 |
                 +-- ((x1 + x2) / 2, y2)
```

Stage 2 projects this image point onto the court using its homography. If the feet are occluded or the shooter box is missing, mark the position as unreliable rather than assuming it is correct.

## 5. Output Interface

Stage 1 exports the following artifacts for each session and shot. The storage layout is not fixed.

| Artifact | Scope | Purpose |
|---|---|---|
| `metadata.json` | Session | Video metadata and reference hoop box |
| `reference_frame.jpg` | Session | Clean frame for court calibration |
| `frame_detections.json` | Session | Cached raw detections |
| `annotated_video.mp4` | Session (optional) | Visualization of bounding boxes and shot events |
| `clip.mp4` | Shot | Original shot clip |
| `shot_frame.jpg` | Shot | Estimated pre-takeoff frame |
| `detections.json` | Shot | Shot metadata and frame-level bounding boxes |

**Session metadata (`metadata.json`):**

```json
{
  "source_video": "session_01.mp4",
  "fps": 30,
  "width": 1920,
  "height": 1080,
  "total_frames": 9540,
  "total_shots": 42,
  "reference_hoop_bbox": [897, 356, 960, 419],
  "bbox_format": "xyxy",
  "coordinate_system": "original_image_pixels"
}
```

**Raw frame detection cache (`frame_detections.json`):**

Store video metadata, the processed time interval, detection configuration, and a `frames` array. Each frame record follows this structure:

```json
{
  "frame_id": 120,
  "timestamp": 4.0,
  "persons": [
    {"class": "person", "bbox": [720, 450, 820, 850], "confidence": 0.96, "source": "YOLO11m"}
  ],
  "primary_balls": [
    {"class": "primary_ball", "bbox": [800, 350, 830, 380], "confidence": 0.85, "source": "Basketball YOLOv8"}
  ],
  "fallback_balls": [],
  "hoops": [
    {"class": "hoop", "bbox": [897, 356, 960, 419], "confidence": 0.92, "source": "Basketball YOLOv8"}
  ],
  "roi_balls": [
    {"class": "roi_ball", "bbox": [801, 351, 831, 381], "confidence": 0.81, "source": "YOLO11m ROI"}
  ]
}
```

The cache retains unassociated candidates. The shot-level output below instead contains the selected shooter, tracked basketball, and target hoop for each frame.

**Shot metadata (`detections.json`):**

```json
{
  "shot_id": 1,
  "clip_start_frame": 90,
  "clip_end_frame": 210,
  "release_frame": 120,
  "shot_frame": 114,
  "shooter_bbox": [720, 450, 820, 850],
  "shooter_position": [770, 850],
  "frames": [
    {
      "global_frame_id": 120,
      "clip_frame_id": 30,
      "timestamp": 4.0,
      "shooter": {"bbox": [720, 450, 820, 850], "confidence": 0.96},
      "basketball": {
        "bbox": [800, 350, 830, 380],
        "confidence": 0.85,
        "interpolated": false
      },
      "hoop": {
        "bbox": [897, 356, 960, 419],
        "confidence": 0.92,
        "source": "detected"
      }
    }
  ]
}
```

All values are illustrative, not measured results. Frame indices are zero-based and clip boundaries are inclusive. For variable-frame-rate video, use decoded timestamps to select boundaries and maintain source-frame mappings. In actual output, include every clip frame; missing detections are `null`. Do not include Make/Miss labels. Store the reference hoop box once per session for initialization only. Each frame includes its own hoop box with `source` equal to `detected`, `smoothed`, or `fallback`; use `null` if unavailable. Use `null` confidence for a fallback or smoothed estimate rather than inventing a detector score. Raw detector scores remain in the detection cache.

## References

- Cheng et al., [OmniScorer: Real-Time Shot Spot Analysis for Court View Basketball Videos](https://doi.org/10.1145/3595916.3626349), ACM Multimedia Asia 2023, Figure 1 and Section 2.
- CSCI 5561 — Basketball Shot Tracker Project Proposal.
