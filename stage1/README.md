# Basketball Shot Tracker — Stage 1 Pipeline

**CSCI 5561 Final Project**  
Object Detection, Object Tracking, Shot Identification, and Shot Frame Estimation

## 1. Goal and Scope

Adapt OmniScorer's Stage 1 to continuous, fixed-camera basketball practice videos containing one shooter, one active basketball, and one target hoop. Stage 1 identifies shot attempts and prepares original video clips and representative pre-takeoff frames for Stage 2. Input segments are manually selected, with no internal cuts or additional active players or balls. Minor camera vibration and other visible hoops may be present. The shooter and ball may temporarily leave the field of view; uninterrupted tracking is not required.

**Stage 2 handles:** Make/Miss classification, court calibration, homography, and 2D shot localization. Stage 1 is recall-oriented: retain plausible attempts, including airballs, rather than require hoop contact or a confirmed outcome.

Phases 1–4 cover video processing, object detection, tracking, and shot candidate detection. Phase 5 (clip extraction, pre-takeoff estimation, and final export) is planned. Development results and validation limitations are described in the corresponding pipeline sections.

## 2. Overall Pipeline

```mermaid
flowchart TD
    A[Continuous single-shooter video] --> B[Phase 1: Timestamp-preserving decoding]
    B --> C[Phase 2: Full-frame and ROI object detection]
    C --> D[Raw detection cache]
    D --> E[Phase 3: Shooter selection, hoop smoothing, ball association]
    E --> F[Tracked detection cache]
    F --> G[Phase 4: Ball-to-hoop geometry events]
    B --> H[Phase 4: Full-frame MViTv2-S action recognition]
    F -->|Frame timing| H
    H --> I[Action fragments and temporal grouping]
    G --> I
    G --> J[Geometry-anchored candidate fusion]
    I --> J
    J --> K[Soft geometry verification]
    F --> K
    K --> L[Shot candidates and source-frame metadata]
    L --> M[Phase 5: Clip extraction and pre-takeoff estimation - planned]
    B --> M
    F --> M
    M --> X[Stage 1 manifest, clips, frames, metadata - proposed]
    X --> N[Stage 2: Make/Miss and court mapping]
    N --> O[2D shot chart]
```

| Phase | Module | Responsibility | Status |
|---|---|---|---|
| 1 | `video_processor.py` | Decode original frames and preserve timing | Implemented |
| 2 | `object_detector.py` | Detect shooter, ball, and hoop candidates | Implemented |
| 3 | `object_tracker.py` | Resolve duplicate detections and associate observations | Implemented |
| 4 | `action_recognizer.py` | Score video windows using a pretrained action model | Implemented |
| 4 | `shot_detector.py` | Generate, group, fuse, and annotate shot candidates | Implemented |
| 5 | Not yet implemented | Extract original clips, estimate representative frames, export handoff | Planned |

## 3. Pretrained Models

| Model | Weights | Purpose |
|---|---|---|
| [YOLO11m](https://docs.ultralytics.com/models/yolo11/) | `yolo11m.pt` | COCO `person` (0) and `sports ball` (32) |
| [Basketball-specific YOLOv8](https://github.com/avishah3/AI-Basketball-Shot-Detection-Tracker) | `best.pt`, renamed `basketball_yolov8.pt` | Basketball (0) and hoop (1) |
| [MViTv2-S](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.video.mvit_v2_s.html) | Torchvision `MViT_V2_S_Weights.KINETICS400_V1` | Window-level `shooting basketball` score |

All three models use pretrained weights without fine-tuning. YOLO11m weights are shared across full-frame and ROI passes. The action model operates independently of object bounding boxes. Pose estimation, full trajectory reconstruction, and multi-object identity tracking are not required.

The detector sets `ULTRALYTICS_SAFE_LOAD=1` and `TORCH_FORCE_WEIGHTS_ONLY_LOAD=1` before importing Ultralytics. Restricted loading does not establish third-party checkpoint trustworthiness or redistribution permission.

## 4. Pipeline Details

### 4.1 Phase 1 — Video Processing

`VideoProcessor` uses PyAV to decode frames into BGR arrays, retaining zero-based source frame IDs and timestamps relative to the first source frame. Processing intervals are start-inclusive and end-exclusive. Actual elapsed time, rather than frame index divided by nominal FPS, drives tracking and action sampling.

No frame skipping or resampling is applied to the detection and tracking pipeline. Phase 4 separately samples frames for action recognition. The original image resolution and source coordinates remain available for downstream extraction. The current Phase 4 modules require a complete, ordered tracking timeline starting at time zero and a video long enough to provide distinct sampled frames.

### 4.2 Phase 2 — Object Detection

`ObjectDetector` runs two full-frame passes and a conditional person-centered ROI pass on each frame.

| Pass | Inference size (`imgsz`) | Retained classes and minimum confidence |
|---|---:|---|
| Full-frame YOLO11m | 640 | Person: 0.50; ball: 0.15 |
| Full-frame basketball YOLOv8 | 1920 | Ball: 0.15; hoop: 0.50 |
| ROI YOLO11m | 640 | Ball: 0.15 |

The basketball model supplies primary ball and hoop detections; YOLO11m supplies person and complementary ball detections. Higher basketball-model resolution preserves small object details. Lower ball confidence retains candidates for temporal association rather than rejecting difficult observations too early. Both full-frame passes run at inference confidence 0.15 before class-specific filtering.

For the highest-confidence person box `(x1, y1, x2, y2)`, define `h = y2 - y1` and `cx = (x1 + x2) / 2`. The ROI is:

```text
left   = max(0, int(cx - h))
right  = min(W, int(cx + h))
top    = max(0, int(y1 - 0.65 * h))
bottom = min(H, int(y2 + 0.10 * h))
```

The height-scaled crop covers space beside and above the shooter, increasing the effective scale of the ball. Run the ROI pass whenever a valid crop is available, regardless of full-frame results. Add the crop origin to each detected box to restore full-frame coordinates. If no person is detected, skip only the ROI pass.

**Selection evidence:** Adding ROI inference increased frames with at least one ball candidate from 2,143 to 2,578 on `session_01` (60.6% to 72.9%) and from 1,003 to 1,176 on `session_01-2` (59.4% to 69.7%). These are candidate availability rates, not verified detection accuracy.

The raw cache preserves every filtered candidate with its class, confidence, bounding box, and source. Separate lists retain person, primary ball, fallback ball, hoop, and ROI ball detections.

### 4.3 Phase 3 — Object Tracking

#### Shooter and hoop localization

Select the highest-confidence person independently per frame under the single-shooter assumption. Missing person observations remain `null`.

Redetect the hoop in each frame. Initialize or reacquire using the highest-confidence candidate; otherwise associate the nearest candidate within 60 pixels of the previous smoothed center. Apply a coordinate-wise rolling median over accepted boxes in the trailing `5/30`-second window. If no candidate is accepted, reuse the last smoothed box for at most `5/30` seconds, then reset. The hoop may be `smoothed`, `fallback`, or `missing`.

This tolerates minor detector jitter without assuming a fixed hoop box. It does not compensate for camera motion or guarantee correct target-hoop selection when several hoops are visible.

#### Scale-aware ball candidate merging

For boxes A and B, let `sA` and `sB` be the square roots of their areas, and `cA` and `cB` their centers. Define normalized distance `dn = ||cA - cB|| / ((sA + sB)/2)` and size similarity `rs = min(sA,sB)/max(sA,sB)`.

Merge duplicate candidates when IoU ≥ 0.50, or when `dn ≤ 0.40` and `rs ≥ 0.60`. Use greedy complete-link grouping: a new box must match every member of a cluster. Represent each cluster by its coordinate-wise median box and preserve the contributing detection sources and distinct `source_count`. This avoids chaining unrelated boxes or treating confidence scores from different models as calibrated weights.

#### Time-based source-first Kalman association

Normalize ball centers by the image diagonal. Track the state `[px, py, vx, vy]` using a constant-velocity Kalman filter with actual elapsed time `dt` and continuous white-acceleration process noise:

$$
F=\begin{bmatrix}I_2&dt I_2\\0&I_2\end{bmatrix},\qquad
Q=\sigma_a^2\begin{bmatrix}dt^3 I_2/3&dt^2 I_2/2\\dt^2 I_2/2&dt I_2\end{bmatrix}.
$$

Gate candidates using squared Mahalanobis distance $d_M^2=e^T S^{-1}e$, where $e=z-H\hat{x}$, $S=H\hat{P}H^T+R$, $H=[I_2\;0]$, and $R=\sigma_z^2I_2$. This accounts for prediction and measurement uncertainty instead of using a fixed displacement limit. Among gated candidates, prioritize the highest distinct source count, then the lowest Mahalanobis distance. On initialization or reacquisition, prioritize source count, breaking ties by proximity to the shooter when available. Initialize velocity to zero and use the Joseph covariance update.

| Parameter | Value |
|---|---:|
| Hoop association gate | 60 px |
| Hoop smoothing / fallback duration | 5/30 s each |
| Ball duplicate IoU | 0.50 |
| Normalized duplicate center distance | 0.40 |
| Minimum duplicate size similarity | 0.60 |
| Measurement standard deviation | 0.003 |
| Acceleration-noise parameter | 1.0 |
| Initial velocity standard deviation | 0.8 |
| Squared Mahalanobis gate | 11.83 |
| Ball missing-observation timeout | 10/30 s |

The exported ball box is the selected merged observation, not a Kalman-generated box. Missing or rejected observations have `bbox: null`; predictions are diagnostic only. Reset after the timeout and allow reacquisition. Shared YOLO11m weights mean source agreement is not statistically independent evidence.

**Selection evidence:** On the same 3,537-frame `session_01` detection cache, source-only association retained 2,578 frames, fixed 60/100-pixel gates retained 2,545/2,561, the selected Kalman method retained 2,511, and ByteTrack retained 1,652. Kalman association was selected for its time-dependent motion and uncertainty gating rather than maximum coverage alone. The second video retained 1,169/1,688 ball observations with the same Kalman configuration. These comparisons measure observation retention, not identity or localization accuracy; no frame-level tracking ground truth was used.

### 4.4 Phase 4 — Hybrid Shot Attempt Detection

The geometry branch supplies temporal anchors; the action branch independently detects shooting motions and can recover attempts missed by geometry. Neither branch is required to confirm the other. Candidate fusion is therefore recall-oriented rather than an AND filter.

#### Geometry branch

For accepted ball observations and available tracked hoop boxes, compute the image-diagonal-normalized center distance:

$$
d_t=\frac{\lVert b_t-h_t\rVert_2}{\sqrt{W^2+H^2}}.
$$

Collect observations with `d_t ≤ 0.030`. Group successive near-hoop observations when their timestamps differ by at most 0.75 s; gaps may include missing or non-near observations. Select the minimum-distance frame as the event anchor. Each initial geometry clip spans 3 s before to 2 s after the anchor, clamped to video bounds. The anchor is the closest observed ball-to-hoop time, not a release or takeoff estimate. Near-hoop evidence alone cannot distinguish makes from misses or all non-shot motions.

#### Action recognition branch

`ActionRecognizer` runs MViTv2-S on 2-second sliding windows with a 0.25-second stride. Sample 16 distinct source frames at the first timestamps at or after the midpoint of each equal temporal bin. Append an end-aligned final window if needed, using the final decoded timestamp. Sequential decoding reuses frames across overlapping windows.

Convert sampled frames to RGB and resize the full frame to fit a **160 × 288 (H × W)** tensor using aspect-preserving, antialiased bilinear resizing and minimal RGB128 padding. For 1920 × 1080 footage, the resized image occupies 160 × 284 pixels with two padding columns per side. Apply the official weight normalization. No person-centered crop or center crop is used. The modified forward path obtains the actual temporal/spatial patch grid from the original convolutional embedding and uses the model's relative positional interpolation, retaining all pretrained parameters and Transformer blocks.

Use the softmax score for the Kinetics-400 `shooting basketball` class. A score ≥ 0.67 marks a positive window; this score is not a calibrated shot probability. Default inference is FP32, batch size 1, and exhaustive over all windows. The batch size is configurable.

#### Temporal grouping and candidate fusion

1. Merge consecutive positive windows into action fragments. Below-threshold or unavailable scores separate fragments. Preserve full window support and the highest-scoring window center.
2. Merge adjacent fragments only when the gap between their positive window centers is ≤ 0.75 s, all intermediate scores are available, combined support is ≤ 6 s, and combined support expanded by ±0.5 s contains at most one geometry anchor. The 6-second limit applies to fragment merging, not final clip length.
3. Initialize one candidate per geometry event. Expand each grouped action event's support by ±0.5 s, clamped to video bounds. Associate it with a geometry event only if exactly one anchor lies within its support ±0.5 s.
4. For an unambiguous match, take the union of clip boundaries, retain the geometry anchor as the representative event time, and label the candidate `both`. Otherwise retain the action candidate independently as `action_only` (including ambiguous matches). Unmatched geometry events remain `geometry_only`. Preserve all original event IDs and sort candidates chronologically.

#### Geometry-aware verification

Attach diagnostic evidence without hard rejection. Measure ball-center distance to the person rectangle, normalized by person height (zero inside the box). Record near-person observations (≤ 0.10), separation (≥ 0.15), sustained separation (≥ 0.20 s), observation coverage (≥ 90%), and longest missing interval (≤ 0.15 s for sufficient evidence). Summarize ball-to-hoop distance, approach/departure magnitude, and shared near-hoop observations. Statuses are `geometry_anchored`, `possible_duplicate`, `separation_supported`, `insufficient_evidence`, and `weak_separation`; every candidate remains eligible for downstream processing.

| Parameter | Default |
|---|---:|
| Model input (H × W), frames | 160 × 288, 16 |
| Window duration / stride | 2.0 / 0.25 s |
| Shooting score threshold | 0.67 |
| Batch size | 1 |
| Normalized ball-to-hoop threshold | 0.030 |
| Geometry / action grouping gaps | 0.75 / 0.75 s |
| Maximum merged action support | 6.0 s |
| Association margin / action padding | 0.50 / 0.50 s |
| Geometry pre-/post-padding | 3.0 / 2.0 s |
| Selective inference / guard | Disabled / 0.75 s |
| Normalized near-person / separation thresholds | 0.10 / 0.15 |
| Minimum sustained separation | 0.20 s |
| Sufficient observation coverage / max missing run | 0.90 / 0.15 s |
| Hard rejection | Disabled |

#### Design selection and validation

The following representative comparisons use `session_01` (117.98 s, 14 annotated attempts). Strict recall matches event times to annotation intervals without tolerance; the robustness column reports the worst recall with ±0.5 s tolerance over 20 trials removing 75% of valid geometry observations. Full coverage requires one candidate to contain the entire annotation interval. Thresholds are development operating points (0.67 held fixed for the MViTv2-S input comparison); hybrid FP and worst robustness recall use ±0.5 s tolerance. All rows use geometry-anchored fusion except the action-only recall column.

| Action configuration | Threshold | Action-only strict recall | Hybrid FP | Worst robustness recall |
|---|---:|---:|---:|---:|
| VideoMAE Base, ROI | 0.52 | 78.6% | 5 | 100% |
| VideoMAE + R(2+1)D, OR | 0.73 | 85.7% | 5 | 100% |
| MViTv2-B, ROI | 0.41 | 92.9% | 8 | 85.7% |
| NCKU v2, window-pooled YOLO | 0.13 | 50.0% | 1 | 85.7% |
| MViTv2-S, ROI | 0.67 | 100% | 1 | 100% |
| MViTv2-S, rectangular 126 × 224 | 0.67 | 71.4% | 3 | 85.7% |
| **MViTv2-S, rectangular 160 × 288** | **0.67** | **100%** | **0** | **100%** |
| MViTv2-S, rectangular 224 × 398 | 0.67 | 100% | 1 | 100% |

Other evaluated alternatives include X-CLIP, Swin3D-T, VideoMAE Large, basketball-specific YOLO action detectors, center crop, letterbox, stretch, multi-crop, and lower spatial/temporal resolutions. Native frame-level YOLO grouping recovered all annotated events within tolerance but generated more extra candidates. The selected rectangular input removes dependency on person detections while retaining the full view and using fewer pixels than 224 × 224. Its model inference time was about 285 s versus 298 s for ROI and 624 s for 224 × 398, under the recorded development benchmark. MViTv2-B was evaluated with a converted checkpoint and 32 frames; numerical equivalence to the original SlowFast implementation was not independently established.

Geometry-only also found all 14 normal attempts, but its worst recall under 75% observation removal was 64.3%. The selected action-only configuration found all 14 with no FP, covering 13/14 full annotation intervals; fusion increased full coverage to 14/14. The fresh module integration run produced 465 windows, 25 action fragments, 14 grouped action events and 14 final candidates (all `both`): **14 TP, 0 FP, 0 FN, 100% strict precision/recall and full coverage**, totaling 84.73 s of candidate footage. Cache replay and fresh MPS inference agreed on all candidate structures and threshold decisions (maximum shooting-score difference $6.56\times10^{-7}$). The fresh batch-size-1 run took 304.22 s for the action timeline. These are candidate intervals, not extracted clips.

Batch size 4 improved measured throughput by only about 4% over batch size 1; batch size 1 is the portable default to reduce memory requirements. Optional selective inference skips windows contained in one geometry clip with a 0.75 s boundary guard. It skipped 79/465 windows without new measured regressions over 76 simulated geometry scenarios, but changed some candidate boundaries. It remains disabled by default to protect nearby or unsupported shots.

These are development-set comparisons and simulated observation failures, not independent generalization results or real airball validation. Cross-viewpoint shot-level validation on `session_01-2` remains pending.

### 4.5 Phase 5 — Shot Clip Extraction and Shot Frame Estimation (Planned)

Extract original full-frame footage using Phase 4 candidate boundaries, preserving source frame IDs and timestamps. Review clip separation and retain the complete attempt through its outcome; Stage 2 handles Make/Miss. Candidate peaks are event anchors, not release times.

Following OmniScorer, estimate the shooter's last grounded position before takeoff using observed person/ball geometry around the shot. A possible approach is to inspect the person box bottom edge shortly before release; the estimation rule still requires validation. Use the representative person box bottom center `((x1+x2)/2, y2)` as an approximate court-contact point, with reliability information for missing, clipped, or occluded observations. Export a session reference frame for court calibration and preserve clip-local/source frame mappings. Release and frame selection parameters are not yet finalized. The proposed Stage 2 handoff is specified in Section 5.3.

## 5. Output Interface

### 5.1 Shared Conventions

- All `frame_id` values identify zero-based decoded **source-video** frames. All `timestamp` and time-boundary values are in seconds relative to the first source frame, not wall-clock time or nominal FPS.
- Bounding boxes are `[x1, y1, x2, y2]` in original-image pixel coordinates (origin at top left, x rightward, y downward). ROI and action-model input coordinates are not exported as source coordinates.
- Video `metadata` contains `source_video`, `width`, `height`, `fps`, `total_frames`, `duration_seconds`, and `codec`. FPS, frame count, or duration may be `null` when unavailable from the container; the reported frame count is not itself a verified decode count.
- Use JSON `null` for missing values, never a zero box or a fabricated observation. IDs for windows, geometry events, action events, and final candidates start at 1 and are local to their respective lists within a run.

### 5.2 Phase 1–4 Outputs

The following interfaces reflect the current modules and actual test outputs. File names are the conventions used by the integration tests; the modules also return the corresponding Python dictionaries.

| Phase / API | Output | Top-level fields |
|---|---|---|
| 1 — `VideoProcessor.get_metadata()` | Video metadata dictionary | Shared metadata fields above |
| 1 — `VideoProcessor.frames()` | Iterator of frame dictionaries (in memory, not JSON) | `frame_id`, `timestamp`, `image` (H × W × 3 BGR uint8 array) |
| 2 — `ObjectDetector.process_video()` | `raw_detections.json` | `metadata`, `start_time`, `end_time`, `configuration`, `frames` |
| 3 — `ObjectTracker.process_detections()` | `tracked_detections.json` | `metadata`, `start_time`, `end_time`, `detection_configuration`, `configuration`, `frames` |
| 4 — `ActionRecognizer.process_video()` | `action_timeline.json` | `metadata`, `configuration`, `summary`, `windows` |
| 4 — `ShotDetector.process_detections()` | `shot_candidates.json` | `metadata`, `configuration`, `action_configuration`, `summary`, `geometry_events`, `action_events`, `grouped_action_events`, `candidates` |

Phase 1 yields original-resolution images as needed; the JSON caches contain metadata and observations, not pixel arrays. Phase 2–3 processing intervals are start-inclusive and end-exclusive; a null `end_time` means processing to the end of the source video.

**Phase 2 — raw frame record**

Each `frames[]` record contains `frame_id`, `timestamp`, and five detection lists: `persons`, `primary_balls`, `fallback_balls`, `hoops`, and `roi_balls`. Each list contains zero or more objects of the following shape; an empty list means no retained detection.

```json
{"class": "roi_ball", "confidence": 0.70, "bbox": [175.0, 513.3, 202.8, 543.7], "source": "YOLO11m ROI"}
```

**Phase 3 — tracked frame record**

Each `frames[]` record contains `frame_id`, `timestamp`, and the following selected observations:

| Field | Structure / meaning |
|---|---|
| `person` | Phase 2 detection object or `null` |
| `hoop` | `bbox`, `raw_bbox`, `confidence`, `status` (`smoothed`, `fallback`, `missing`) |
| `ball` | `frame_id`, `timestamp`, `bbox`, `status` (`initialized`, `tracked`, `missing`, `rejected`), `sources`, `source_count`, `predicted_center`, `association_error`, `mahalanobis_sq` |

`hoop` and `ball` remain objects even when their `bbox` is null. Hoop fallback can supply a box but has null `raw_bbox` and `confidence`. Ball `bbox` is an accepted observation only; `predicted_center` is diagnostic and must not replace it. Ball source count is not a fused confidence. The hoop and ball boxes in Phase 3 are the preferred observations for downstream geometry.

**Phase 4 — action timeline**

Each `windows[]` record contains `window_id`, `start_time`, `end_time`, `center_time`, `frame_ids` (16 sampled source IDs), `timestamps` (corresponding 16 source times), `status`, and `MViTv2-S`. The model prediction contains `shooting_score`, `shooting_rank`, `top_predictions` (up to five `{class_id, label, score}` objects), and `inference_time` in seconds. `status` is `available` for scored windows or `skipped` for explicitly skipped ones; skipped windows have `MViTv2-S: null`. Window scores are not per-frame predictions. `summary` contains `total_windows`, `inferred_windows`, `skipped_windows`, and `runtime_seconds`; `configuration` records the model, dimensions, sampling, batch size, device, and selective inference settings.

**Phase 4 — shot candidate cache**

| List | Record fields |
|---|---|
| `geometry_events` | `event_id`, `source`, `first_near_hoop_time`, `last_near_hoop_time`, `closest_frame_id`, `closest_timestamp`, `minimum_distance`, `peak_time`, `num_observations` |
| `action_events` | `event_id`, `first_positive_time`, `last_positive_time`, `peak_time`, `peak_score`, `support_start_time`, `support_end_time`, `num_windows` |
| `grouped_action_events` | Same action event fields, plus `original_action_ids` referencing the original fragments |
| `candidates` | `event_id`, `source`, `peak_time`, `clip_start_time`, `clip_end_time`, `clip_duration`, `geometry_event_id`, `closest_timestamp`, `closest_frame_id`, `minimum_distance`, `action_event_ids`, `original_action_event_ids`, `action_peak_times`, `action_peak_score`, `association_options`, `verification` |

`source` is `both`, `geometry_only`, or `action_only`. Geometry references and distances are null when unavailable; action lists are empty and action score is null for geometry-only candidates. `action_event_ids` refer to grouped action events; `original_action_event_ids` refer to fragments. The `verification` object contains `status`, `person_geometry`, `hoop_geometry`, `shared_geometry_events`, `sustained_separation`, `sufficient_observations`, and `keep` (currently always true). The verification subobjects contain observation counts, coverage, distance/separation statistics and longest runs or closest-frame metadata; `shared_geometry_events` entries contain `geometry_event_id`, `closest_timestamp`, and `shared_observations`. `peak_time` denotes an event anchor, **not** release time. Candidate intervals may overlap. Stage 1 retains plausible attempts; Stage 2 may reject false positives or mark uncertain outcomes.

For example, the first candidate from the fresh `session_01` run has the following fields (excerpt, numeric values rounded for readability):

```json
{
  "event_id": 1,
  "source": "both",
  "peak_time": 1.7017,
  "clip_start_time": 0.0,
  "clip_end_time": 4.75,
  "clip_duration": 4.75,
  "geometry_event_id": 1,
  "closest_frame_id": 51,
  "action_event_ids": [1],
  "original_action_event_ids": [1, 2, 3]
}
```

`summary.json` and annotated videos are diagnostic integration-test artifacts, not required Stage 2 inputs. Evaluation annotations and outcome labels are not part of the production Stage 1 interface.

### 5.3 Final Stage 1 → Stage 2 Handoff (Proposed)

The proposed contract below is intended for parallel Stage 2 development. Treat it as the target interface for a Stage 2 loader, with schema version 1.0 reserved for the planned format. It specifies the planned interface, not files already produced by the current pipeline. Phase 5 will extract clips and estimate shot frames; the exact estimation algorithm is still open. Keep the existing Phase 1–4 caches as intermediate artifacts.

```text
<session_output>/
├── stage1_manifest.json        # Stage 2 entry point
├── reference_frame.png        # Original-resolution court calibration image
└── shots/
    └── shot_001/
        ├── clip.mp4            # Original full-frame shot candidate footage
        ├── shot_frame.png      # Representative pre-takeoff frame, if available
        └── frames.json         # Clip-to-source mapping and tracked observations
```

**Session manifest — illustrative JSON (not a measured output):**

```json
{
  "schema_version": "1.0",
  "session_id": "session_demo",
  "metadata": {"source_video": "session_demo.mp4", "width": 1920, "height": 1080, "fps": 30.0, "total_frames": 900, "duration_seconds": 30.0, "codec": "h264"},
  "reference_frame": {"path": "reference_frame.png", "source_frame_id": 0, "timestamp": 0.0},
  "shots": [
    {
      "shot_id": 1,
      "candidate_id": 1,
      "source": "both",
      "peak_time": 12.0,
      "verification_status": "geometry_anchored",
      "clip_path": "shots/shot_001/clip.mp4",
      "clip_start_time": 9.0,
      "clip_end_time": 14.0,
      "clip_frame_count": 150,
      "frames_path": "shots/shot_001/frames.json",
      "release": {"source_frame_id": 312, "timestamp": 10.4},
      "shot_frame": {
        "path": "shots/shot_001/shot_frame.png",
        "source_frame_id": 306,
        "timestamp": 10.2,
        "person_bbox": [720.0, 450.0, 820.0, 850.0],
        "ground_contact_point": [770.0, 850.0],
        "reliability": "reliable"
      }
    }
  ]
}
```

**Per-clip frame sidecar (`frames.json`) — schema:**

Top-level fields: `shot_id` (matching the manifest), `frames` (one record per decoded clip frame, in clip order). Each record contains `clip_frame_id`, `clip_timestamp`, `source_frame_id`, `source_timestamp`, `person`, `hoop`, and `ball`. The last three fields reuse the Phase 3 tracked observation structures without changing source coordinates; any `ball.frame_id` and `ball.timestamp` remain source-relative. For example, the representative frame in the illustrative manifest corresponds to `clip_frame_id: 36`, `clip_timestamp: 1.2`, `source_frame_id: 306`, and `source_timestamp: 10.2`.

**Contract for Stage 2 consumers:**

| Field / convention | Expected behavior |
|---|---|
| `schema_version` | String identifying the proposed manifest schema. Update if incompatible changes are required. |
| `session_id`, `shot_id`, `candidate_id` | String session identifier, session-local positive integer shot ID, and original Phase 4 `event_id`, respectively; one record per exported candidate initially. These are identifiers, not verified shot counts. |
| Paths | Relative to the directory containing `stage1_manifest.json`, including paths inside `shot_frame`. No machine-specific absolute paths. |
| `reference_frame` | Original-resolution image and source frame identity for session-level court calibration. May be null if unavailable. |
| `clip_start_time`, `clip_end_time` | Source-time bounds, start-inclusive/end-exclusive, clamped to source video. Final exported bounds may be adjusted during Phase 5. |
| Frame mapping | `clip_frame_id` starts at 0; `clip_timestamp` is relative to the first decoded clip frame. Source IDs/timestamps remain unchanged. `clip_frame_count` must equal the number of sidecar records and decoded clip frames. Export at original resolution, without overlays, spatial crop, or intentional frame resampling; use the sidecar rather than nominal FPS to align frames. |
| `release` | Estimated source frame ID/time or `null`; never substitute `peak_time` for a missing estimate. |
| `shot_frame` | Representative pre-takeoff frame record or `null` if unavailable. Its source frame must belong to the exported clip. `person_bbox` and `ground_contact_point` may be null. If `shot_frame` is null, no image path is required and `shot_frame.png` may be absent. Reliability is `reliable` or `uncertain` when a frame is available; `reliable` indicates a heuristic estimate, not verified ground truth. |
| `ground_contact_point` | Approximate original-image `[x, y]` point (person-box bottom center) for Stage 2 homography. Treat uncertain or missing points accordingly; no court-coordinate conversion in Stage 1. |
| Candidate validity | Preserve all exported candidates, including possible duplicates and action-only candidates. Stage 2 may classify `make`, `miss`, `not_a_shot`, or `uncertain`; no outcome label is supplied by Stage 1. |

Stage 2 can use the manifest and clip sidecars for outcome analysis and the reference/shot frames and ground-contact point for court localization. The final output of Stage 2 is the shot chart; it need not consume raw detector caches for normal processing. The proposed handoff and extraction conventions must be validated against actual Phase 5 exports before being treated as a finalized API.

## References

- Cheng et al., [OmniScorer: Real-Time Shot Spot Analysis for Court View Basketball Videos](https://doi.org/10.1145/3595916.3626349), ACM Multimedia Asia 2023.
- Li et al., [MViTv2: Improved Multiscale Vision Transformers for Classification and Detection](https://arxiv.org/abs/2112.01526), CVPR 2022.
- CSCI 5561 — Basketball Shot Tracker Project Proposal.
- [Ultralytics YOLO11 documentation](https://docs.ultralytics.com/models/yolo11/).
- [AI-Basketball-Shot-Detection-Tracker](https://github.com/avishah3/AI-Basketball-Shot-Detection-Tracker), source of the basketball-specific checkpoint.
- Stage 1 experiment outputs: `stage1/test/test_phase1-3/`, `stage1/test/test_phase4_models/`, and `stage1/test/test_phase4/`.
