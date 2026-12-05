# Basketball Shot Tracker — Stage 1 Pipeline

**CSCI 5561 Final Project**  
Object Detection, Object Tracking, Shot Identification, and Shot Frame Estimation

## 1. Goal and Scope

Stage 1 adapts OmniScorer to continuous, nominally fixed-camera basketball practice footage with one shooter, one active ball, and one target hoop. It identifies shot attempts and will export original-resolution clips and representative pre-takeoff frames for Stage 2.

- **Implemented and validated:** Phases 1–4 (decoding, detection, tracking, hybrid shot detection).
- **Planned:** Phase 5 (clip extraction, shot-frame estimation, final export).
- **Stage 2:** Shot validity, Make/Miss classification, court calibration, homography, and 2D shot localization.

Inputs are manually selected continuous segments without internal cuts. Minor camera vibration, missing observations, and temporary exits from view are allowed. Stage 1 prioritizes recall and retains plausible attempts without requiring hoop contact or continuous ball tracking.

## 2. Overall Pipeline

```mermaid
flowchart TD
    A[Source video] --> B[Phase 1: Decode frames and timestamps]
    B --> C[Phase 2: Object detection]
    C --> D[Raw detection cache]
    D --> E[Phase 3: Object tracking]
    E --> F[Tracked detection cache]
    F --> G[Phase 4: Geometry events]
    B --> H[Phase 4: Full-frame MViTv2-S]
    F -->|Frame timing| H
    G --> I[Temporal grouping, partitioning and fusion]
    H --> I
    I --> J[Deduplication and geometry evidence]
    F --> J
    J --> K[Shot candidate cache]
    K --> L[Phase 5: Clip and shot-frame extraction - planned]
    B --> L
    F --> L
    L --> M[Stage 2: Outcome and court mapping]
    M --> N[2D shot chart]
```

| Phase | Module | Responsibility |
|---|---|---|
| 1 | `video_processor.py` | Decode original frames and preserve timing |
| 2 | `object_detector.py` | Detect shooter, ball, and hoop candidates |
| 3 | `object_tracker.py` | Resolve duplicate detections and associate observations |
| 4 | `action_recognizer.py` | Score video windows using a pretrained action model |
| 4 | `shot_detector.py` | Generate, group, fuse, and annotate shot candidates |
| 5 | — | Extract original clips, estimate representative frames, export handoff (planned) |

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

`VideoProcessor` uses PyAV to decode original-resolution BGR frames with zero-based source frame IDs and timestamps relative to the first decoded frame. Processing intervals are start-inclusive/end-exclusive. Tracking and action sampling use actual timestamps, not nominal FPS.

The detection pipeline processes every frame without resizing, resampling, rotation or re-encoding at this stage. Supported inputs have fixed resolution and valid, non-decreasing presentation timestamps (including VFR). Phase 4 requires the complete tracking timeline starting at zero; container-reported frame counts are advisory.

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

Select the highest-confidence person per frame; missing observations remain `null`. Redetect the hoop per frame and initialize/reacquire with the highest-confidence candidate. Otherwise associate the nearest candidate within an image-diagonal-normalized center-distance gate of 0.02724 (60 px at 1920 × 1080). Smooth accepted hoop boxes with a rolling coordinate-wise median and retain the last smoothed box for short gaps (both 5/30 s). Reset after the fallback timeout. This handles minor jitter, not camera-motion compensation or arbitrary multi-hoop selection.

#### Scale-aware ball candidate merging

For boxes A and B, let `sA` and `sB` be the square roots of their areas, and `cA` and `cB` their centers. Define normalized distance `dn = ||cA - cB|| / ((sA + sB)/2)` and size similarity `rs = min(sA,sB)/max(sA,sB)`.

Merge duplicate candidates when IoU ≥ 0.50, or when `dn ≤ 0.40` and `rs ≥ 0.60`. Use greedy complete-link grouping: a new box must match every member of a cluster. Represent each cluster by its coordinate-wise median box and preserve the contributing detection sources and distinct `source_count`. This avoids chaining unrelated boxes or treating confidence scores from different models as calibrated weights.

#### Time-based source-first Kalman association

Normalize ball centers by the image diagonal and track `[px, py, vx, vy]` with a constant-velocity Kalman filter using actual elapsed time `dt` and continuous white-acceleration process noise:

$$
F=\begin{bmatrix}I_2&dt I_2\\0&I_2\end{bmatrix},\qquad
Q=\sigma_a^2\begin{bmatrix}dt^3 I_2/3&dt^2 I_2/2\\dt^2 I_2/2&dt I_2\end{bmatrix}.
$$

Gate candidates by squared Mahalanobis distance, $d_M^2=e^T S^{-1}e$, where $e=z-H\hat{x}$ and $S=H\hat{P}H^T+R$. Here $H=[I_2\;0]$ and $R=\sigma_z^2 I_2$. Among accepted candidates, maximize distinct `source_count`, then minimize Mahalanobis distance. Initialize/reacquire by source count, breaking ties by shooter proximity if available. Initialize velocity to zero; use the Joseph covariance update.

| Parameter | Value |
|---|---:|
| Hoop association gate (image-diagonal normalized) | 60 / hypot(1920, 1080) ≈ 0.02724 |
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

```mermaid
flowchart TD
    A[Three ball candidate lists] --> B[Scale-aware duplicate merging]
    B --> C{Active track within timeout?}
    C -->|Yes| D[Predict using actual elapsed time]
    D --> E[Mahalanobis gate]
    E --> F{Accepted candidate?}
    F -->|Yes| G[Rank by source count then distance]
    G --> H[Kalman measurement update]
    F -->|No| I[Null observed box; retain prediction until timeout]
    C -->|No| J{Candidates available?}
    J -->|Yes| L[Initialize by source count and shooter proximity]
    J -->|No| N[Null observed box]
    H --> K[Export selected observation]
    L --> K
```

**Selection evidence:** On the 3,537-frame `session_01` cache, source-only association retained 2,578 observations, fixed 60/100-pixel gates retained 2,545/2,561, Kalman retained 2,511, and ByteTrack retained 1,652. Kalman was selected for motion and uncertainty gating, not maximum observation count. These are retention counts, not tracking accuracy.

### 4.4 Phase 4 — Hybrid Shot Attempt Detection

The geometry branch supplies temporal anchors; the action branch independently detects shooting motions and can recover attempts missed by geometry. Neither branch is required to confirm the other. Candidate fusion is therefore recall-oriented rather than an AND filter.

#### Geometry branch

For accepted ball observations and available tracked hoop boxes, compute the image-diagonal-normalized center distance:

$$
d_t=\frac{\lVert b_t-h_t\rVert_2}{\sqrt{W^2+H^2}}.
$$

Collect observations with `d_t ≤ 0.030`. Group successive near-hoop observations when their timestamps differ by at most 0.75 s; gaps may include missing or non-near observations. Select the minimum-distance frame as the event anchor. Each initial geometry clip spans 3 s before to 2 s after the anchor, clamped to video bounds. The anchor is the closest observed ball-to-hoop time, not a release or takeoff estimate. Near-hoop evidence alone cannot distinguish makes from misses or all non-shot motions.

#### Action recognition branch

`ActionRecognizer` evaluates every available 2-second window at a 0.25-second stride, sampling 16 frames by actual timestamps. Select the first frame at or after each temporal-bin midpoint; use nearby distinct or repeated real frames when necessary. Append an end-aligned window when needed. Windows with fewer than two distinct observation times are unavailable; a video shorter than two seconds has no full action window.

Resize full-frame RGB input to fit **160 × 288 (H × W)** using aspect-preserving antialiased bilinear resizing, RGB128 padding and official normalization. No person ROI or center crop is used. The adapted MViTv2-S forward path derives the actual patch grid and interpolates relative positions without changing pretrained parameters.

Use the Kinetics-400 `shooting basketball` softmax score with threshold **0.67**, FP32 and default batch size 1. Scores are window-level, not calibrated shot probabilities.

#### Temporal grouping and candidate fusion

1. Group consecutive positive windows into fragments, retaining full support and the highest-scoring center. Negative or unavailable scores separate fragments.
2. Merge adjacent fragments only if the positive-center gap is ≤ 0.75 s, intermediate scores are available, combined support is ≤ 6 s, and the support expanded by ±0.5 s contains at most one geometry anchor.
3. If a grouped event matches multiple anchors within its expanded support, assign each positive window center to the nearest eligible anchor whose initial geometry clip contains it. Keep consecutive assignments and unmatched runs as separate partitions. Each positive window is assigned exactly once.
4. Initialize one candidate per geometry anchor. Pad action partitions by ±0.5 s, clamp to video bounds, and attach assigned partitions or unsplit events with exactly one matching anchor. Take the union of clip boundaries and keep the anchor as representative time. Unmatched geometry/action evidence remains `geometry_only`/`action_only`; matched candidates are `both`.
5. Absorb an unmatched, unsplit fragment only when all its positive centers fall within one already action-supported geometry clip, the gap to an attached partition is ≤ 0.75 s, intermediate scores are available, and combined support is ≤ 6.25 s with exactly that one anchor. If multiple anchors qualify, keep the fragment independently. Preserve provenance and chronological order.

The 6/6.25-second limits apply to merging support, not final clip duration. This is not overlap-based NMS; closely spaced unanchored attempts can still be merged.

```text
Example: two anchors within one action event
Action       [===================================]
Geometry        [---- A ----]   [---- B ----]
Partition    [--A evidence--] [--B evidence--] [?]
Candidates      [-- A clip --]  [-- B clip --] [?]
```

`?` denotes unmatched action evidence retained as an independent candidate.

#### Geometry evidence

Measure the distance from the ball center to the person rectangle, normalized by person height (zero inside the rectangle). A near-to-far transition requires near evidence (≤ 0.10) within the preceding 1 s, followed by ≥ 0.20 s of sustained separation (≥ 0.15). Count intervals only between observed endpoints with gaps ≤ 0.15 s. Record observation coverage, longest gap, maximum separation and minimum hoop distance.

`verification.status` is `supported` if a geometry anchor or sustained observed separation exists; otherwise it is `uncertain`. **All fused candidates are retained.** Geometry evidence is diagnostic, not a shot-validity label or hard rejection filter.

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
| Anchored deduplication support extension | 0.25 s |
| Normalized near-person / separation thresholds | 0.10 / 0.15 |
| Minimum sustained separation | 0.20 s |
| Maximum observed interval for evidence | 0.15 s |
| Near-to-far lookback | 1.0 s |

Shot-detection and evidence thresholds are tunable numeric constructor parameters, not alternate algorithms or universal constants. No parameter is selected automatically from annotations at inference time.

#### Design selection and validation

Model selection uses `session_01` (14 annotated shots). Strict matching uses event times within annotated intervals; tolerant matching expands intervals by ±0.5 s. Hybrid FP and worst robustness recall use tolerant matching. Full coverage requires one candidate to contain the complete annotated interval.

Worst robustness recall is the minimum tolerant recall over 20 random trials (seeds 0–19). Each trial removes 75% of valid **frame-level ball-to-hoop distance observations** (rounded count, without replacement), regenerates geometry events, and repeats grouping/fusion with unchanged action scores and thresholds. This is observation removal, not anchor removal.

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

The selected full-frame configuration has no person-detection dependency, achieves 100% action-only strict recall and zero hybrid FP, and is smaller than the 224 × 224 input. Recorded inference times were ~285 s (160 × 288), 298 s (ROI), and 624 s (224 × 398). MViTv2-B used a converted 32-frame checkpoint without independently verified equivalence to SlowFast.

Geometry-only found all 14 normal shots, but its worst tolerant recall under 75% observation removal was 64.3%. The selected action-only configuration found all 14 with no FP and 13/14 full coverage; fusion increased full coverage to 14/14. Under observation loss, the selected hybrid achieved worst strict/tolerant recall of 92.9%/100% and 13/14 full coverage.

Batch size 4 provided only ~4% throughput improvement; batch size 1 remains the default. Exhaustive inference is retained because selective window skipping can change clip boundaries or suppress unsupported attempts. All model selection results are development-set results.

#### Input adaptation validation

The pre-refinement pipeline was tested on `session_01` and seven FFmpeg-generated variants with fixed parameters (MPS, batch size 1). Variants include re-encoding, reduced resolution/FPS, padded 4:3, and VFR. The same 14 annotations are reused.

| Input | Decoded frames | Tracked ball coverage | Strict TP / FP / FN | Full clip coverage | Pipeline time (s) |
|---|---:|---:|---:|---:|---:|
| Original (1920 × 1080, ~29.97 FPS) | 3537 | 71.0% | 14 / 0 / 0 | 14/14 | 598.7 |
| Re-encoded control | 3537 | 69.1% | 14 / 1 / 0 | 14/14 | 611.4 |
| 1280 × 720 | 3537 | 65.6% | 14 / 1 / 0 | 14/14 | 617.7 |
| 854 × 480 | 3537 | 57.3% | 14 / 2 / 0 | 14/14 | 599.3 |
| 15 FPS | 1770 | 70.0% | 14 / 1 / 0 | 14/14 | 460.9 |
| 24 FPS | 2832 | 69.6% | 14 / 1 / 0 | 14/14 | 568.7 |
| 4:3 (1920 × 1440) | 3537 | 69.5% | 14 / 1 / 0 | 14/14 | 689.9 |
| VFR (~23.98 effective FPS) | 2829 | 69.9% | 14 / 1 / 0 | 14/14 | 568.3 |

All eight runs detected every annotated shot with full coverage. Lower resolution reduced tracked-ball coverage; 15 FPS reduced total runtime by 23% without reducing shot recall in this test. Re-encoding alone introduced an extra candidate. Original inputs are therefore preserved by default. These are transformed copies, not independent footage; portrait and extreme frame rates remain unvalidated.

Results: `stage1/test/test_input_adaptation/outputs/session_01/20261204_160222_502701/comparison.json`.

#### Candidate refinement and robustness validation

The eight input-adaptation caches were used to compare fusion strategies without rerunning inference. Counts below are across transformed copies of the same 14 shots, not 112 independent attempts.

| Fusion method | TP / FP / FN | Full coverage |
|---|---:|---:|
| Historical fusion | 112 / 8 / 0 | 112/112 |
| Geometry-guided splitting | 112 / 7 / 0 | 112/112 |
| **Splitting + deduplication** | **112 / 6 / 0** | **112/112** |

Splitting + deduplication removed both extra 480p candidates. Six near-threshold action-only candidates remain across the variants; hard evidence filtering was rejected to preserve recall. Four clips overlap a second annotation interval; clip boundary refinement belongs to Phase 5.

**Fusion robustness:** Mask existing geometry anchors (not frame-level distances), optionally mask person-distance evidence, and repeat grouping/fusion with unchanged action scores.

| Scenario | Cases per input |
|---|---:|
| Normal | 1 |
| All geometry anchors removed | 1 |
| All geometry anchors and person evidence removed | 1 |
| Random 25%, 50%, 75% anchor removal (20 seeds each; rounded up) | 60 |
| Remove each individual anchor | 14 |
| Remove each individual anchor and its local person evidence | 14 |
| **Total** | **91** |

Across eight inputs (728 scenarios per method), splitting + deduplication introduced no additional missed-shot IDs, per-shot coverage losses, or FP increases relative to historical fusion under the same masks. Worst tolerant recall in some baseline scenarios was 13/14. The simplified production implementation also passed the 728-scenario cache regression test. These tests simulate evidence loss, not actual detector failures.

#### Final Phase 1–4 validation

Fresh end-to-end inference was run on both original videos using the same production module hashes, weights, and fixed settings (MPS, batch size 1, threshold 0.67). Both inputs are 1920 × 1080 at ~29.97 effective FPS. `session_01` is the development video; `session_01-2` is additional footage not used for Phase 4 model selection.

| Metric | `session_01` | `session_01-2` |
|---|---:|---:|
| Duration (s) | 117.98 | 56.29 |
| Decoded frames | 3,537 | 1,688 |
| Person observation coverage | 88.44% | 85.96% |
| Raw / tracked ball coverage | 72.89% / 70.99% | 69.67% / 69.25% |
| Tracked hoop coverage | 100% | 100% |
| Scored action windows | 465 | 219 |
| Geometry events | 14 | 7 |
| Action fragments / grouped events | 25 / 14 | 10 / 6 |
| Candidates (`both` / `geometry_only` / `action_only`) | 14 (14 / 0 / 0) | 7 (6 / 1 / 0) |
| Strict TP / FP / FN | 14 / 0 / 0 | 7 / 0 / 0 |
| Strict and tolerant precision / recall / F1 | 100% / 100% / 1.00 | 100% / 100% / 1.00 |
| Full annotation coverage | 14/14 | 7/7 |
| Mean best per-shot temporal IoU | 46.95% | 52.45% |
| Multi-shot candidate clips | 0 | 0 |
| Adjacent overlapping candidate pairs | 2 | 1 |
| Total candidate duration (s) | 84.73 | 36.34 |
| Detection / action runtime (s) | 298.97 / 300.39 | 141.33 / 140.53 |
| Total pipeline runtime (s) | 599.93 | 282.30 |

**Combined: 21 TP, 0 FP, 0 FN, and 21/21 fully covered annotation intervals.** All action windows were scored without repeated sampling. Observation coverage is not independently verified localization accuracy; candidate coverage is measured on predicted intervals, not exported clips.

On `session_01-2`, shot 5 (36–39 s) had a maximum action score of 0.6274 within its geometry clip, below 0.67. Geometry retained it as `geometry_only` with full coverage, illustrating the benefit of independent branches. All 21 shots have geometry anchors; genuine airball recovery by the action-only branch remains unvalidated.

The final `session_01` rerun reproduced the pre-simplification raw/tracked caches, all 465 shooting scores (maximum absolute difference 0), and candidate sources, times and boundaries. Fresh inference therefore confirms the earlier cache-based regression checks.

**Reproduce** from the project root (annotation workbooks in `data/annotations/`, videos in `data/raw/`):

```bash
python stage1/test/test_input_adaptation/test_input_adaptation.py --video session_01.mp4 --device mps --variants original
python stage1/test/test_input_adaptation/test_input_adaptation.py --video session_01-2.mp4 --device mps --variants original
```

Reports (`comparison.json`, `comparison.csv`) are under `stage1/test/test_input_adaptation/outputs/` in `session_01/20261204_185018_995305/` and `session_01-2/20261204_190020_391043/`. Historical fusion ablations are in `stage1/test/test_candidate_refinement/`; production modules do not import them.

**Limitations:** Results cover two videos and simulated failures, not general basketball footage. Candidate intervals can overlap and are intentionally conservative; exact boundaries, release and takeoff estimation are Phase 5 tasks. Runtime values are single-run measurements, not controlled speed benchmarks.

### 4.5 Phase 5 — Shot Clip Extraction and Shot Frame Estimation (Planned)

Extract original-resolution clips using Phase 4 candidate boundaries, preserve source-frame mappings, and refine boundaries where needed without losing the attempt or outcome. Estimate release and the last grounded frame before takeoff using person/ball observations; the algorithm and parameters are not finalized. Use the representative person's bounding-box bottom center as an approximate court-contact point, with reliability metadata. Export a session reference frame for calibration and the proposed Stage 2 handoff in Section 5.3. Candidate peaks are not release times.

## 5. Output Interface

### 5.1 Shared Conventions

- All `frame_id` values identify zero-based decoded **source-video** frames. All `timestamp` and time-boundary values are in seconds relative to the first source frame, not wall-clock time or nominal FPS.
- Bounding boxes are `[x1, y1, x2, y2]` in original-image pixel coordinates (origin at top left, x rightward, y downward). ROI and action-model input coordinates are not exported as source coordinates.
- Video `metadata` contains `source_video`, `width`, `height`, `fps`, `total_frames`, `duration_seconds`, and `codec`. FPS, frame count, or duration may be `null` when unavailable from the container; the reported frame count is not itself a verified decode count.
- Use JSON `null` for missing values, never a zero box or a fabricated observation. IDs for windows, geometry events, action events, action partitions, and candidates start at 1 and are local to their respective lists within a run.

### 5.2 Phase 1–4 Outputs

The following interfaces reflect the current modules and actual test outputs. File names are the conventions used by the integration tests; the modules also return the corresponding Python dictionaries.

| Phase / API | Output | Top-level fields |
|---|---|---|
| 1 — `VideoProcessor.get_metadata()` | Video metadata dictionary | Shared metadata fields above |
| 1 — `VideoProcessor.frames()` | Iterator of frame dictionaries (in memory, not JSON) | `frame_id`, `timestamp`, `image` (H × W × 3 BGR uint8 array) |
| 2 — `ObjectDetector.process_video()` | `raw_detections.json` | `metadata`, `start_time`, `end_time`, `configuration`, `frames` |
| 3 — `ObjectTracker.process_detections()` | `tracked_detections.json` | `metadata`, `start_time`, `end_time`, `detection_configuration`, `configuration`, `frames` |
| 4 — `ActionRecognizer.process_video()` | `action_timeline.json` | `metadata`, `configuration`, `summary`, `windows` |
| 4 — `ShotDetector.process_detections()` | `shot_candidates.json` | `metadata`, `configuration`, `action_configuration`, `summary`, `geometry_events`, `action_events`, `grouped_action_events`, `action_partitions`, `deduplication`, `candidates` |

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

`hoop` and `ball` remain objects even when their `bbox` is null. Hoop fallback can supply a box but has null `raw_bbox` and `confidence`. Ball `bbox` is an accepted observation only; `predicted_center` is diagnostic and must not replace it. Ball source count is not a fused confidence. The hoop and ball boxes in Phase 3 are the preferred observations for downstream geometry. Tracking `configuration` includes `hoop_max_normalized_distance`, `hoop_distance_reference_diagonal`, `hoop_distance_normalization`, and `hoop_max_distance_pixels` (effective source-pixel gate). The legacy `hoop_max_distance` field denotes reference-FHD pixels, not a fixed gate for all source resolutions.

**Phase 4 — action timeline**

Each `windows[]` record contains `window_id`, `start_time`, `end_time`, `center_time`, `frame_ids` (16 sampled source IDs, possibly repeated), `timestamps` (corresponding source times), `sampling_mode` (`midpoint_ceiling`, `nearest_distinct`, `nearest_repeated`, or `unavailable`), `unique_frame_count`, `status`, and `MViTv2-S`. Unavailable windows have empty sampling lists. The model prediction contains `shooting_score`, `shooting_rank`, `top_predictions` (up to five `{class_id, label, score}` objects), and `inference_time` in seconds. `status` is `available` for scored windows or `unavailable` for insufficient temporal observations; unavailable windows have `MViTv2-S: null`. Window scores are not per-frame predictions. `summary` contains `total_windows`, `inferred_windows`, `unavailable_windows`, `repeated_sampling_windows`, `decoded_frame_count`, `reported_frame_count_matches`, `action_unavailable_reason`, and `runtime_seconds`; `configuration` records the model, dimensions, sampling, batch size, and device.

**Phase 4 — shot candidate cache**

| List | Record fields |
|---|---|
| `geometry_events` | `event_id`, `source`, `first_near_hoop_time`, `last_near_hoop_time`, `closest_frame_id`, `closest_timestamp`, `minimum_distance`, `peak_time`, `num_observations` |
| `action_events` | `event_id`, `first_positive_time`, `last_positive_time`, `peak_time`, `peak_score`, `support_start_time`, `support_end_time`, `num_windows` |
| `grouped_action_events` | Same action event fields, plus `original_action_ids` referencing the original fragments |
| `action_partitions` | Action event fields, `original_action_ids`, `parent_group_id`, `forced_anchor` (`null` for unsplit, `-1` for residual, positive geometry ID for assigned), `window_indices` (zero-based), `window_ids` (one-based) |
| `deduplication` | `partition_id`, `geometry_event_id` for each absorbed fragment |
| `candidates` | `event_id`, `source`, `peak_time`, `clip_start_time`, `clip_end_time`, `clip_duration`, `geometry_event_id`, `closest_timestamp`, `closest_frame_id`, `minimum_distance`, `action_event_ids`, `action_partition_ids`, `original_action_event_ids`, `action_peak_times`, `action_peak_score`, `association_options`, `verification` |

`source` is `both`, `geometry_only`, or `action_only`. Geometry references and distances are null when unavailable; action lists are empty and action score is null for geometry-only candidates. `action_event_ids` reference grouped events; `original_action_event_ids` reference fragments (group lineage, which may be shared across split candidates). `action_partition_ids` reference disjoint positive-window partitions, whose `window_ids` give exact evidence. `action_peak_times` are per attached partition.

| `verification` field | Meaning |
|---|---|
| `status` | `supported` or `uncertain`; never a rejection |
| `time_coverage` | Fraction of clip time with adjacent valid person/ball observations |
| `longest_observation_gap` | Maximum interval between observations or clip boundaries (s) |
| `max_separation` | Maximum normalized ball-to-person separation, or null |
| `longest_separation_seconds` | Longest observed continuous separation (s) |
| `observed_near_to_far` | Whether an observed near-to-far transition exists |
| `minimum_hoop_distance` | Minimum observed normalized ball-to-hoop distance, or null |

The summary reports counts of candidates by source, uncertain candidates, deduplicated fragments, action partitions, missing/unavailable action windows, and total candidate clip duration. No candidates are filtered after fusion.

`peak_time` denotes an event anchor, **not** release time. Candidate intervals may overlap. Stage 2 may reject false positives or mark uncertain outcomes; the proposed handoff uses retained candidates and does not change the source-coordinate convention.

`summary.json` and annotated videos are diagnostic test artifacts. Evaluation annotations and outcome labels are not production Stage 1 inputs or outputs.

### 5.3 Final Stage 1 → Stage 2 Handoff (Proposed)

Schema version 1.0 is the proposed target for parallel Stage 2 development, not an implemented export. Phase 1–4 caches remain intermediate artifacts.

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
      "verification_status": "supported",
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

Top-level fields: `shot_id` (matching the manifest), `frames` (one record per decoded clip frame, in clip order). Each record contains `clip_frame_id`, `clip_timestamp`, `source_frame_id`, `source_timestamp`, `person`, `hoop`, and `ball`. The last three fields reuse the Phase 3 tracked observation structures without changing source coordinates; any `ball.frame_id` and `ball.timestamp` remain source-relative.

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
| Candidate validity | Preserve all fused candidates, including action-only and uncertain candidates. Stage 2 may classify `make`, `miss`, `not_a_shot`, or `uncertain`; no outcome label is supplied by Stage 1. |

Stage 2 uses the manifest, sidecars, and images rather than raw detector caches. Validate the proposed contract against actual Phase 5 exports before finalizing the API.

## References

- Cheng et al., [OmniScorer: Real-Time Shot Spot Analysis for Court View Basketball Videos](https://doi.org/10.1145/3595916.3626349), ACM Multimedia Asia 2023.
- Li et al., [MViTv2: Improved Multiscale Vision Transformers for Classification and Detection](https://arxiv.org/abs/2112.01526), CVPR 2022.
- CSCI 5561 — Basketball Shot Tracker Project Proposal.
- [Ultralytics YOLO11 documentation](https://docs.ultralytics.com/models/yolo11/).
- [AI-Basketball-Shot-Detection-Tracker](https://github.com/avishah3/AI-Basketball-Shot-Detection-Tracker), source of the basketball-specific checkpoint.
- R. E. Kalman, [A New Approach to Linear Filtering and Prediction Problems](https://doi.org/10.1115/1.3662552), *Journal of Basic Engineering*, 82(1), 35–45, 1960 — recursive state estimation.
- [FilterPy: continuous white-noise discretization](https://filterpy.readthedocs.io/en/stable/common/common.html) and [Kalman filter implementation](https://filterpy.readthedocs.io/en/stable/_modules/filterpy/kalman/kalman_filter.html) — process covariance and Joseph-form covariance update (method references; Stage 1 implements its own filter).

- [SciPy: Mahalanobis distance](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.mahalanobis.html) and [median filtering](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.medfilt.html) — definitions of the distance and median operator used in the custom tracker, not imported implementations.
- Zhang et al., [ByteTrack: Multi-Object Tracking by Associating Every Detection Box](https://arxiv.org/abs/2110.06864), ECCV 2022 — tracking comparison only.
