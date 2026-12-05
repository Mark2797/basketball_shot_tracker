# Basketball Shot Tracker — Stage 1 Pipeline

**CSCI 5561 Final Project** | Detection, Tracking, Shot Identification, and Shot Frame Estimation

[Run the pipeline](#2-running-the-frozen-pipeline) · [Design and parameters](#3-pipeline-design-and-parameters) · [Validation](#4-validation-and-design-selection) · [Output schema](#5-output-interface-implemented-schema-10)

## 1. Overview

Stage 1 adapts OmniScorer to continuous, nominally fixed-camera basketball practice footage with one shooter, one active ball, and one target hoop. It converts a video into shot candidates, original-resolution clips, release and pre-takeoff images, and approximate image-space shooting locations. Phases 1–5 are implemented; the selected production algorithms are frozen in `stage1_pipeline/`.

Stage 1 prioritizes recall: an attempt need not hit the hoop or have uninterrupted ball tracking. Stage 2 consumes the exported artifacts to verify attempts, classify Make/Miss, calibrate the court, apply homography, and generate a 2D shot chart. Stage 1 does **not** determine shot outcome or court-plane coordinates.

```mermaid
flowchart TD
    V["Source video"] --> P1["Phase 1: Decode frames and timestamps"]
    P1 --> P2["Phase 2: Detect person, ball and hoop"]
    P2 --> P3["Phase 3: Merge and track observations"]
    P3 --> G["Phase 4: Geometry events"]
    P1 --> A["Phase 4: Full-frame action recognition"]
    P3 -->|Frame timing| A
    G --> F["Phase 4: Group, partition, fuse and deduplicate"]
    A --> F
    P3 --> F
    F --> X["Phase 5A: Extract candidate clips"]
    P1 --> X
    P3 --> X
    X --> K["Phase 5B: Estimate release, pre-takeoff and ground point"]
    F --> K
    A --> K
    X --> E["Phase 5C: Validate and package"]
    K --> E
    P1 --> E
    E --> O["stage1_output: Portable handoff"]
    E --> I["stage1_intermediate: Diagnostic artifacts"]
    O --> S["Stage 2: Outcome, homography and shot chart"]
```

**Validated scope:** Two original videos yielded 21/21 detected attempts in Phases 1–4 and 21/21 extracted clips in Phase 5A. Phase 5B–5C production validation uses the 14-shot development video. These results do not establish generalization to unseen viewpoints or competitive multi-player footage.

## 2. Running the Frozen Pipeline

Run commands from the **project root**. `stage1/` retains development artifacts; `stage1_pipeline/` is independent of tests, annotations, caches and experimental models.

```text
basketball_shot_tracker/
├── stage1/                    # Development, experiments and notebooks
├── stage1_pipeline/           # Frozen production package
│   ├── __init__.py
│   ├── video_processor.py
│   ├── object_detector.py
│   ├── object_tracker.py
│   ├── action_recognizer.py
│   ├── shot_detector.py
│   ├── shot_extractor.py
│   ├── shot_frame_estimator.py
│   ├── stage1_exporter.py
│   └── models/
│       ├── yolo11m.pt
│       ├── basketball_yolov8.pt
│       └── yolo11m-pose.pt
├── data/
├── requirements.txt
└── .gitignore
```

### 2.1 Environment and models

Use the project Python environment (development used Python 3.12 on Apple Silicon/MPS). For a new environment, install the project-level requirements (ensure they include the production dependencies below):

```bash
python -m pip install -r requirements.txt
python -m stage1_pipeline.stage1_exporter --help
```

Production requires PyAV (H.264 encoding), NumPy, OpenCV, PyTorch, Torchvision and Ultralytics. Place the three YOLO checkpoints in `stage1_pipeline/models/` or pass `--model-dir`. Torchvision caches MViTv2-S weights after downloading them if needed.

| Pretrained model | Weights | Purpose |
|---|---|---|
| [YOLO11m](https://docs.ultralytics.com/models/yolo11/) | `yolo11m.pt` | Person (COCO 0), complementary ball (COCO 32) |
| [Basketball-specific YOLOv8](https://github.com/avishah3/AI-Basketball-Shot-Detection-Tracker) | `basketball_yolov8.pt` (upstream `best.pt`) | Basketball (0), hoop (1) |
| [MViTv2-S](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.video.mvit_v2_s.html) | `MViT_V2_S_Weights.KINETICS400_V1` | Window-level `shooting basketball` score |
| [YOLO11m-Pose](https://docs.ultralytics.com/tasks/pose/) | `yolo11m-pose.pt` | COCO 17 keypoints for wrist and ankle evidence |

No models are fine-tuned. Restricted checkpoint loading (`ULTRALYTICS_SAFE_LOAD=1`, `TORCH_FORCE_WEIGHTS_ONLY_LOAD=1`) does not establish checkpoint trustworthiness or redistribution permission.

### 2.2 Process a video

```bash
python -m stage1_pipeline.stage1_exporter \
    --input data/raw/session_01.mp4 \
    --output outputs/session_01 \
    --device mps
```

| CLI argument | Default / meaning |
|---|---|
| `--input` | Required; path to one source video |
| `--output` | Required; **new, nonexistent** output directory |
| `--device` | Auto: CUDA, then MPS, then CPU; override with `mps`, `cuda`, `cpu`, etc. |
| `--model-dir` | `models/` beside the production modules; override with any checkpoint directory |
| `--reference-frame-id` | `0`; zero-based source frame for court calibration |
| `--validate-stage1-output` | Validate an existing handoff directory without inference (exclusive of input/output); legacy alias `--validate-stage2` |

Absolute paths and paths containing spaces work when quoted. The algorithms use frozen defaults; phase-specific settings are recorded in their caches and are documented in Section 3. Do not pre-create the per-video output folder. For multiple MP4 files, create one output directory per video:

```bash
for video in data/raw/*.mp4; do
    name="$(basename "$video" .mp4)"
    python -m stage1_pipeline.stage1_exporter \
        --input "$video" --output "outputs/$name" --device mps || break
done
```

On failure, completed caches remain and `run.json` records the error. No automatic resume; rerun with a new output path. The package and weights can be moved together to another compatible environment.

## 3. Pipeline Design and Parameters

### 3.1 Phase 1 — Video Processing (`video_processor.py`)

```mermaid
flowchart TD
    A["Input video"] --> B["PyAV metadata and decode"]
    B --> C["Original-resolution BGR frames"]
    C --> D["Zero-based source IDs and PTS-relative timestamps"]
    D --> E["Detection, action sampling and clip extraction"]
```

PyAV decodes BGR frames without resizing, rotation, resampling or re-encoding. The full pipeline requires a complete timeline starting at zero, fixed resolution and valid presentation timestamps (strictly increasing for Phase 5B/export). Actual timestamps, not nominal FPS, support VFR processing. Use manually selected segments without internal cuts.

### 3.2 Phase 2 — Object Detection (`object_detector.py`)

```mermaid
flowchart TD
    A["Source frame"] --> B["YOLO11m full frame"]
    A --> C["Basketball YOLOv8 full frame"]
    B --> D["Select highest-confidence person for ROI"]
    D --> E{"Valid crop?"}
    E -->|Yes| F["YOLO11m ball inference on crop"]
    F --> G["Restore source-image coordinates"]
    E -->|No| H["Skip ROI only"]
    B --> I["Raw detection cache"]
    C --> I
    G --> I
    H --> I
```

| Pass | `imgsz` | Retained classes / confidence |
|---|---:|---|
| Full-frame YOLO11m | 640 | Person ≥ 0.50; ball ≥ 0.15 |
| Full-frame basketball YOLOv8 | 1920 | Ball ≥ 0.15; hoop ≥ 0.50 |
| Person-centered YOLO11m ROI | 640 | Ball ≥ 0.15 |

Both full-frame passes infer at confidence 0.15, then filter by class. High basketball input resolution preserves small objects; low ball confidence retains candidates for temporal association.

For the highest-confidence person box, let `h = y2 − y1`, `cx = (x1 + x2)/2`. Crop `[cx−h, y1−0.65h, cx+h, y2+0.10h]` with integer coordinates clipped to image bounds. Run whenever valid, even if a full-frame ball exists; restore detected boxes to source coordinates.

**Selection evidence:** ROI inference increased frames with at least one ball candidate from 2,143 to 2,578 (60.6% → 72.9%) on `session_01` and from 1,003 to 1,176 (59.4% → 69.7%) on `session_01-2`. These are observation availability rates, not detection accuracy.

### 3.3 Phase 3 — Object Tracking (`object_tracker.py`)

```mermaid
flowchart TD
    A["Raw detections"] --> P["Highest-confidence person"]
    A --> H["Associate hoop, median smooth, short fallback"]
    A --> B["Merge duplicate ball boxes"]
    B --> C{"Active track within timeout?"}
    C -->|Yes| D["Kalman prediction using actual elapsed time"]
    D --> E["Mahalanobis gate"]
    E --> F{"Accepted candidate?"}
    F -->|Yes| G["Rank by source count then distance"]
    G --> J["Measurement update and observed box"]
    F -->|No| N["Null ball box; retain prediction until timeout"]
    C -->|No| L["Initialize by source count and shooter proximity"]
    L --> T["Selected ball observation or null"]
    J --> T
    N --> T
    P --> O["Tracked detection cache"]
    H --> O
    T --> O
```

**Person and hoop.** Select the highest-confidence person per frame. Initialize/reacquire the hoop by confidence; otherwise associate the nearest gated candidate. Median-smooth its coordinates, retain the last box briefly during gaps, then reset. Missing person observations stay null.

**Ball merging.** With box centers `cA,cB` and sizes `sA,sB` (square roots of areas), use `dn = ||cA−cB|| / ((sA+sB)/2)` and `rs = min(sA,sB)/max(sA,sB)`. Merge when IoU ≥ 0.50 or (`dn ≤ 0.40` and `rs ≥ 0.60`). Complete-link grouping requires agreement with every cluster member; output median coordinates and distinct sources, not fused confidence.

**Ball association.** Normalize centers by image diagonal; maintain `[px, py, vx, vy]` with a constant-velocity Kalman filter and continuous white-acceleration process noise. For actual elapsed time `dt`,

$$
F=\begin{bmatrix}I_2&dt I_2\\0&I_2\end{bmatrix},\qquad
Q=\sigma_a^2\begin{bmatrix}dt^3 I_2/3&dt^2 I_2/2\\dt^2 I_2/2&dt I_2\end{bmatrix}.
$$

Gate by squared Mahalanobis distance `eᵀ S⁻¹ e` (`e = z − Hx̂`, `S = H P̂ Hᵀ + R`, `H = [I₂ 0]`, `R = σz² I₂`). Rank by source count then distance; initialize zero velocity, break ties by shooter proximity, and use the Joseph covariance update. Export observed boxes only; missing/rejected boxes remain null until reacquisition.

| Parameter | Value |
|---|---:|
| Hoop gate (normalized by image diagonal) | 60 / hypot(1920, 1080) ≈ 0.02724 |
| Hoop smoothing / fallback duration | 5/30 s each |
| Ball duplicate IoU / normalized distance / size similarity | 0.50 / 0.40 / 0.60 |
| Measurement standard deviation `σz` | 0.003 |
| Acceleration-noise parameter `σa` | 1.0 |
| Initial velocity standard deviation | 0.8 |
| Squared Mahalanobis gate | 11.83 |
| Ball missing-observation timeout | 10/30 s |

**Selection evidence:** On 3,537 development frames, source-only, fixed 60/100 px gates, Kalman and ByteTrack retained 2,578, 2,545/2,561, 2,511 and 1,652 observations, respectively. Kalman was selected for motion/uncertainty gating rather than maximum retention. Agreement between two passes sharing YOLO11m weights is not statistically independent evidence.

### 3.4 Phase 4 — Hybrid Shot Attempt Detection (`action_recognizer.py`, `shot_detector.py`)

```mermaid
flowchart TD
    A["Tracked ball and hoop"] --> B["Normalized center distance"]
    B --> C["Group near-hoop observations"]
    C --> D["Geometry anchors and padded clips"]
    V["Source video and frame timing"] --> E["2 s windows at 0.25 s stride"]
    E --> F["Sample 16 frames; aspect-fit and pad"]
    F --> G["MViTv2-S shooting scores"]
    G --> H["Positive fragments and temporal grouping"]
    D --> I["Geometry-guided partitioning"]
    H --> I
    I --> J["Associate, union intervals, deduplicate"]
    D --> J
    J --> K["Both, geometry-only and action-only candidates"]
    K --> L["Annotate geometry and separation evidence"]
    A --> L
    L --> O["Retain all candidates, including uncertain"]
```

The independent branches recover different failure modes. Fusion is recall-oriented, **not an AND filter**.

**Geometry branch.** Compute `d = ||ball_center − hoop_center|| / hypot(W,H)`. Group observed `d ≤ 0.030` within 0.75 s gaps (including missing/non-near frames). The minimum-distance frame anchors a clip padded by −3/+2 s, clamped to video bounds. It is not release, takeoff or a make/miss decision.

**Action branch.** Evaluate full 2 s windows every 0.25 s, including an end-aligned window. Sample 16 real frames by temporal-bin midpoint ceiling (nearby distinct/repeated fallback); fewer than two distinct times makes a window unavailable. Aspect-fit RGB to 160 × 288 using antialiased bilinear resize, RGB128 padding and official normalization. Adapt the patch grid and interpolate MViTv2-S relative positions without changing weights. Use FP32 Kinetics-400 `shooting basketball` softmax scores, not per-frame or calibrated probabilities. No person crop is needed.

**Grouping and fusion.**

1. Group consecutive positive windows; negative/unavailable scores separate fragments. Merge fragments when positive-center gap ≤ 0.75 s, intervening scores are available, merged support ≤ 6 s, and support expanded by ±0.5 s contains at most one anchor.
2. If multiple anchors match grouped support, assign each positive window to its nearest eligible anchor whose initial geometry clip contains its center; preserve consecutive assignments and unmatched runs as disjoint partitions.
3. Initialize one candidate per anchor, attach eligible action partitions/events with ±0.5 s padding and union boundaries. Keep the geometry anchor as representative time. Unmatched evidence becomes `geometry_only` or `action_only`; attached evidence becomes `both`.
4. Absorb an unmatched unsplit fragment only if all its positive centers fall within one already action-supported geometry clip, gap to attached support ≤ 0.75 s, intermediate scores available, and combined support ≤ 6.25 s with exactly that anchor. Ambiguous fragments remain independent. Preserve provenance and chronology.

The support limits constrain grouping, not final clip duration. This is not overlap NMS. Closely spaced attempts without geometry anchors may merge.

**Evidence annotation.** Normalize distance from ball center to the person rectangle by person height (zero inside). Near evidence ≤ 0.10 within the previous 1 s, followed by sustained separation ≥ 0.15 for ≥ 0.20 s, supports a near-to-far transition. Only observed endpoint intervals ≤ 0.15 s count. Mark `verification.status` as `supported` if an anchor or observed sustained separation exists, otherwise `uncertain`. No candidates are rejected here.

| Parameter | Default |
|---|---:|
| Model input (H × W) / sampled frames | 160 × 288 / 16 |
| Window duration / stride / batch size | 2.0 s / 0.25 s / 1 |
| Shooting score threshold | 0.67 |
| Normalized ball-to-hoop distance | 0.030 |
| Geometry / action grouping gaps | 0.75 / 0.75 s |
| Maximum merged action support | 6.0 s |
| Association margin / action padding | 0.50 / 0.50 s |
| Geometry pre-/post-padding | 3.0 / 2.0 s |
| Anchored deduplication support extension | 0.25 s |
| Near-person / separation thresholds | 0.10 / 0.15 |
| Sustained separation / max observed interval / lookback | 0.20 / 0.15 / 1.0 s |

**Why this design:** On `session_01`, geometry-only had 64.3% worst tolerant recall under 75% random frame-level distance removal. Rectangular MViTv2-S achieved 100% strict action-only recall and zero hybrid FP; fusion increased full interval coverage from 13/14 (action-only) to 14/14. The hybrid maintained 100% worst tolerant recall under that removal test. ROI action inference introduced one hybrid FP and depended on person detection; 224 × 398 inference was slower (~624 vs ~285 s) with one FP. Batch 4 improved throughput by only ~4%; batch 1 and exhaustive windows were retained. Geometry-guided splitting/deduplication reduced FP on transformed inputs without additional misses (Section 4).

### 3.5 Phase 5A — Shot Clip Extraction (`shot_extractor.py`)

```mermaid
flowchart TD
    A["Phase 4 candidate intervals and tracked frames"] --> B["Validate timeline and candidate IDs"]
    B --> C["Map half-open intervals to source frame ranges"]
    V["Decode original source"] --> D["Write active candidate clips"]
    C --> D
    D --> E["H.264 MP4 and source-mapped frames.json"]
    E --> F["Re-decode and validate counts, sizes and PTS"]
    F --> G["extraction_summary.json"]
```

Extract one video-only, original-resolution MP4 per candidate, preserving overlaps and uncertainty. Select frames in `[clip_start_time, clip_end_time)`, decode the source once, and write all active clips plus sidecars. Re-decode each clip to check count, dimensions and relative timing. No new trimming, spatial crop, shot rejection or frame resampling.

| Parameter | Default |
|---|---|
| Encoder | `libx264` (H.264), video only |
| CRF / preset | 18 / `fast` |
| Time base | 1/1,000,000 s |
| Timestamp tolerance | 2 µs |

The clips preserve resolution and temporal identity, not bit-exact source pixels (H.264 re-encoding is lossy). Output is staged and published after validation; an invalid or empty candidate interval fails explicitly rather than silently dropping a shot.

### 3.6 Phase 5B — Release and Pre-takeoff Estimation (`shot_frame_estimator.py`)

```mermaid
flowchart TD
    A["Extracted clip and tracked observations"] --> B["YOLO11m-Pose on every available person ROI"]
    B --> C["Ball-to-person and wrist distance signals"]
    A --> C
    G["Geometry anchor or action support"] --> D["Coarse near-to-far transition"]
    C --> D
    D --> E["Local physical hinge LS and Hard BIC"]
    E --> F{"Supported release fit?"}
    F -->|Yes| R["Release frame"]
    F -->|No| R2["Transition peak or reference fallback"]
    R2 --> R
    B --> H["Combined, BBox and ankle elevation signals"]
    R --> I["Local pre-takeoff search"]
    H --> I
    I --> J["Same hinge LS and Hard BIC"]
    J --> K{"Supported fit and visible person?"}
    K -->|Yes| L["Pre-takeoff frame"]
    K -->|No| M["Earlier visible-person or release proxy"]
    M --> L
    L --> N["Ankle midpoint x and BBox bottom y"]
    N --> O["Ground point or null; reliability and diagnostics"]
    R --> P["Two original-resolution keyframe PNGs"]
    L --> P
    O --> Q["keyframes.json"]
    P --> Q
```

Target the last grounded frame before the shooting jump; release is an auxiliary reference and exported image. For every available person crop, pad by 0.25 × height, infer YOLO11m-Pose, restore source coordinates and match by maximum IoU (≥ 0.30). Missing poses stay missing. Reject edge-touching boxes as fully visible ground-point proxies.

**Release.** Use ball-center distance to the person rectangle or nearest confident wrist, normalized by person height. Find a coarse near-to-far transition with observed support on both sides and upward ball motion. Search anchor −2.5 to −0.2 s, or ±1.5 s around attached action peaks without an anchor. Fit BBox first, wrist second (using BBox coarse time if present). Fallback order: BBox peak → wrist peak → anchor minus 1.03437 s → best action-window center → clip midpoint. The offset is calibrated on `session_01` and used only for fallback. The coarse score favors separation increase and upward ball displacement, penalizing initial separation and distance from the transition midpoint; the exact scoring expression is in `transition_scores()`.

**Pre-takeoff.** Let `s` be median fully visible person height; `b = −bbox_bottom/s`, `a = −mean(ankle_y)/s`, and `c = (b+a−median(a−b))/2` on paired observations. Fit near release with breakpoint no later than release. Prefer combined → BBox → ankle. These are 2D motion proxies, not 3D jump reconstruction.

**Shared local regression.** For both events, compare a single line against the continuous hinge model

$$
y(t)=\alpha+\beta(t-\tau)+\gamma\max(0,t-\tau).
$$

Fit the observed run nearest the reference (split at gaps > 0.12 s). Scan observed times for `τ`, requiring ≥7 observations, ≥3 strictly on either side, `γ > 0` and `β+γ > 0` (numerical tolerance). Choose the admissible hinge with minimum residual sum of squares (RSS); accept only when

$$
\Delta\mathrm{BIC}=n\log(\mathrm{RSS}_{\rm linear}/\mathrm{RSS}_{\rm hinge})-2\log n > 0.
$$

Compare identical observations with 2 vs 4 mean parameters (including the breakpoint); use a numerical RSS floor. **Hard BIC for both events** is model selection, not calibrated confidence or proof of contact.

| Parameter | Default |
|---|---:|
| Pose `imgsz` / detection confidence / keypoint confidence | 640 / 0.25 / 0.30 |
| Person crop margin / pose matching IoU | 0.25 × height / 0.30 |
| Fully visible box edge margin | 2 px |
| BBox near / far | 0.10 / 0.15 |
| Wrist near / far | 0.18 / 0.22 |
| Transition lookback / before anchor | 2.5 / 0.20 s |
| Transition window (each side) / min samples | 0.18 s / 2 |
| Transition support near pre / min post extent | 0.10 / 0.06 s |
| Action search radius (no anchor) | 1.5 s |
| Release fit window / latest breakpoint | [−0.40, +0.20] s / +0.05 s |
| Pre-takeoff fit window / latest breakpoint | [−0.65, +0.12] s / release |
| Max observation gap | 0.12 s |
| Anchor-to-release fallback | 1.03437 s (development calibration) |

**Ground point and fallback.** Use ankle midpoint x and BBox bottom y (ankles lie above soles), otherwise visible BBox bottom center. If takeoff fitting or visibility fails, select the latest fully visible person at/before the relevant estimate. If none exists, use release and a null point. A fallback release makes takeoff uncertain even if its own fit passes. Both PNGs always exist for successfully processed nonempty clips, possibly identical. Standing shots may receive a grounded proxy.

**Why local Hard–Hard:** Global/direct fitting can confuse unrelated motion with shooting; shot-aware ranking helps but does not consistently beat local fitting. Hard BIC reduces false takeoff acceptance on standing proxies, and Hard release changes measured errors negligibly (Section 4).

### 3.7 Phase 5C — Portable Export (`stage1_exporter.py`)

```mermaid
flowchart TD
    A["Phase 5A clips and sidecars"] --> C["Check metadata, provenance and shot IDs"]
    B["Phase 5B images and keyframe records"] --> C
    V["Source video and tracking timeline"] --> R["Decode selected reference frame"]
    C --> D["Copy assets into stage1_output"]
    R --> D
    D --> E["Rebase relative paths and build manifest"]
    E --> F["Validate frame identities, PNG sizes and SHA-256 inventory"]
    F --> G["Publish self-contained handoff"]
    G --> H["Stage 2 consumer"]
```

The CLI orchestrates all phases; packaging itself uses no new inference. Verify provenance, copy actual assets (not symlinks), decode the chosen source reference frame, and validate before publication. Log hashes, timings and failure status. `stage1_output/` is relocatable independently of source/intermediates. Zero-candidate sessions export a reference image and empty shot list. Notebook 05 validated Phase 5A–5C with Phase 4 caches; a fresh standalone CLI run remains to be verified.

## 4. Validation and Design Selection

Development and robustness experiments live in `stage1/test/`; they are not imported by production. `session_01` (14 annotated shots) was used for algorithm selection and fallback calibration. `session_01-2` (7 shots) provides additional footage for Phases 1–4 and 5A, but is not a completed independent Phase 5B–5C evaluation. Transformed inputs and synthetic masks reuse the same shots.

### 4.1 Shot detection and extraction

Strict matching requires an event time within an annotated shot interval; tolerant matching expands the interval by ±0.5 s. Full coverage means that one candidate contains the entire annotated interval. Both original videos were processed using identical Phase 1–4 production hashes, weights and settings on MPS.

| Metric | `session_01` | `session_01-2` |
|---|---:|---:|
| Duration / decoded frames | 117.98 s / 3,537 | 56.29 s / 1,688 |
| Person observation coverage | 88.44% | 85.96% |
| Raw / tracked ball coverage | 72.89% / 70.99% | 69.67% / 69.25% |
| Hoop coverage | 100% | 100% |
| Scored action windows | 465 | 219 |
| Candidates (`both` / `geometry_only` / `action_only`) | 14 (14/0/0) | 7 (6/1/0) |
| Strict TP / FP / FN | 14 / 0 / 0 | 7 / 0 / 0 |
| Strict and tolerant precision / recall / F1 | 100% / 100% / 1.00 | 100% / 100% / 1.00 |
| Full annotation coverage | 14/14 | 7/7 |
| Multi-shot clips / adjacent overlapping pairs | 0 / 2 | 0 / 1 |
| Phase 1–4 runtime | 599.93 s | 282.30 s |
| Phase 5A clips / exported frames | 14 / 2,537 | 7 / 1,085 |
| Maximum clip timestamp error | 0.333 µs | 0.333 µs |

On `session_01-2`, a shot with maximum action score 0.6274 was retained by geometry, illustrating why independent branches matter. The 21 candidates all have geometry anchors; actual airball recovery remains unvalidated. Observation coverage is not independently measured detector or tracking accuracy.

**Robustness and refinement.** Seven transformed copies of `session_01` (re-encoding, 720p/480p, 15/24 FPS, padded 4:3 and VFR) plus the original yielded full recall and coverage before refinement. Splitting + deduplication reduced FP across these eight inputs from 8 to 6 (112 TP, 0 FN); it also passed all 728 cache scenarios with no extra missed-shot IDs, coverage losses or FP increases relative to historical fusion under matched anchor/person-evidence masks. Worst tolerant recall in some baseline scenarios was 13/14. Separately, 20 trials removing 75% of valid frame-level ball-to-hoop distance observations gave worst hybrid strict/tolerant recall of 92.9%/100%. These are simulated failures, not independent detector evaluations. Low resolution reduced tracked-ball coverage (57.3% at 480p); preserving original input avoids unnecessary information loss.

### 4.2 Keyframe estimator selection

Local fitting was selected for robustness rather than the lowest normal-only error. Full multiple change points achieved 9.20 px on normal data but 43.28 px under reduced sampling; mixed fitting provided negligible gains. Pretrained and direct methods did not consistently improve localization.

<details>
<summary>Alternative estimators and pretrained-model comparison</summary>

The following comparison uses ground-point mean Euclidean error in original-image pixels against manual labels. All methods use the same 14 development clips; perturbations are repeated variants, not independent shots. The release-dependent methods in this comparison use Soft release / Hard takeoff; the final production policy is Hard–Hard, evaluated separately below.

| Method | Normal | Missing observations | Coordinate noise | Reduced sampling |
|---|---:|---:|---:|---:|
| Local LS (selected family) | 11.24 | 16.27 | 14.38 | 16.99 |
| Full multiple change points | 9.20 | 19.96 | 23.14 | 43.28 |
| Full release + local takeoff | 11.16 | 15.83 | 14.91 | 16.90 |
| Shot-aware sliding | 18.26 | 36.73 | 16.31 | 20.63 |
| Shot-aware jump cycle | 18.88 | 32.00 | 23.98 | 14.27 |

Missing-observation MAE uses 99 valid points for the first three methods and 112 for the shot-aware methods; paired comparisons also favored local LS over the shot-aware variants. Full multiple fitting improved normal data but had much larger extreme errors under perturbation; mixed fitting provided negligible spatial improvement. Unanchored sliding and complete linear jump fitting yielded 54.96 and 25.76 px on normal data. Some complete jump fits selected implausibly long intervals because image-space motion is not a physical jump trajectory.

Pretrained alternatives also failed to improve localization in the tested configuration: CLIP 75.04 px (11/14 points), Qwen3-VL-8B 28.58 px (6/14), ContactVision 158.43 px (11/14), and Contact Human Dynamics 297.25 px (3/14). Qwen4B had a JSON parsing defect; Qwen used quantized contact-sheet inputs, not native video, and contact networks used adapted pose inputs. ViT-LSTM and SportsJumpMotion were blocked rather than evaluated. These results do not rule out other implementations or trained models.

</details>

### 4.3 Final Hard–Hard estimator and export

| Condition | Cases | Ground points | Ground error (px) | Accepted raw takeoff fits |
|---|---:|---:|---:|---:|
| Normal | 14 | 14 | 11.24 | 14 |
| Missing observations | 154 | 99 | 16.28 | 69 |
| Coordinate noise | 252 | 252 | 14.38 | 226 |
| Reduced sampling | 70 | 70 | 16.99 | 45 |
| Weak foot signal proxy | 84 | — | — | 64 |
| Standing shot proxy | 84 | — | — | 8 |

All 658 cached regression scenarios matched the original Hard–Hard experimental implementation. Weak/standing proxies do not have spatial ground truth; the accepted-fit counts are not real-world jump classification accuracy. Hard takeoff BIC reduced false acceptance on standing proxies from 76/84 (Soft) to 8/84 (Hard), at the cost of rejecting some weak jumps. Changing release from Soft to Hard changed missing-observation ground MAE only from 16.2736 to 16.2771 px, leaving the displayed normal/noise/subsampling results unchanged.

| Fresh Phase 5B–5C development validation | Result |
|---|---:|
| Release / pre-takeoff MAE | 23.83 / 61.97 ms |
| Release / pre-takeoff frame MAE | 0.71 / 1.86 frames |
| Pre-takeoff within ±2 frames | 11/14 |
| Ground mean / median / max Euclidean error | 11.24 / 9.79 / 35.03 px |
| Pose matches / clip frames | 2,534 / 2,537 |
| Localized shots / primary fits for both events | 14/14 / 14/14 |
| PNG pixel checks against decoded clips | 28/28 |
| Fresh Phase 5B runtime (integration test) | 75.31 s (~72.23 s pose inference) |
| Notebook Phase 5C validated assets | 71/71 |

The fresh test reproduced all 14 cached frame and ground-point predictions. Notebook 05 reran extraction, estimation and export using the validated Phase 4 cache, yielding 14 localized shots, no uncertain/unavailable locations and 71 validated assets. These are image-space results; court-plane error depends on calibration and projection. Runtime is a single-run measurement, not a controlled speed benchmark.

## 5. Output Interface (Implemented Schema 1.0)

### 5.1 Directory layout and coordinate conventions

```text
<output>/
├── stage1_intermediate/
│   ├── run.json
│   ├── raw_detections.json
│   ├── tracked_detections.json
│   ├── action_timeline.json
│   ├── shot_candidates.json
│   ├── extraction/
│   │   ├── extraction_summary.json
│   │   └── shots/shot_001/{clip.mp4,frames.json}
│   └── keyframes/
│       ├── keyframe_summary.json
│       └── shots/shot_001/{release_frame.png,shot_frame.png,keyframes.json}
└── stage1_output/
    ├── stage1_manifest.json
    ├── reference_frame.png
    └── shots/
        ├── shot_001/
        │   ├── clip.mp4
        │   ├── frames.json
        │   ├── release_frame.png
        │   ├── shot_frame.png
        │   └── keyframes.json
        └── ...
```

- Source frame IDs (`frame_id`, `source_frame_id`) are zero-based decoded source IDs; `clip_frame_id` is zero-based within a clip. Event, candidate and shot IDs start at 1 and are local to their respective lists. Shot IDs enumerate retained candidates, not verified attempts.
- `timestamp` in Phase 1–4 and `source_timestamp` in Phase 5 are seconds relative to the first source frame. `clip_timestamp` is relative to the first clip frame. Use sidecar mapping rather than nominal FPS.
- Boxes are `[x1, y1, x2, y2]`; points are `[x,y]` in original-image pixels, origin top-left, x right, y down. No ROI/model-space coordinates or court-plane points are exported.
- Shared `metadata`: `source_video` (filename), `width`, `height`, `fps`, `total_frames`, `duration_seconds`, `codec`; container timing/count fields may be null. Missing observations use JSON `null` or empty detection lists, not fabricated zeros.

### 5.2 Intermediate schemas

Stage 2 does not need these caches. They are retained for debugging and reproduction.

<details>
<summary>Intermediate cache and diagnostic record schemas</summary>

The table lists the public module interfaces and top-level fields. Phase 1 frames are in memory, not JSON pixel arrays.

| Phase / API | Artifact | Top-level fields |
|---|---|---|
| 1 `VideoProcessor.get_metadata()` / `.frames()` | Metadata / iterator | Shared metadata; `frame_id`, `timestamp`, `image` (BGR uint8) |
| 2 `ObjectDetector.process_video()` | `raw_detections.json` | `metadata`, `start_time`, `end_time`, `configuration`, `frames` |
| 3 `ObjectTracker.process_detections()` | `tracked_detections.json` | `metadata`, `start_time`, `end_time`, `detection_configuration`, `configuration`, `frames` |
| 4 `ActionRecognizer.process_video()` | `action_timeline.json` | `metadata`, `configuration`, `summary`, `windows` |
| 4 `ShotDetector.process_detections()` | `shot_candidates.json` | `metadata`, `configuration`, `action_configuration`, `summary`, `geometry_events`, `action_events`, `grouped_action_events`, `action_partitions`, `deduplication`, `candidates` |
| 5A `ShotExtractor.process_video()` | `extraction_summary.json` | `metadata`, `configuration`, `summary`, `shots` |
| 5B `ShotFrameEstimator.process_session()` | `keyframe_summary.json` | `schema_version`, `metadata`, `provenance`, `configuration`, `summary`, `shots` |
| 5C `run_pipeline()` | `run.json` | `schema_version`, `status`, `metadata`, `source_sha256`, device/reference settings, model/module hashes, `stages`, completion summary or failure details |

**Phase 2–3 frame records.** Both contain `frame_id` and `timestamp`. Phase 2 retains five lists: `persons`, `primary_balls`, `fallback_balls`, `hoops`, `roi_balls`. Each detection is `{class, confidence, bbox, source}`. Phase 3 replaces lists with:

| Field | Structure |
|---|---|
| `person` | Detection object or null |
| `hoop` | `bbox`, `raw_bbox`, `confidence`, `status` (`smoothed`, `fallback`, `missing`) |
| `ball` | `frame_id`, `timestamp`, `bbox`, `status` (`initialized`, `tracked`, `missing`, `rejected`), `sources`, `source_count`, `predicted_center`, `association_error`, `mahalanobis_sq` |

Hoop/ball remain objects even with null boxes; hoop fallback has null raw box/confidence. Ball predicted center and source count are diagnostics, not substitute observations or fused confidence. `end_time: null` indicates processing through end of video.

**Phase 4 action and candidate records.** `windows[]`: `window_id`, `start_time`, `end_time`, `center_time`, sampled `frame_ids` and `timestamps`, `sampling_mode`, `unique_frame_count`, `status`, `MViTv2-S`. Sampling mode is `midpoint_ceiling`, `nearest_distinct`, `nearest_repeated` or `unavailable`. Scored windows contain `shooting_score`, `shooting_rank`, `top_predictions` (up to five `{class_id,label,score}` records), `inference_time`; unavailable windows have empty sampling lists and null model output. The summary records window availability, repeated sampling, decoded counts and runtime.

| Candidate cache list | Record fields / relationships |
|---|---|
| `geometry_events` | `event_id`, `source`, `first_near_hoop_time`, `last_near_hoop_time`, `closest_frame_id`, `closest_timestamp`, `minimum_distance`, `peak_time`, `num_observations` |
| `action_events` | `event_id`, `first_positive_time`, `last_positive_time`, `peak_time`, `peak_score`, `support_start_time`, `support_end_time`, `num_windows` |
| `grouped_action_events` | Action fields + `original_action_ids` (fragment IDs) |
| `action_partitions` | Action fields + `original_action_ids`, `parent_group_id`, `forced_anchor` (null unsplit, −1 residual, positive geometry ID assigned), `window_indices` (zero-based), `window_ids` (one-based) |
| `deduplication` | `partition_id`, `geometry_event_id` for absorbed fragments |
| `candidates` | `event_id`, `source`, `peak_time`, `clip_start_time`, `clip_end_time`, `clip_duration`, `geometry_event_id`, `closest_timestamp`, `closest_frame_id`, `minimum_distance`, `action_event_ids`, `action_partition_ids`, `original_action_event_ids`, `action_peak_times`, `action_peak_score`, `association_options`, `verification` |

Geometry fields are null when unavailable; geometry-only candidates have empty action lists/null score. Group/fragment IDs record lineage, which can be shared across split candidates; partition window IDs identify disjoint positive evidence. `verification` contains `status`, `time_coverage`, `longest_observation_gap`, `max_separation`, `longest_separation_seconds`, `observed_near_to_far`, `minimum_hoop_distance`. Status is diagnostic; candidate `peak_time` is not release. Tracking, action and extraction configurations preserve parameter values; Phase 5B provenance links the extraction summary and sidecar hashes, not ground truth.

</details>

### 5.3 Final handoff: `stage1_output/stage1_manifest.json`

This is the **entry point for Stage 2**; load the assets it references. All artifact paths, including paths in individual `keyframes.json`, are relative to the directory containing the manifest. No absolute machine paths or dependency on intermediates are required for downstream consumption. The source hash and metadata identify the original video without requiring it to remain accessible.

| Top-level field | Meaning |
|---|---|
| `schema_version` | `"1.0"` (string) |
| `metadata`, `source_sha256` | Source metadata and source file hash |
| `reference_frame` | `{path, source_frame_id, source_timestamp}`; required original-resolution calibration image |
| `coordinate_system` | `{origin:"top_left", x:"right", y:"down", units:"pixels", width, height}` |
| `path_base` | Directory containing `stage1_manifest.json` |
| `configuration` | `extraction`, `keyframes` settings; includes pose hash, algorithm, BIC policy and fallback calibration |
| `summary` | `shots`, `localized`, `uncertain`, `unavailable`; localized counts all non-null points, including uncertain ones |
| `shots` | One record per retained candidate, described below |
| `artifact_sha256` | Mapping of relative asset paths to SHA-256 digests (reference + five assets per shot; manifest excluded) |

**Shot record (complete field inventory).**

| Fields | Meaning |
|---|---|
| `shot_id`, `candidate_id`, `source`, `peak_time` | Session-local shot ID, Phase 4 event ID, evidence source and event anchor |
| `clip_start_time`, `clip_end_time`, `clip_frame_count` | Half-open source-time candidate interval and actual decoded clip count |
| `first_source_frame_id`, `last_source_frame_id`, `first_source_timestamp`, `last_source_timestamp` | Inclusive actual first/last exported frame identities |
| `max_timestamp_error_seconds` | Maximum encoded clip timing error verified during extraction |
| `clip_path`, `frames_path`, `release_frame_path`, `shot_frame_path`, `keyframes_path` | Paths to five shot assets |
| `release`, `keyframe` | Each `{clip_frame_id, clip_timestamp, source_frame_id, source_timestamp}`; both reference existing frames of the clip |
| `ground_contact_point` | `[x,y]` or null; approximate pre-takeoff image-space location |
| `release_method`, `keyframe_method`, `point_method` | Selected fit/fallback names (see below); point method `ankle_x_bbox_y`, `bbox_bottom_center` or null |
| `release_reliability`, `keyframe_reliability` | `supported` or `uncertain`; keyframe also `unavailable` |
| `localization_status` | `estimated`, `uncertain`, `unavailable` (no valid point) |
| `shot_detection_verification` | Original Phase 4 evidence record; not an outcome label |

Example `shots[]` excerpt (other fields omitted):

```json
{
  "shot_id": 1,
  "candidate_id": 1,
  "clip_path": "shots/shot_001/clip.mp4",
  "shot_frame_path": "shots/shot_001/shot_frame.png",
  "keyframe": {"clip_frame_id": 11, "clip_timestamp": 0.367033, "source_frame_id": 11, "source_timestamp": 0.3670333333333333},
  "ground_contact_point": [142.04, 712.07],
  "localization_status": "estimated"
}
```

**Frame sidecar (`frames.json`).** Top-level `shot_id` and `frames`; each record has `clip_frame_id`, `clip_timestamp`, `source_frame_id`, `source_timestamp`, `person`, `hoop`, `ball`. The last three reuse Phase 3 structures, including source-relative nested ball IDs/times. `clip_frame_count` equals the number of sidecar records and decoded clip frames. Original-resolution keyframe PNGs are lossless copies of the *decoded re-encoded clip*, with no overlays; the reference PNG comes directly from the source decode.

<details>
<summary>Detailed keyframe diagnostics and method enums</summary>

`release_method`: `bbox_change_point`, `wrist_change_point`, `bbox_transition_peak`, `wrist_transition_peak`, `geometry_anchor_offset_fallback`, `action_peak_proxy`, `clip_midpoint_proxy`. `keyframe_method`: `combined_change_point`, `bbox_change_point`, `ankle_change_point`, `earlier_visible_person_proxy`, `release_frame_proxy`.

**Keyframe sidecar (`keyframes.json`).** Contains shot/candidate IDs, frame references (including `nominal_keyframe`, currently equal to `keyframe`), point, method/reliability/status fields, three relative paths, `raw_release_fit`, `raw_takeoff_fit`, `person_observation_gap_s`, `diagnostics`, `pose_frames`, `matched_pose_frames`, and `timing_seconds` (`pose`, `estimation`, `image_export`). Despite its historical name, `person_observation_gap_s` is the release-to-keyframe elapsed time, not a missing-data gap. Diagnostics include BBox/wrist release fits, combined/BBox/ankle takeoff fits, selected ΔBIC values, and each available fit's clip-index support, coefficients, slopes, RSS, observation count, timestamp bracket and maximum observed gap. Per-frame pose tensors are not persisted.

</details>

### 5.4 Consume and validate the handoff

```mermaid
flowchart TD
    A["Read manifest and reference frame"] --> B["Calibrate court and estimate homography"]
    A --> C["For each shot: clip and tracked sidecar"]
    C --> D["Stage 2 validity and Make/Miss classification"]
    A --> E["Pre-takeoff image and ground point"]
    E --> F{"Point available?"}
    F -->|Yes| G["Project point using homography"]
    B --> G
    F -->|No| H["Keep attempt without mapped location"]
    G --> I["Combine outcome and location"]
    D --> I
    H --> I
    I --> J["Stage 2 shot chart"]
```

The diagram describes the intended Stage 2 consumer, not implemented Stage 2 algorithms. For example:

```python
import json
from pathlib import Path

root = Path("outputs/session_01/stage1_output")
manifest = json.loads((root / "stage1_manifest.json").read_text())
reference = root / manifest["reference_frame"]["path"]
for shot in manifest["shots"]:
    clip = root / shot["clip_path"]
    frame = root / shot["shot_frame_path"]
    sidecar = json.loads((root / shot["frames_path"]).read_text())
    point = shot["ground_contact_point"]
    status = shot["localization_status"]
    # Stage 2: classify the attempt; project the point only if usable.
```

Do not treat `supported`/`estimated` as ground truth. Preserve attempts with missing points for outcome counting, flag uncertain estimates, and never use the hoop anchor or release image as a substitute for the estimated shooting location. Candidate validity and Make/Miss remain Stage 2 responsibilities.

After moving or copying the output directory, validate it without loading models:

```bash
python -m stage1_pipeline.stage1_exporter \
    --validate-stage1-output outputs/session_01/stage1_output
```

Validation checks contained relative paths, hash inventory, file existence, PNG dimensions, shot/keyframe IDs, sidecar timestamp consistency, point finiteness and summary counts. It does not independently re-decode MP4s or re-run inference; Phase 5A performs clip decode validation before export. The manifest is not a signed authenticity record.

## 6. Development, Reproduction and Limitations

- `stage1/notebooks/04_shot_detection.ipynb`: Phase 4 design and validation; `05_shot_extraction.ipynb`: Phase 5A–5C, images, signal diagnostics and annotation evaluation. Notebook 05 defaults to `MODE = "phase5"` (reuse Phase 4 caches); `"full"` runs the full pipeline and `"inspect"` reads an existing result.
- `stage1/test/test_input_adaptation/`: Phase 1–4 input and final validation; `test_candidate_refinement/`: fusion ablations; `test_phase5/`: extraction, keyframe/model selection, robustness, regression and export tests. Key results are in the corresponding timestamped `outputs/` directories (`comparison.csv`, `comparison.json`, `test_report.json`). Production does not read these files or annotations.
- To rerun the final Phase 1–4 checks with videos/annotations available, or the lightweight exporter tests, use:

```bash
python stage1/test/test_input_adaptation/test_input_adaptation.py --video session_01.mp4 --device mps --variants original
python stage1/test/test_input_adaptation/test_input_adaptation.py --video session_01-2.mp4 --device mps --variants original
python stage1/test/test_phase5/test_stage1_exporter.py
```

**Remaining limitations:** the system assumes one active shooter/ball and a stable viewpoint; camera cuts, substantial motion, crowded scenes, severe occlusion, extreme resolutions/frame rates, and real standing-shot/airball behavior have not been comprehensively tested. Local 2D signals and Hard BIC cannot prove physical ground contact; fallback offsets and thresholds are development choices. Clip overlap is intentional, and no post-fusion validity filter is applied. Court calibration must use a suitable reference frame (frame 0 by default, manually adjustable); no automatic reference quality selection or camera-motion compensation exists. Final Phase 5 accuracy and cross-viewpoint generalization require further footage and court-coordinate evaluation.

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
