# Stage 1 — Design and Implementation

**Basketball Shot Tracker · CSCI 5561**

Stage 1 is a recall-oriented, coarse-to-fine shot detection and localization system for continuous single-shooter basketball practice footage. It delivers original-resolution shot clips and approximate image-space shooting locations to Stage 2. The latter handles Make/Miss, court calibration, homography and the final shot chart.

[Run the production pipeline and consume its outputs](../stage1_pipeline/README.md) · [Final results and review cases](STAGE1_RESULTS.md) · [Final validation notebook](notebooks/06_final_validation.ipynb)

## Contents

| Design | Interfaces and validation |
| --- | --- |
| [1. Architecture](#1-architecture) | [7. Design selection and validation](#7-design-selection-and-validation) |
| [2. Video processing](#2-phase-1--video-processing) | [8. Output contract and schemas](#8-output-contract-and-schemas) |
| [3. Object detection](#3-phase-2--object-detection) | [8.3 Final manifest schema](#83-final-manifest-schema) |
| [4. Object tracking](#4-phase-3--object-tracking) | [8.4 Frame and keyframe sidecars](#84-frame-and-keyframe-sidecars) |
| [5. Hybrid shot detection](#5-phase-4--hybrid-shot-detection) | [8.5 Stage 2 consumption](#85-stage-2-consumption) |
| [6. Extraction, localization and deduplication](#6-phase-5--extraction-localization-and-final-deduplication) | [9. Limitations and reproducibility](#9-limitations-and-reproducibility) |

## 1. Architecture

![Stage 1 architecture](diagrams/final_overview.svg)

The design separates expensive pretrained inference from lightweight geometry, tracking and temporal reasoning. **Read Sections 1–6 to understand the algorithm; jump to Section 8 for the Stage 2 data contract.** Phase 4 groups coarse evidence; Phase 5 estimates physical event times before removing duplicates. Missing observations remain explicit instead of inventing detections. Uncertain attempts are retained for downstream review.

| Module | Responsibility |
| --- | --- |
| `video_processor.py` | Source decoding, frame IDs and timestamps |
| `object_detector.py` | Raw shooter, ball and hoop candidates |
| `object_tracker.py` | Candidate merging and temporal association |
| `action_recognizer.py` | Sliding-window shooting-action scores |
| `shot_detector.py` | Geometry events, action grouping and fusion |
| `shot_extractor.py` | Source-aligned clip extraction |
| `shot_frame_estimator.py` | Release, pre-takeoff and ground point |
| `shot_deduplicator.py` | Dual-anchor temporal NMS |
| `stage1_exporter.py` | Orchestration, validation and portable export |

The development scripts, notebooks and Stage 1 exporter share the three YOLO checkpoints in `tracker_pipeline/models/`. Historical experiment folders retain measurements and selected images. To replay every clip or validate a complete handoff, generate a fresh export from the original video.

The [frame archive](experiment_frames.zip) preserves the original per-frame observations from 437 historical shot folders. To restore their original paths, run `python -m zipfile -e stage1/experiment_frames.zip .` from a clean repository root. Extraction overwrites matching files. The archive contains only the frame records. The final tracker generates its own assets and does not need this archive.

The [Phase 5 prediction archive](phase5_predictions.zip) contains six detailed prediction files for the fitting and robustness experiments. The per-shot and comparison CSVs remain beside each experiment. To inspect the original JSON, run `python -m zipfile -e stage1/phase5_predictions.zip .` from a clean repository root.

The early tracking benchmarks retain their summaries, frame comparisons and diagnostic plots. Rerun the benchmark to regenerate the full comparison videos and detector caches. Notebooks 04 and 05 use the saved Session 01 tracking data and action timelines.

Only the historical Phase 4 action benchmarks need the following additional weights. Save each download under `stage1/test/test_phase4_models/models/` using the local filename below. Verify its SHA-256 before loading it.

| Local filename | Source | SHA-256 |
|---|---|---|
| `shot_detection_v1.pt` | [Basketball Sports AI v1](https://raw.githubusercontent.com/LittleFish-Coder/basketball-sports-ai/master/model_pt/shot_detection_v1.pt) | `f32906071fd7baa0c861edda8532fba3fb570050c963d6ef28a28daa2c5d6dbb` |
| `shot_detection_v2.pt` | [Basketball Sports AI v2](https://raw.githubusercontent.com/LittleFish-Coder/basketball-sports-ai/master/model_pt/shot_detection_v2.pt) | `5b52a65dcc1410a85558ccf046720c8732430ec4c9ece4c9f3bd43f83ce6ccfb` |
| `nbaction.pt` | [NBAction best.pt](https://raw.githubusercontent.com/lin-simon/NBAction/main/best.pt) | `03ddfc448be4725b431bedb22c5a4f8a124725dc36d977f29174dce8d2dcf995` |

`stage1/` contains the development implementation, notebooks and experiments. `stage1_pipeline/` is the standalone production package; it does not depend on the development folder, test outputs or annotations at runtime.

## 2. Phase 1 — Video processing

![Video decoding and source timeline](diagrams/final_phase1.svg)

PyAV decodes frames in presentation order, preserves the original resolution and converts images to BGR for detection. Each frame has a zero-based source ID and a timestamp derived from PTS and time base, relative to the first decoded frame. Time-based algorithms use these timestamps rather than assuming constant FPS. Metadata records the source dimensions, nominal FPS, duration, frame count and codec where available.

This keeps subsequent measurements comparable across clips, frame rates and resolutions. No input cropping or frame-rate conversion is performed globally. Use a fixed-resolution source segment with valid presentation timestamps; Phase 5 requires strictly increasing timestamps. If a camera cut or viewpoint change occurs, split the video manually before processing.

## 3. Phase 2 — Object detection

![Full-frame and shooter ROI detection](diagrams/final_phase2.svg)

Two pretrained models and a shooter-centered ROI pass provide complementary evidence. The basketball-specific model uses a high input resolution to preserve small objects; the ROI pass enlarges the effective scale of balls near the shooter.

| Inference pass | Image size | Retained classes / confidence |
| --- | ---: | --- |
| COCO YOLO11m, full frame | 640 | Person ≥ 0.50; ball ≥ 0.15 |
| Basketball YOLOv8, full frame | 1920 | Hoop ≥ 0.50; ball ≥ 0.15 |
| YOLO11m, person ROI | 640 | Ball ≥ 0.15 |

The ROI uses the detected person's height to cover space beside and above the shooter. For person center `cx` and height `h = y2 − y1`, crop `[cx−h, y1−0.65h, cx+h, y2+0.10h]`, rounding to integer coordinates and clipping to image bounds. Run the ROI even when a full-frame ball is found; skip only when the crop is invalid. ROI boxes are translated back to original-image coordinates. All retained boxes, scores and source identities are cached before association; lower-confidence balls can therefore be evaluated using temporal evidence instead of being immediately rejected.

**Why three passes?** On the two development recordings, adding the ROI increased frames containing ball candidates from 2,143 to 2,578 and from 1,003 to 1,176. This measures observation availability, not accuracy.

## 4. Phase 3 — Object tracking

![Person and hoop association, ball merging and Kalman tracking](diagrams/final_phase3.svg)

**Shooter and hoop.** Select the highest-confidence person in each frame. Initialize/reacquire the hoop using the highest-confidence detection. Otherwise associate the nearest candidate within the center-distance gate, smooth using a trailing coordinate-wise median and retain the last smoothed box only during the short fallback interval. This assumes a mostly stable viewpoint; it is not camera-motion compensation or multi-person identity tracking.

**Ball.** First merge duplicate boxes from the three sources, then associate the merged observations over time.

For boxes A and B, let `s = sqrt(area)` and `c` be the center. Merge when IoU ≥ 0.50, or when `||cA−cB|| / ((sA+sB)/2) ≤ 0.40` and `min(sA,sB)/max(sA,sB) ≥ 0.60`. A new cluster member must match every existing member (complete-link), preventing chained duplicate merges. Represent a cluster by its coordinate-wise median box and retain its distinct detection sources. Source count measures agreement, not a calibrated confidence score.

The constant-velocity Kalman state is `[px, py, vx, vy]`, with positions normalized by the image diagonal. The transition and continuous white-acceleration covariance use the actual elapsed time `dt`:

$$
F=\begin{bmatrix}I_2&dt I_2\\0&I_2\end{bmatrix},\qquad
Q=\sigma_a^2\begin{bmatrix}dt^3 I_2/3&dt^2 I_2/2\\dt^2 I_2/2&dt I_2\end{bmatrix}.
$$

The measurement matrix is `H = [I₂ 0]`, with `R = σz² I₂`. Initialize with zero velocity and use the Joseph covariance update. For innovation `e = z − Hx_pred` and covariance `S`, the squared Mahalanobis gate is `eᵀ S⁻¹ e ≤ 11.83`. Within the gate, prefer more distinct detection sources, then smaller Mahalanobis distance. Initialize/reacquire by largest source count, breaking ties by proximity to the shooter when available. Reinitialize after a timeout; source agreement is a heuristic, not independent model confidence (the ROI and full-frame YOLO11m share weights).

| Tracking parameter | Default |
| --- | ---: |
| Hoop center gate / image diagonal | 0.02724 (60 px at 1920 × 1080) |
| Hoop median window / fallback | 5/30 s each |
| Ball duplicate IoU / normalized center distance / size ratio | 0.50 / 0.40 / 0.60 |
| Ball observation timeout | 10/30 s |
| Measurement standard deviation | 0.003 |
| Acceleration noise | 1.0 |
| Initial velocity standard deviation | 0.8 |

### Observation preservation and downstream refinement

![Raw ball candidates, temporal association and observed versus missing output](../stage1_pipeline/diagrams/output_tracking_evidence.svg)

**Important:** the exported ball box is the selected observed merged box, not a Kalman prediction. A missing or rejected ball has a null box. Predictions are diagnostic only, so Phase 4 does not mistake fabricated motion for shot evidence. Likewise, a hoop fallback is a recently retained smoothed box, not a new detection.

Phase 3 deliberately reduces multiple detector candidates to one selected observation per object and frame. It does not overwrite the Phase 2 raw cache. This separates detection evidence from association decisions: a downstream method can revisit the alternative **retained** ball boxes when the selected track is ambiguous, without repeating the three detector passes. It cannot recover a ball that none of the passes retained. The raw boxes have already been filtered by the detectors; they are not unfiltered neural-network predictions. Source agreement is not independent voting or a calibrated probability.

## 5. Phase 4 — Hybrid shot detection

![Phase 4 geometry and action fusion](diagrams/final_phase4.svg)

### 5.1 Geometry branch

For observed ball and hoop centers `b(t)` and `h(t)`, normalize Euclidean distance by image diagonal:

$$
d(t)=\frac{\|b(t)-h(t)\|_2}{\sqrt{W^2+H^2}}.
$$

Retain observations with `d(t) ≤ 0.030`. Group consecutive retained observations when their timestamp gap is at most **1.00 s**, allowing short gaps due to occlusion or the ball briefly leaving the region. Select the minimum-distance observation as the geometry anchor `tg`. The initial clip is `[tg − 3 s, tg + 2 s)`, clamped to the video duration.

This anchor represents a coarse near-hoop event in 2D. It is not necessarily the actual hoop arrival or release time and does not indicate Make/Miss.

### 5.2 Action branch

MViTv2-S (pretrained on Kinetics-400) scores the `shooting basketball` class over the entire frame. Each 2 s window samples 16 real frames using source timestamps; windows advance by 0.25 s, including an end-aligned window. Prefer distinct source frames; sparse windows may repeat real frames or be marked unavailable. A video shorter than the full context may have no action windows, but geometry detection can still run. Frames are aspect-fit to 160 × 288 with RGB128 padding and official normalization. The implementation adapts the attention grid/relative positions without retraining. Inference uses FP32 and batch size 1.

A score ≥ 0.67 marks a positive window. Consecutive positives form fragments; merge short score drops when the positive-center gap is ≤ 0.75 s, intervening scores are available, total support is ≤ 6 s and at most one geometry anchor lies within the expanded support. Each event retains its entire support and highest-scoring center. Scores describe windows, not calibrated per-frame probabilities.

### 5.3 Fusion and verification

1. Associate geometry anchors with action support expanded by **0.75 s** on either side. If multiple anchors match, partition positive windows by nearest eligible anchor whose initial geometry clip contains the window center; preserve unmatched runs.
2. Combine matched action support (padded by 0.50 s) with the geometry clip. Keep geometry-only and action-only evidence when no association exists. The output source is `both`, `geometry_only` or `action_only`.
3. Absorb an unmatched unsplit fragment only when its positive centers belong to one already action-supported geometry clip, intervening scores are available, the gap is ≤ 0.75 s and combined support is ≤ 6.25 s with exactly that anchor. Ambiguous fragments remain independent.
4. Annotate verification evidence. Normalize the shortest distance from the ball center to the person rectangle by person height (zero inside). Sustained separation ≥ 0.15 for ≥ 0.20 s, or a geometry anchor, is sufficient for `supported`; otherwise mark `uncertain`. Separately record whether near evidence ≤ 0.10 within the previous 1 s is followed by sustained separation, with observed intervals ≤ 0.15 s and no missing interval between the evidence. Do not reject candidates here.

The support-duration limits constrain grouping, not final clip length. Overlapping clips are allowed: overlap alone does not identify duplicates. This is why Phase 4 merges observations while Phase 5C compares estimated physical event times.

| Frozen Phase 4 parameter | Default |
| --- | ---: |
| Near-hoop distance / image diagonal | 0.030 |
| Geometry observation gap | **1.00 s** |
| Action fragment gap | 0.75 s |
| Geometry association margin | **0.75 s** |
| Geometry pre-/post-padding | 3.00 / 2.00 s |
| Action padding / maximum merged support | 0.50 / 6.00 s |
| Shooting score threshold | 0.67 |
| Action model input / frames / batch | 160 × 288 / 16 / 1 |
| Action window / stride | 2.00 / 0.25 s |
| Anchored fragment support extension | 0.25 s |
| Near-person / separation threshold | 0.10 / 0.15 |
| Sustained separation / max evidence gap / lookback | 0.20 / 0.15 / 1.00 s |

## 6. Phase 5 — Extraction, localization and final deduplication

### 6.1 Phase 5A — Clip extraction

![Source-aligned clip extraction and validation](diagrams/final_phase5a.svg)

Map each half-open candidate interval to source frames, decode the video and write active clips at original resolution with no spatial crop or frame resampling. Encode video-only H.264 using `libx264`, CRF 18, preset `fast`, microsecond time base. Re-decode to validate frame count, dimensions and timing (2 µs tolerance). Re-encoding is lossy, not bit-exact source pixels.

Each `frames.json` record maps `clip_frame_id` / `clip_timestamp` to `source_frame_id` / `source_timestamp` and contains person, hoop and ball records. This keeps tracking observations aligned with clip images.

### 6.2 Phase 5B — Keyframe estimation

![Release and pre-takeoff estimation](diagrams/final_phase5b.svg)

The target is the last grounded frame before the shooting jump (or a proxy for standing shots). Release is an auxiliary temporal reference. YOLO11m-Pose runs on available person ROIs throughout the clip; wrist and ankle keypoints are restored to source coordinates. Pose boxes match the tracked person by IoU ≥ 0.30; clipped person boxes are not treated as fully visible ground-point proxies.

**Release.** Search for a near-to-far transition of normalized ball-to-person box or nearest valid wrist distance. Require observed upward ball motion and adequate near/far samples on both sides; rank plausible transitions rather than selecting the farthest ball frame. For geometry-backed candidates, the coarse search is 2.5 to 0.20 s before the geometry anchor. For action-only candidates, use a ±1.5 s search around action peaks. Refine with local least squares, preferring a supported BBox-distance fit over a wrist-distance fit. When a BBox coarse transition exists, use its time as the center for both fits; otherwise the wrist fit uses its own coarse transition.

**Pre-takeoff.** Around estimated release, use upward motion of the BBox bottom and ankle elevation, normalized by clip-level median person height. Image y increases downward, so negating y makes upward motion positive. Align the two signals by the median offset on paired observations before combining them. Try combined, BBox and ankle signals in that order. The breakpoint cannot occur after release.

**Local physical change-point model.** Both events fit a continuous hinge to observed samples:

$$
y(t)=a+b(t-\tau)+c\max(0,t-\tau).
$$

Here `τ` is the candidate event time, `a` is the value at that time, `b` is the pre-event slope and `b+c` is the post-event slope. Search observed frame times as breakpoints, fit coefficients by least squares, and minimize residual sum of squares (RSS). Use the contiguous observed run nearest the coarse estimate, without bridging gaps longer than 0.12 s. Require at least 7 observations, at least 3 strictly on each side of the breakpoint, positive slope change and positive post-breakpoint slope. Compare the best admissible fit with a single line on the same samples. Accept only when the BIC improvement is positive:

$$
\Delta\mathrm{BIC}=n\log(\mathrm{RSS}_{\mathrm{line}}/\mathrm{RSS}_{\mathrm{hinge}})-2\log n>0.
$$

The 2 vs. 4 mean-parameter penalty includes the searched breakpoint; the common variance parameter cancels. The implementation applies a numerical RSS floor to avoid artificial evidence from floating-point roundoff. This Hard–Hard BIC rule is model selection, not a calibrated confidence probability or direct measurement of foot contact.

| Keyframe parameter | Default |
| --- | ---: |
| Pose image size / detection confidence / keypoint confidence | 640 / 0.25 / 0.30 |
| Person crop margin / matching IoU | 0.25 × height / 0.30 |
| Fully visible person box edge margin | 2 px |
| Geometry release lookback / exclusion before anchor | 2.50 / 0.20 s |
| Action-only search radius | 1.50 s |
| Coarse transition window (each side) / min samples | 0.18 s / 2 |
| Near-pre support / minimum post extent | 0.10 / 0.06 s |
| BBox near/far; wrist near/far | 0.10/0.15; 0.18/0.22 |
| Release fit window around coarse estimate | −0.40 to +0.20 s |
| Latest release breakpoint relative to coarse estimate | +0.05 s |
| Takeoff fit window around release | −0.65 to +0.12 s |
| Maximum gap within local fit | 0.12 s |
| Geometry anchor fallback offset | 1.03437 s before anchor |

**Fallback and ground point.** If a supported release fit is unavailable, use a coarse transition peak, calibrated geometry offset, action peak or clip midpoint, in order. If takeoff fitting or visibility fails, use the latest fully visible person frame at or before the relevant estimate (or release when no valid estimate exists). If none exists, use the release frame and a null point. A fallback release makes takeoff uncertain. The preferred location is `(mean ankle x, BBox bottom y)`; otherwise use BBox bottom center. The point is approximate and remains in original-image pixels. The release and pre-takeoff PNGs may coincide when fallback is necessary.

![Timing semantics for an exported shot](diagrams/final_timing_example.svg)

*Actual timestamps and frame references from `session_01`, exported shot 1. The event anchor is not the release; the earlier pre-takeoff point is the intended source for court projection.*

### 6.3 Phase 5C — Dual-anchor temporal NMS

![Reliability-aware dual-anchor NMS](diagrams/final_phase5c.svg)

An early Phase 4 anchor may be inaccurate or fragmented, so final deduplication compares the two estimates of actual shooting motion: release and pre-takeoff. It ranks candidates with any supported physical anchor first, then by supported release, supported takeoff, ground-point availability, both-branch evidence, clip duration and stable ID tie-break. A higher-ranked retained candidate may suppress a lower-ranked candidate if **either** anchor independently satisfies all conditions:

- The keeper's anchor is supported by an accepted change-point fit (not a proxy).
- The same-type anchor timestamps differ by **strictly less than 1.00 s**.
- Both timestamps lie within the intersection of the two half-open clip intervals.

The suppressed candidate may have a fallback anchor (`supported_suppresses_fallback`). Reliability from one anchor cannot justify a gap in the other. The greedy policy compares only retained keepers, so suppressed candidates cannot chain suppressions. Clips are never merged or extended; export preserves original identities and renumbers retained shots in chronological order.

| NMS setting | Final value |
| --- | --- |
| `anchor` | `dual` |
| `minimum_shot_interval_s` | 1.00 s (strict comparison) |
| `policy` | `supported_suppresses_fallback` |
| `require_shared_clip` | `true` |
| `clip_merging` | `false` |

### 6.4 Phase 5D — Portable export

![Portable export and manifest validation](diagrams/final_phase5d.svg)

Validate clip and keyframe provenance, decode the selected reference frame (default source frame 0), copy retained assets into a staging folder, rebase all paths and publish only after validation. The manifest records the source SHA-256, asset hashes, configuration, NMS decisions and final shot records. `run.json` retains model/module hashes, device, timings and completion/failure status. Validation checks consistency and file integrity, not semantic shot correctness.

![Final session 01 estimated shooting locations](diagrams/final_session01_locations.png)

*Actual Notebook 06 reference image with estimated image-space ground points. Projection onto a court plane is a Stage 2 task.*

## 7. Design selection and validation

The algorithm was selected using four development sessions (47 attempts). The two final held-out sessions (41 attempts) were excluded from the final parameter-selection experiments. Earlier unlabeled pipeline outputs had been inspected; the held-out evaluation is limited to these two recordings.

### 7.1 Why Fixed Moderate and late NMS?

The original Phase 4 gap/margin were 0.75/0.50 s. Fixed Moderate changes only these to 1.00/0.75 s; it retains diagonal normalization and minimum-distance anchors. The last development ablation found:

| Phase 4 / Phase 5C | TP / FP / FN | Event F1 | Release-tolerant F1 |
| --- | ---: | ---: | ---: |
| Original / off | 47 / 12 / 0 | 88.68% | 88.68% |
| Original / on | 47 / 2 / 0 | 97.92% | 97.92% |
| Hoop Moderate / off | 47 / 2 / 0 | 97.92% | 95.83% |
| Hoop Moderate / on | 47 / 0 / 0 | 100% | 97.87% |
| **Fixed Moderate / on** | **47 / 0 / 0** | **100%** | **100%** |

Hoop Moderate (1.5 × median hoop width) was stronger in Phase 4-only synthetic perturbations, but merged away a better release-search anchor in one development case. Fixed Moderate preserved that candidate until NMS could choose based on supported physical evidence. It was selected for the simpler geometry and better end-to-end release matching. Synthetic cache perturbations test missing observations, noise and scale changes, not independent footage. More complex hybrid anchor ranking and early geometry-anchor NMS were not retained.

### 7.2 Final production evaluation

All six original videos were processed from scratch with the final package. Notebook 06 validated 446 assets across six sessions.

| Split | Attempts | TP / FP / FN | Precision / Recall / F1 | Full clip coverage |
| --- | ---: | ---: | ---: | ---: |
| Development | 47 | 47 / 0 / 0 | 100% / 100% / 100% | 47/47 |
| Held-out | 41 | 40 / 1 / 1 | 97.56% / 97.56% / 97.56% | 38/41 |
| Overall | 88 | 87 / 1 / 1 | 98.86% / 98.86% / 98.86% | 85/88 |

One-to-one event-anchor matching uses annotated shot intervals; strict and ±0.5 s tolerant matching yield the same counts. Release matching with ±0.5 s tolerance also yields the same counts. NMS reduced 92 candidates to 88. The final pipeline run and final Notebook 06 evaluation are distinct from the cache-based ablation. The final reported precision and recall use micro-aggregation across attempts, not an unweighted average of session scores. All 88 have a ground point, but 11 are marked uncertain. On 21 manually localized development shots, the release and pre-takeoff MAEs are 0.90 and 2.38 frames, respectively; mean Euclidean ground-point error is 11.72 px. These are not held-out keyframe measurements.

![Actual session 03-2 annotated intervals and detected anchors](diagrams/final_session03_2_timeline.png)

*Actual Notebook 06 timeline for the held-out session `session_03-2`, which contains one missed attempt. Full interval coverage and detection are separate metrics.*

See [STAGE1_RESULTS.md](STAGE1_RESULTS.md) for session-level results, uncertainty IDs, runtime and review cases. Do not tune the frozen pipeline to these held-out errors.

## 8. Output contract and schemas

The portable schema below is implemented in production. The [production README](../stage1_pipeline/README.md) provides the quick start and practical output/reuse guide.

### 8.1 Directory layout and coordinate conventions

![Session output branches into full intermediate evidence and the portable Stage 2 handoff](../stage1_pipeline/diagrams/output_split.svg)

The two-directory architecture is intentional. `stage1_intermediate/` preserves working evidence, pre-NMS artifacts and execution provenance; `stage1_output/` publishes a self-contained contract for the retained candidates. The latter can be copied independently of the source video, models and intermediate files. This allows Stage 2 to begin immediately without coupling its implementation to the internals of Stage 1.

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
│   ├── keyframes/
│   │   ├── keyframe_summary.json
│   │   └── shots/shot_001/{release_frame.png,shot_frame.png,keyframes.json}
│   └── deduplication_summary.json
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

- Source frame IDs (`frame_id`, `source_frame_id`) are zero-based decoded source IDs; `clip_frame_id` is zero-based within a clip. Event, candidate and shot IDs start at 1 and are local to their respective lists. Final shot IDs enumerate retained candidates, not verified attempts. `original_shot_id` identifies the pre-NMS extracted shot; `candidate_id` identifies its Phase 4 event. IDs are session-local.
- `timestamp` in Phase 1–4 and `source_timestamp` in Phase 5 are seconds relative to the first source frame. `clip_timestamp` is relative to the first clip frame. Use sidecar mapping rather than nominal FPS.
- Boxes are `[x1, y1, x2, y2]`; points are `[x,y]` in original-image pixels, origin top-left, x right, y down. No ROI/model-space coordinates or court-plane points are exported.
- Shared `metadata`: `source_video` (filename), `width`, `height`, `fps`, `total_frames`, `duration_seconds`, `codec`; container timing/count fields may be null. Missing observations use JSON `null` or empty detection lists, not fabricated zeros.

### 8.2 Intermediate schemas

Intermediate caches are **optional for normal Stage 2 consumption, but valuable for refinement**. They preserve evidence that is not included in the compact final handoff. This supports reproducibility, traceability, local correction and computational reuse without requiring a downstream consumer to depend on the entire processing history.

| Evidence / artifact | Intermediate | Final handoff |
| --- | :---: | :---: |
| Filtered raw detection candidates over the entire video | Yes | No |
| Full-video selected person, ball and hoop tracking | Yes | No |
| Tracking within retained clips | Yes | Yes (`frames.json`) |
| Full MViTv2-S action timeline | Yes | No |
| Complete geometry/action events, partitions and fusion records | Yes | No |
| Phase 4 verification for retained shots | Yes | Yes |
| Pre-NMS clips and keyframes, including suppressed candidates | Yes | Retained only |
| Selected release/pre-takeoff estimates, ground points and fit diagnostics | Yes | Retained only |
| NMS retained/suppressed decisions | Yes | Yes |
| Full run timings and model/module provenance | Yes | Partial configuration only |
| Full per-frame pose keypoint arrays | Not saved | Not saved |

**Design rationale.** Preserve expensive model outputs before reducing them to selected tracks and retained shot candidates, rather than require a downstream user to rerun the entire pipeline. `raw_detections.json` supports local reassociation; `tracked_detections.json` supplies context beyond clip boundaries; `action_timeline.json` supplies shooting-action evidence, not Make/Miss probabilities; `shot_candidates.json` and the pre-NMS assets explain the origins of each retained or suppressed candidate. Extending an analysis window beyond the exported clip requires the original MP4 for additional image pixels. Full pose trajectories require new pose inference because only selected estimates and fit diagnostics are persisted. The intermediate schemas below document these interfaces; the [production reuse guide](../stage1_pipeline/README.md#6-intermediate-data-and-reuse-opportunities) gives practical use cases.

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
| 5C `deduplicate_shots()` | `deduplication_summary.json` | Algorithm, configuration, original/retained/suppressed counts, retained ID mapping, suppression decisions |
| 5D `run_pipeline()` | `run.json` | `schema_version`, `status`, `metadata`, `source_sha256`, device/reference settings, model/module hashes, `stages`, completion summary or failure details |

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

**Phase 5A extraction summary.** Each `shots[]` record contains `shot_id`, `candidate_id`, `source`, `peak_time`, `clip_start_time`, `clip_end_time`, `clip_frame_count`, `clip_path`, `frames_path`, `first_source_frame_id`, `last_source_frame_id`, `first_source_timestamp`, `last_source_timestamp`, and `max_timestamp_error_seconds`. Paths in this intermediate summary are relative to the extraction directory. Phase 5B uses the same candidate IDs; its summary has the keyframe record described in Section 8.4 (before final NMS renumbering, so no `original_shot_id`).

</details>

### 8.3 Final manifest schema

![Manifest schema relationships](diagrams/final_manifest_schema.svg)

This is the **entry point for Stage 2**; load the assets it references. All artifact paths, including paths in individual `keyframes.json`, are relative to the directory containing the manifest. No absolute machine paths or dependency on intermediates are required for downstream consumption. The source hash and metadata identify the original video without requiring it to remain accessible.

| Top-level field | Meaning |
|---|---|
| `schema_version` | `"1.0"` (string) |
| `metadata`, `source_sha256` | Source metadata and source file hash |
| `reference_frame` | `{path, source_frame_id, source_timestamp}`; required original-resolution calibration image |
| `coordinate_system` | `{origin:"top_left", x:"right", y:"down", units:"pixels", width, height}` |
| `path_base` | Literal string `directory containing stage1_manifest.json` |
| `configuration` | `shot_detection`, `extraction`, `keyframes`, `deduplication`; records actual thresholds, encoder, pose hash, BIC policy and NMS settings |
| `deduplication` | Full NMS decision record: settings, counts, retained mapping and suppressed candidates |
| `summary` | `shots`, `localized`, `uncertain`, `unavailable`; localized counts all non-null points, including uncertain ones |
| `shots` | One record per retained candidate, described below |
| `artifact_sha256` | Mapping of relative asset paths to SHA-256 digests (reference + five assets per shot; manifest excluded) |

**Shot record (complete field inventory).** All fields below belong to each element of `shots`, not to the top-level manifest. Frame references are objects; point coordinates are a two-number array or JSON `null`.

| Fields | Meaning |
|---|---|
| `shot_id`, `original_shot_id`, `candidate_id`, `source`, `peak_time` | Final session-local ID, original extracted shot ID, Phase 4 event ID, evidence source and event anchor |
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

The `deduplication` object records `algorithm`, `enabled`, `anchor`, `minimum_shot_interval_s`, `policy`, `require_shared_clip`, `clip_merging`, `original_count`, `retained_count`, `suppressed_count`, `retained`, and `suppressed`. Retained entries contain `original_shot_id`, `candidate_id`, `shot_id`. Suppressed entries identify the original candidate and keeper (`shot_id`, `kept_shot_id`, `candidate_id`, `kept_candidate_id`, `kept_exported_shot_id`), eligible anchors, trigger, gaps, support flags, methods, time ranges and reason. The recorded union is diagnostic only: clips are not merged. Inside `suppressed`, `shot_id` and `kept_shot_id` are **original** IDs; `kept_exported_shot_id` is the new final ID. Suppressed clips remain only in the intermediate extraction/keyframe folders, not in the portable output.

Example `shots[]` excerpt from the final `session_01` manifest (other fields omitted):

```json
{
  "shot_id": 1,
  "original_shot_id": 1,
  "candidate_id": 1,
  "source": "both",
  "peak_time": 1.7017,
  "clip_path": "shots/shot_001/clip.mp4",
  "frames_path": "shots/shot_001/frames.json",
  "release_frame_path": "shots/shot_001/release_frame.png",
  "shot_frame_path": "shots/shot_001/shot_frame.png",
  "keyframes_path": "shots/shot_001/keyframes.json",
  "release": {
    "clip_frame_id": 18,
    "clip_timestamp": 0.6006,
    "source_frame_id": 18,
    "source_timestamp": 0.6006
  },
  "keyframe": {
    "clip_frame_id": 11,
    "clip_timestamp": 0.367033,
    "source_frame_id": 11,
    "source_timestamp": 0.3670333333333333
  },
  "ground_contact_point": [
    142.04321670532227,
    712.065673828125
  ],
  "release_reliability": "supported",
  "keyframe_reliability": "supported",
  "localization_status": "estimated"
}
```

### 8.4 Frame and keyframe sidecars

**Frame sidecar (`frames.json`).** Top-level `shot_id` and `frames`; each record has `clip_frame_id`, `clip_timestamp`, `source_frame_id`, `source_timestamp`, `person`, `hoop`, `ball`. The last three reuse Phase 3 structures, including source-relative nested ball IDs/times. `clip_frame_count` equals the number of sidecar records and decoded clip frames. Original-resolution keyframe PNGs are lossless copies of the *decoded re-encoded clip*, with no overlays; the reference PNG comes directly from the source decode.

<details>
<summary>Detailed keyframe diagnostics and method enums</summary>

`release_method`: `bbox_change_point`, `wrist_change_point`, `bbox_transition_peak`, `wrist_transition_peak`, `geometry_anchor_offset_fallback`, `action_peak_proxy`, `clip_midpoint_proxy`. `keyframe_method`: `combined_change_point`, `bbox_change_point`, `ankle_change_point`, `earlier_visible_person_proxy`, `release_frame_proxy`.

**Keyframe sidecar (`keyframes.json`).** Contains final/original shot IDs and candidate ID, frame references (including `nominal_keyframe`), point, method/reliability/status fields, three relative paths, `raw_release_fit`, `raw_takeoff_fit`, `person_observation_gap_s`, `diagnostics`, `pose_frames`, `matched_pose_frames`, and `timing_seconds` (`pose`, `estimation`, `image_export`). Despite its historical name, `person_observation_gap_s` is the release-to-keyframe elapsed time, not a missing-data gap. Diagnostics include BBox/wrist release fits, combined/BBox/ankle takeoff fits, selected ΔBIC values, and each available fit's clip-index support, coefficients, slopes, RSS, observation count, timestamp bracket and maximum observed gap. Per-frame pose tensors are not persisted.

</details>

### 8.5 Stage 2 consumption

![Intended Stage 2 data flow](diagrams/final_stage2_handoff.svg)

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

For a stable camera, estimate one image-to-court homography per session from the reference frame; apply it to the original-image ground point (homogeneous coordinates `[x, y, 1]`, followed by division by the third component). If the calibration uses a resized image, transform the point into that coordinate system first, or use the corresponding original-resolution homography. Do not treat `supported`/`estimated` as ground truth. Preserve attempts with missing points for outcome counting, flag uncertain estimates, and never use the hoop anchor or release image as a substitute for the estimated shooting location. Candidate validity and Make/Miss remain Stage 2 responsibilities.

#### Reuse and refinement policy

![Four levels of downstream reuse and refinement](../stage1_pipeline/diagrams/output_refinement.svg)

Stage 1 and Stage 2 have different objectives. Stage 1 identifies attempts and approximate image-space locations; Stage 2 verifies attempts, classifies outcomes and projects locations into the court plane. Existing tracking was optimized for the former task, so it is a useful starting point rather than a guarantee of precise rim-crossing evidence for the latter. Ball-to-hoop overlap in 2D does not establish a made basket.

Start with the portable handoff. If a result is ambiguous, inspect the intermediate evidence and refine association or analysis locally using source frame IDs and timestamps. Run additional inference only if the necessary evidence or features are absent (for example, a missed ball near the rim, a finer rim boundary or a full wrist trajectory). Repeating identical inference does not inherently improve accuracy; a different detector, effective resolution or task-specific algorithm must be evaluated. Store downstream refinements separately and retain the frozen Stage 1 baseline. See the [production guide](../stage1_pipeline/README.md#8-when-to-rerun-inference) for task-specific recommendations.

After moving or copying the output directory, validate it without loading models:

```bash
python -m stage1_pipeline.stage1_exporter \
    --validate-stage1-output outputs/session_01/stage1_output
```

Validation checks contained relative paths, hash inventory, file existence, PNG dimensions, shot/keyframe IDs, sidecar timestamp consistency, point finiteness, shot/localized counts and NMS ID mappings. Notebook 06 additionally checks final run provenance, configuration and aggregate status counts. It does not independently re-decode MP4s or re-run inference; Phase 5A performs clip decode validation before export. The manifest is not a signed authenticity record.

## 9. Limitations and reproducibility

### Reproduction

Run the standalone package from the repository root as documented in the [production quick start](../stage1_pipeline/README.md). After processing all six raw videos, run [Notebook 06](notebooks/06_final_validation.ipynb) with `MODE = "final_production"`. It reads `outputs/<session>/stage1_output/` and evaluation annotations; the production package itself never reads annotations or development caches.

| Location under `stage1/` | Purpose |
| --- | --- |
| `notebooks/04_shot_detection.ipynb` | Hybrid detection analysis |
| `notebooks/05_shot_extraction.ipynb` | Extraction and localization development |
| `notebooks/06_final_validation.ipynb` | Final production validation |
| `test/test_phase4/` | Parameter comparisons, robustness and end-to-end ablation |
| `test/test_phase5/` | Extraction, keyframe, NMS and exporter tests |

Run the lightweight production checks from the repository root:

```bash
python stage1/test/test_phase5/test_shot_deduplicator.py
python stage1/test/test_phase5/test_stage1_exporter.py
```

Historical experiments are development evidence; they are not prerequisites for Stage 2 and may use earlier configurations. Keep final results separate from experimental output folders.

### Limitations

- Geometry can miss airballs or attempts with missing ball/hoop observations; action recognition can miss atypical shooting motions or generate false positives.
- Fixed clip padding may omit part of an attempt. Rapid consecutive attempts can be merged by temporal grouping or NMS.
- Pose and bounding-box motion approximate foot contact; standing shots, occlusion and edge-clipped people can require fallback. A supported fit does not guarantee correctness.
- Multi-player games, multiple target hoops, moving cameras and arbitrary viewpoints are outside the validated scope. Court-plane accuracy and Make/Miss belong to Stage 2.

## References

- Cheng et al., [OmniScorer: Real-Time Shot Spot Analysis for Court View Basketball Videos](https://doi.org/10.1145/3595916.3626349), ACM Multimedia Asia 2023 — shot-location design inspiration.
- Li et al., [MViTv2: Improved Multiscale Vision Transformers for Classification and Detection](https://arxiv.org/abs/2112.01526), CVPR 2022.
- [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) and [AI-Basketball-Shot-Detection-Tracker](https://github.com/avishah3/AI-Basketball-Shot-Detection-Tracker) — pretrained detection/pose models and basketball checkpoint source.
- Kalman, [A New Approach to Linear Filtering and Prediction Problems](https://doi.org/10.1115/1.3662552), 1960 — recursive state estimation.
