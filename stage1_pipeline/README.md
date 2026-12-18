# Stage 1 Pipeline

**Basketball Shot Tracker · CSCI 5561**

Stage 1 converts a basketball shooting-practice video into individual shot clips, aligned object tracking records and estimated shooting locations in the original image. This is the frozen production package used to generate the six-session dataset for Stage 2.

**Choose a starting point:**

- **Already have the outputs?** Go to [Output structure](#3-output-structure), [Stage 2 interface](#4-final-output-the-stage-2-interface) and [Recommended Stage 2 workflow](#7-recommended-stage-2-workflow). The portable handoff contains the clips and tracking evidence; you do not need to repeat Stage 1 inference to consume it.
- **Need to process a new video?** Follow the [Quick start](#2-quick-start).
- **Need to improve a particular result?** See [Intermediate data and reuse opportunities](#6-intermediate-data-and-reuse-opportunities) and [When to rerun inference](#8-when-to-rerun-inference).

**Related documentation:** [Final results and known issues](../stage1/STAGE1_RESULTS.md) · [Technical design and complete schemas](../stage1/README.md)

## Contents

- [1. What the pipeline does](#1-what-the-pipeline-does)
- [2. Quick start](#2-quick-start)
- [3. Output structure](#3-output-structure)
- [4. Final output: the Stage 2 interface](#4-final-output-the-stage-2-interface)
- [5. Per-frame tracking data](#5-per-frame-tracking-data)
- [6. Intermediate data and reuse opportunities](#6-intermediate-data-and-reuse-opportunities)
- [7. Recommended Stage 2 workflow](#7-recommended-stage-2-workflow)
- [8. When to rerun inference](#8-when-to-rerun-inference)
- [9. Final results at a glance](#9-final-results-at-a-glance)
- [10. Validation, retention and troubleshooting](#10-validation-retention-and-troubleshooting)

## 1. What the pipeline does

![Stage 1 pipeline flowchart](../stage1/diagrams/final_overview.svg)

- Detects and tracks the shooter, ball and hoop using pretrained YOLO models and temporal association.
- Combines ball-to-hoop geometry with MViTv2-S shooting-action recognition to find possible attempts, including misses.
- Extracts clips and estimates release, pre-takeoff and an image-space ground contact point. Removes duplicate candidates with temporal NMS.
- Exports a portable, validated dataset for Stage 2.

**Input assumptions:** a nominally fixed camera, continuous footage (no cuts), one shooter, one active ball and one target hoop. Stage 1 does not classify Make/Miss, calibrate the court or generate court-plane coordinates. These are Stage 2 tasks.

## 2. Quick start

Run from the project root, with the project Python environment active (validated using Python 3.12 and Apple Silicon/MPS).

```bash
python -m pip install -r stage1/requirements.txt
python -m stage1_pipeline.stage1_exporter --help
```

The production dependencies are PyAV (with `libx264`), NumPy, OpenCV, PyTorch, Torchvision and Ultralytics. When copying this exporter outside the repository, pass the checkpoint directory with `--model-dir`. The three YOLO checkpoints must be in `tracker_pipeline/models/` or a directory supplied with `--model-dir`:

| Model | Purpose |
| --- | --- |
| `yolo11m.pt` | Shooter and complementary ball detections |
| `basketball_yolov8.pt` | Basketball-specific ball and hoop detection |
| `yolo11m-pose.pt` | Wrist and ankle keypoints |
| MViTv2-S (Kinetics-400) | Action recognition; Torchvision downloads/caches weights if necessary |

No training, manual labels, development modules or test scripts are required to run the production package.

### Run one video

```bash
python -m stage1_pipeline.stage1_exporter \
    --input data/raw/session_01.mp4 \
    --output outputs/session_01 \
    --device mps
```

### Run all six videos

```bash
for name in session_01 session_01-2 session_02 session_02-2 session_03 session_03-2; do
    python -m stage1_pipeline.stage1_exporter \
        --input "data/raw/$name.mp4" \
        --output "outputs/$name" \
        --device mps || break
done
```

The per-video output directory must not exist. Move previous outputs elsewhere or choose a new path before rerunning. If no device is specified, choose CUDA if available, otherwise MPS if available, otherwise CPU. This is device selection, not automatic recovery from a failed inference run. Use `--reference-frame-id N` to choose a different zero-based source reference frame (default: 0). Deduplication is enabled by default; `--no-deduplication` is for ablation only.

To verify an existing handoff without inference, see [Section 10](#10-validation-retention-and-troubleshooting).

## 3. Output structure

![A session output splits into intermediate artifacts and the portable Stage 2 handoff](diagrams/output_split.svg)

Each input video has its own output directory. The final output contains only the candidates retained after Phase 5C dual-anchor temporal non-maximum suppression (NMS). The intermediate directory retains the evidence and artifacts used to produce them, including candidates later suppressed by NMS.

```text
outputs/<session>/
├── stage1_intermediate/
│   ├── run.json
│   ├── raw_detections.json
│   ├── tracked_detections.json
│   ├── action_timeline.json
│   ├── shot_candidates.json
│   ├── extraction/
│   │   ├── extraction_summary.json
│   │   └── shots/shot_001/
│   │       ├── clip.mp4
│   │       └── frames.json
│   ├── keyframes/
│   │   ├── keyframe_summary.json
│   │   └── shots/shot_001/
│   │       ├── release_frame.png
│   │       ├── shot_frame.png
│   │       └── keyframes.json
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

Copy or move the **entire** `stage1_output/` directory as a unit. All final artifact paths are relative to the directory containing the manifest, including paths inside `keyframes.json`. Neither the original MP4 nor intermediate caches nor pretrained weights are required to read the final handoff. Original video access is needed for analysis outside the exported clips or for new source-video inference.

## 4. Final output: the Stage 2 interface

### Session-level files

| File | Content and intended use |
| --- | --- |
| `stage1_manifest.json` | Schema version, source identity and dimensions, reference image, configuration, all retained shot records, NMS decisions, and asset SHA-256 inventory. Load this first. |
| `reference_frame.png` | Original-resolution reference image decoded from the source video. Use for court detection and calibration, assuming a stable camera. |

### Files per retained shot

| File | Content | Typical Stage 2 use |
| --- | --- | --- |
| `clip.mp4` | Original-resolution, video-only H.264 clip; no overlays or frame resampling | Visual outcome analysis, additional local detection |
| `frames.json` | Source-aligned person, ball and hoop records for every clip frame | Ball trajectory, hoop-relative motion, observation quality |
| `release_frame.png` | Estimated release image | Identify the approximate beginning of the ball flight |
| `shot_frame.png` | Estimated pre-takeoff (last grounded) image or fallback | Review the shooting location |
| `keyframes.json` | Frame references, ground point, selected methods, reliability and fit diagnostics | Review localization or decide whether additional analysis is needed |

The clips are re-encoded, not bit-identical source frames. The two keyframe PNGs are decoded from those clips and preserve their resolution. The reference PNG comes from the source video.

### Essential manifest fields

The manifest uses schema version `1.0`. The following fields are the main integration interface; the [technical schema reference](../stage1/README.md#83-final-manifest-schema) lists the complete inventory.

| Field | Meaning |
| --- | --- |
| `metadata`, `coordinate_system`, `source_sha256` | Original image dimensions, source identity and coordinate conventions |
| `reference_frame.path` | Path to the calibration image |
| `shots[]` | One record per retained candidate; not a ground-truth list |
| `shots[].shot_id` | Final session-local ID, renumbered after NMS |
| `shots[].original_shot_id`, `candidate_id` | Pre-NMS extracted-shot ID and Phase 4 candidate ID |
| `shots[].source` | `both`, `geometry_only`, or `action_only` |
| `shots[].peak_time` | Coarse event anchor, not the physical release timestamp |
| `shots[].clip_start_time`, `clip_end_time` | Requested half-open source-time clip interval |
| `shots[].first_source_timestamp`, `last_source_timestamp` | Actual exported frame time range (inclusive endpoints) |
| `shots[].clip_path`, `frames_path`, `release_frame_path`, `shot_frame_path`, `keyframes_path` | Relative asset paths |
| `shots[].release`, `keyframe` | Release and pre-takeoff frame-reference objects |
| `shots[].ground_contact_point` | Estimated `[x, y]` in original-image pixels, or `null` |
| `shots[].release_reliability`, `keyframe_reliability`, `localization_status` | Evidence and localization flags; not calibrated confidence or outcome labels |
| `shots[].shot_detection_verification` | Phase 4 evidence diagnostics, not a Make/Miss decision |
| `deduplication`, `artifact_sha256` | NMS identity mappings and asset integrity information |

Use `(session_name, shot_id)` as the identity of a retained candidate. To trace a retained candidate to the intermediate extraction/keyframe folders, use `original_shot_id`. To locate its Phase 4 record, match `candidate_id` to the candidate's `event_id` in `shot_candidates.json`. Final IDs do not necessarily match annotation row numbers. Use `deduplication.retained` and `deduplication.suppressed` to trace NMS decisions; suppressed assets are available only in the intermediate directories.

### Time, frame and coordinate conventions

![Actual production example showing pre-takeoff, release and the geometry anchor on one clip](diagrams/output_timing.svg)

- All frame indices are zero-based. Shot and candidate IDs are one-based and local to the session/run.
- `source_frame_id` and `source_timestamp` refer to the original decoded video timeline. `clip_frame_id` and `clip_timestamp` refer to the exported clip. Use the stored timestamps rather than deriving time from nominal FPS, especially for variable-frame-rate inputs.
- `release` and `keyframe` each contain `clip_frame_id`, `clip_timestamp`, `source_frame_id`, and `source_timestamp`. The event anchor may describe the ball approaching the hoop or the strongest shooting-action window; it is not the release frame.
- Bounding boxes are `[x1, y1, x2, y2]` in original-image pixels. The origin is the upper left; x increases rightward, y downward. `ground_contact_point` is a point on the estimated court contact plane in the **image**, not a rectified court coordinate.
- For an image-to-court homography, transform the ground point, not the ball center or the hoop anchor. If the calibration image is resized or cropped, apply the corresponding coordinate transformation before projection. A court-plane homography does not reconstruct the 3D position of an airborne ball.

### Interpreting reliability

| Field / value | Interpretation |
| --- | --- |
| `release_reliability: supported` | Release estimator has supporting evidence according to its own rules. |
| `keyframe_reliability: supported` | The selected pre-takeoff estimate has supporting evidence. |
| `localization_status: estimated` | A point was produced with supported localization. |
| `localization_status: uncertain` | A point exists but some localization evidence is insufficient or a fallback was used. |
| `localization_status: unavailable` | No usable ground point was produced; the point is `null`. |

Do not discard uncertain candidates automatically. An uncertain location can still have a valid shot outcome, and supported estimates can still be wrong. Keep shot validity, Make/Miss classification and location reliability separate. Stage 1 does not supply Make/Miss ground truth, court lines, a homography or court-plane coordinates.

### Minimal Python reader (no inference)

Run from the project root. Reading metadata requires only the Python standard library; no model loading is involved.

```python
import json
from pathlib import Path

root = Path("outputs/session_01/stage1_output")
manifest = json.loads((root / "stage1_manifest.json").read_text())
assert manifest["schema_version"] == "1.0"
reference = root / manifest["reference_frame"]["path"]

for shot in manifest["shots"]:
    shot_id = shot["shot_id"]
    clip = root / shot["clip_path"]
    frames = json.loads((root / shot["frames_path"]).read_text())["frames"]
    assert len(frames) == shot["clip_frame_count"]
    keyframes = json.loads((root / shot["keyframes_path"]).read_text())
    point = shot["ground_contact_point"]
    release_time = shot["release"]["source_timestamp"]
    status = shot["localization_status"]
    print(shot_id, clip, release_time, point, status)
    # Stage 2: classify this candidate; project its point if usable.
```

## 5. Per-frame tracking data

`frames.json` is the most useful reusable data for outcome analysis. Its top-level fields are `shot_id` and `frames`. Every record in `frames` is aligned to one decoded clip frame, in chronological order:

| Field | Content |
| --- | --- |
| `clip_frame_id`, `clip_timestamp` | Index and time within this exported clip |
| `source_frame_id`, `source_timestamp` | Index and time in the original video |
| `person` | Selected person detection (`class`, `confidence`, `bbox`, `source`) or `null` |
| `hoop` | `bbox`, `raw_bbox`, `confidence`, `status` |
| `ball` | `frame_id`, `timestamp`, `bbox`, `status`, `sources`, `source_count`, `predicted_center`, `association_error`, `mahalanobis_sq` |

Nested `ball.frame_id` and `ball.timestamp` also refer to the source video. The hoop and ball records remain objects when observations are missing; inspect their `bbox` values. A hoop can have status `smoothed`, `fallback` or `missing`. A fallback hoop box is retained from recent history, not a new measurement.

### Observations versus predictions

![Three ball detection sources feed a tracker which returns a selected observation or null](diagrams/output_tracking_evidence.svg)

Phase 2 detects multiple ball candidates from three passes. Phase 3 merges compatible boxes and selects a candidate using temporal association and source agreement. It exports the selected **observed merged box**, not a predicted ball box.

| Ball field | Meaning / caveat |
| --- | --- |
| `bbox` | Selected observed merged box, or `null` |
| `status` | `initialized`, `tracked`, `missing`, or `rejected` |
| `sources`, `source_count` | Contributing detection sources and distinct source count; not calibrated probabilities or independent votes |
| `predicted_center` | Prior Kalman prediction in source-image pixels, when available |
| `association_error` | Accepted innovation magnitude in pixels, when available |
| `mahalanobis_sq` | Squared Mahalanobis gating distance, when available |

For outcome analysis, start with measured ball centers and available hoop boxes. A missing or rejected ball observation is not proof of a missed shot. Do not silently replace `null` with `predicted_center`; any interpolation or estimated trajectory should be explicitly labeled and handled as a Stage 2 inference. The hoop's smoothed/fallback box is useful for context but does not necessarily locate the precise rim opening.

```python
def center(bbox):
    if bbox is None:
        return None
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2, (y1 + y2) / 2)

def build_trajectory(frames):
    return [
        {
            "time": f["source_timestamp"],
            "ball_center": center(f["ball"]["bbox"]),
            "hoop_center": center(f["hoop"]["bbox"]),
            "ball_status": f["ball"]["status"],
            "hoop_status": f["hoop"]["status"],
        }
        for f in frames
    ]

# Call build_trajectory(frames) for each shot in the reader in Section 4.
```

The list intentionally preserves missing observations and irregular frame spacing. Stage 2 can analyze the ball relative to the hoop after release, but proximity or 2D overlap alone does not establish Make/Miss: a ball can pass in front of or behind the rim in the image.

## 6. Intermediate data and reuse opportunities

The final output is sufficient for ordinary Stage 2 consumption. Intermediate files are useful for debugging, revisiting candidate selection, or improving a specific outcome/localization result without repeating expensive inference.

| Data | Intermediate | Final output |
| --- | :---: | :---: |
| All retained raw detection candidates across the video | Yes | No |
| Full-video selected object tracking | Yes | No |
| Tracking for retained clip frames | Yes | Yes |
| Full MViTv2-S action timeline | Yes | No |
| Geometry/action events, partitions and fusion records | Yes | No |
| Phase 4 verification attached to retained candidates | Yes | Yes |
| Pre-NMS clips and keyframes, including suppressed candidates | Yes | No (suppressed assets) |
| Retained clips, keyframes and point estimates | Yes | Yes |
| Keyframe fitting diagnostics for retained candidates | Yes | Yes |
| NMS decision records | Yes | Yes |
| Full per-run timing and model/module provenance | Yes | No (partial configuration in manifest) |
| Full per-frame body pose keypoint arrays | Not saved | Not saved |

### `raw_detections.json` — alternative object evidence

Contains the entire video timeline with `frame_id`, `timestamp`, and lists `persons`, `primary_balls`, `fallback_balls`, `hoops`, `roi_balls`. Each detection contains `class`, `confidence`, `bbox`, and `source`. These are filtered model candidates, not all unfiltered network predictions. If the selected track appears incorrect or switches to another object near the basket, inspect the raw candidates in the affected time interval and rerank or associate them using local ball-to-hoop motion. This can recover existing evidence without rerunning YOLO. It cannot recover a ball never retained by any detector.

### `tracked_detections.json` — continuous video context

Contains selected person, hoop and ball records throughout the full original video, including frames outside retained clips. Use `source_frame_id` to align an exported clip with this cache. If a clip ends too early or starts too late, use the full-video tracking and original source MP4 to extend the analysis window locally, without redetecting the entire video. The original video is required for additional image pixels.

### `action_timeline.json` — shooting-action evidence

Contains all action windows, their timestamps, sampling metadata and MViTv2-S predictions, including shooting score when available. This can help assess whether an ambiguous candidate resembles a shooting action; it is not an outcome classifier. Avoid using the action score as a Make/Miss probability.

### `shot_candidates.json` — candidate construction and lineage

Contains geometry events, original/grouped action events, action partitions, temporal association, Phase 4 fragment deduplication and per-candidate verification. It explains why an attempt was proposed and which evidence contributed to it. It can help investigate an action-only false positive or an apparent duplicate.

### `extraction/`, `keyframes/`, `deduplication_summary.json` and `run.json`

- The extraction and keyframe folders contain **pre-NMS** candidate assets and their summaries. They are useful when inspecting a suppressed candidate or comparing alternative time references. They must not be iterated as the final shot list.
- `deduplication_summary.json` records retained/suppressed IDs, keeper references and NMS decisions; the same decision report is embedded in the final manifest. NMS selects existing clips, rather than merging or re-extracting them.
- `run.json` records source identity, device, model/module SHA-256 hashes, stage timings and execution status for reproducibility. It is not needed for ordinary Stage 2 processing.
- The pose estimator runs on person crops during Phase 5B, but full per-frame pose keypoint arrays are not persisted. `keyframes.json` contains selected estimates, method/reliability information, pose-frame counts and fit diagnostics. If a downstream task needs wrist/ankle trajectories or other pose features for every frame, run pose inference for the relevant clips.

## 7. Recommended Stage 2 workflow

![Reuse-first workflow for court localization and shot outcome analysis](diagrams/output_stage2_workflow.svg)

This is a proposed integration workflow, not a claim that Stage 2 algorithms are already implemented or validated.

1. Load the manifest and verify the output structure. Iterate over retained candidates.
2. Estimate court calibration from the session reference frame. Under a stable-camera assumption, reuse one image-to-court homography per session when valid.
3. Classify candidate validity and outcome using the clip, release timestamp, and available per-frame ball/hoop evidence. Use additional visual analysis if necessary. Keep unresolved cases explicit instead of treating them as misses.
4. Project each usable ground point to court coordinates, retaining its localization reliability. An attempt with a missing point can still contribute to outcome counts; it cannot be positioned reliably on the chart.
5. Combine the results using the session-local final shot IDs. Save Stage 2 estimates separately from the immutable Stage 1 handoff.

![Actual reference frame and estimated image-space shot locations from session 01](../stage1/diagrams/final_session01_locations.png)

*Actual Notebook 06 output. These points are in image coordinates, not a calibrated court chart.*

Before interpreting downstream counts, review [Section 9](#9-final-results-at-a-glance) and the [results report](../stage1/STAGE1_RESULTS.md) for known false positives, missed attempts, incomplete clips and uncertain localizations.

## 8. When to rerun inference

![Four levels of reuse: final outputs, intermediate evidence, local refinement and targeted inference](diagrams/output_refinement.svg)

Start with the final output and escalate only if an issue affects the downstream task. A missing observation or an uncertain localization is a reason to review evidence, not automatically to rerun an entire video. For the reasoning behind this separation of evidence and selected observations, see the [technical design](../stage1/README.md#82-intermediate-schemas).

| Stage 2 task | Recommended starting point | When additional processing is useful |
| --- | --- | --- |
| Shot attempts and clip boundaries | Final manifest and clips | Review questionable candidates or extend incomplete clips with source video and full tracking. |
| Ball tracking | Final `frames.json` | Reselect from raw detections if association fails; run targeted detection only if existing candidates are insufficient. |
| Hoop localization | Existing hoop boxes | Refine the rim geometry if the outcome method needs a more precise rim boundary. |
| Shooter and ground location | Existing person boxes, `shot_frame.png`, ground point | Refine uncertain locations or run pose inference if new features are required. |
| Release/pre-takeoff | Existing frame references and reliability | Revisit low-quality or unsupported estimates when they affect downstream results. |
| Court lines and homography | `reference_frame.png` | New calibration method required; Stage 1 does not provide a court transform. |
| Make/Miss classification | Clips, observed ball/hoop tracking and release | New classification logic/model may be needed; Stage 1 supplies evidence, not outcomes. |
| Full pose analysis | No complete saved pose arrays | Run pose inference only for the relevant frames or clips. |

**Reuse first, refine when necessary.** Repeating identical model inference with the same inputs, weights and parameters does not inherently improve accuracy. A different model, higher effective ball resolution in a hoop-centered crop, better local association or a task-specific classifier may improve outcomes, but these are hypotheses to evaluate, not guaranteed improvements. Inference on a re-encoded clip can also differ from inference on the original video; use the original source when exact source pixels are important.

On the recorded six-session run, Stage 1 took about 78 minutes, mostly object detection and action recognition. Consuming the final output avoids this repeat processing; Stage 2's own computation is additional. Do not change the frozen Stage 1 configuration to tune against held-out results.

## 9. Final results at a glance

| Metric | Development (4 videos) | Held-out (2 videos) | Overall |
| --- | ---: | ---: | ---: |
| Manual attempts | 47 | 41 | 88 |
| TP / FP / FN | 47 / 0 / 0 | 40 / 1 / 1 | 87 / 1 / 1 |
| Detection F1 | 100% | 97.56% | 98.86% |
| Full clip coverage | 47/47 | 38/41 | 85/88 |

All 88 exported candidates have a ground point (77 estimated, 11 uncertain). The equal totals of 88 manual attempts and 88 candidates conceal one false positive and one missed attempt. Availability is not localization accuracy. On 21 manually annotated shots from two development videos, release MAE is 0.90 frames, pre-takeoff MAE is 2.38 frames, and mean image-space ground error is 11.72 px. These are not held-out localization accuracy measurements.

Before building the final chart, review the false positive in `session_03`, the missed attempt and two partial clips in `session_03-2`, and the uncertain locations. See [STAGE1_RESULTS.md](../stage1/STAGE1_RESULTS.md) for exact IDs and limitations. The held-out split was excluded from the final parameter-selection experiments, although earlier unlabeled outputs were inspected. Do not use its annotations to tune Stage 1 after evaluation.

## 10. Validation, retention and troubleshooting

Validate a copied or moved final handoff from the project root:

```bash
python -m stage1_pipeline.stage1_exporter \
    --validate-stage1-output outputs/session_01/stage1_output
```

This checks structure, referenced assets, hashes, image dimensions and frame/ID consistency without running model inference. It does not measure detection accuracy or independently re-decode every clip; the extraction stage validated clip decoding during generation. The same validator is available through the alias `--validate-stage2`. For annotated evaluation, use [Notebook 06](../stage1/notebooks/06_final_validation.ipynb) with `MODE = "final_production"` after processing all six videos.

**Required for Stage 2:** keep each complete `stage1_output/` directory together with its manifest. **Recommended for development and debugging:** keep the current intermediate caches and original source videos accessible until the project is finished. Old pipeline output versions are not required for normal integration. Keep manual annotations for evaluation only; do not make them a production dependency.

The final handoff remains valid without intermediate files. When sharing data with a Stage 2 developer, provide the complete `stage1_output/` directories first; make the latest intermediate caches and original source videos available when refinement is needed. Preserve the original Stage 1 results if experimenting with new tracking, classification or localization methods, so improvements can be measured against a stable baseline.

### Troubleshooting

- Missing checkpoint: verify `tracker_pipeline/models/` or `--model-dir`.
- Existing output path: choose a new path; automatic resume is not implemented.
- Failed execution: inspect `stage1_intermediate/run.json` for status, timing and the last completed phase.
- Inference-time YOLO NMS warnings refer to box suppression, not Phase 5C shot deduplication. Check output validation and detection quality if warnings recur.

For internals, model choices, thresholds and validation rationale, read the [Stage 1 design README](../stage1/README.md).
