# Stage 1 Pipeline

**Basketball Shot Tracker · CSCI 5561**

Stage 1 converts a basketball shooting-practice video into individual shot clips and estimated shooting locations in the original image. It is the frozen production package used to generate the final six-session dataset for Stage 2.

**Start here:** [Final results and known issues](../STAGE1_RESULTS.md) · [Algorithm design and schema reference](../stage1/README.md)

**Already have the final outputs?** Skip the inference steps and go directly to [Section 3](#3-output-and-stage-2-interface). Stage 2 does not need to run Stage 1 again.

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
python -m pip install -r requirements.txt
python -m stage1_pipeline.stage1_exporter --help
```

The production dependencies are PyAV (with `libx264`), NumPy, OpenCV, PyTorch, Torchvision and Ultralytics. The three YOLO checkpoints must be in `stage1_pipeline/models/` or a directory supplied with `--model-dir`:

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

### Validate an existing output

```bash
python -m stage1_pipeline.stage1_exporter \
    --validate-stage1-output outputs/session_01/stage1_output
```

This checks the handoff structure, hashes and frame references without running inference. It does not independently re-decode clips or measure shot accuracy. The same validator is available through the alias `--validate-stage2`. For annotated evaluation, use [Notebook 06](../stage1/notebooks/06_final_validation.ipynb) with `MODE = "final_production"` after processing all six videos.

## 3. Output and Stage 2 interface

```text
outputs/<session>/
├── stage1_intermediate/          # Diagnostics and pre-NMS artifacts
│   ├── run.json
│   ├── raw_detections.json
│   ├── tracked_detections.json
│   ├── action_timeline.json
│   ├── shot_candidates.json
│   ├── extraction/
│   ├── keyframes/
│   └── deduplication_summary.json
└── stage1_output/                # Stage 2 input (portable)
    ├── stage1_manifest.json
    ├── reference_frame.png
    └── shots/
        └── shot_001/
            ├── clip.mp4
            ├── frames.json
            ├── release_frame.png
            ├── shot_frame.png
            └── keyframes.json
```

**Load `stage1_manifest.json` first (schema 1.0).** For the full manifest and sidecar field inventory, see the [technical schema reference](../stage1/README.md#83-final-manifest-schema). Its paths are relative to the manifest directory. Stage 2 only needs the complete `stage1_output/` directory; no raw videos, model weights or intermediates are needed to consume it.

| Field / asset | How to use it |
| --- | --- |
| `reference_frame.path` | Calibrate the court using the original-resolution reference image. |
| `shots` | Iterate over the retained candidates, not guessed filenames. |
| `shot_id`, `candidate_id`, `original_shot_id` | Final session-local ID and pre-NMS provenance. |
| `clip_path`, `frames_path` | Video and aligned person, ball and hoop observations for outcome classification. |
| `release`, `release_frame_path` | Estimated release time and corresponding image. |
| `keyframe`, `shot_frame_path` | Estimated last grounded/pre-takeoff frame or fallback. |
| `ground_contact_point` | Approximate `[x, y]` shooting location to project with homography. May be null. |
| `localization_status`, `release_reliability`, `keyframe_reliability` | Reliability flags; review uncertain estimates rather than blindly dropping them. |

```python
import json
from pathlib import Path

root = Path("outputs/session_01/stage1_output")
manifest = json.loads((root / "stage1_manifest.json").read_text())
reference = root / manifest["reference_frame"]["path"]

for shot in manifest["shots"]:
    clip = root / shot["clip_path"]
    frames = json.loads((root / shot["frames_path"]).read_text())["frames"]
    point = shot["ground_contact_point"]
    print(shot["shot_id"], clip, point, shot["localization_status"])
```

For Stage 2, first calibrate the court with `reference`, classify valid attempts using `clip` and `frames`, and project each usable `point` into court coordinates. Keep outcome and localization uncertainty separate; a missing or uncertain point is not a missed shot.

![Stage 2 handoff flow](../stage1/diagrams/final_stage2_handoff.svg)

Coordinates are original-image pixels (top-left origin, x right, y down); bounding boxes use `[x1, y1, x2, y2]`. Frame IDs are zero-based. Use `source_frame_id` and `source_timestamp` for original-video alignment, not clip-local indices or final shot IDs. `peak_time` is a coarse detection anchor, **not** release time. Use `(session, shot_id)` as a cross-session identifier. `shot_id` is renumbered after NMS; do not join it directly to a manual log row number. Use source time and provenance for matching.

![Actual reference frame and estimated image-space shot locations from session 01](../stage1/diagrams/final_session01_locations.png)

*Actual Notebook 06 output. These points are in image coordinates, not a calibrated court chart.*

## 4. Final results at a glance

| Metric | Development (4 videos) | Held-out (2 videos) | Overall |
| --- | ---: | ---: | ---: |
| Manual attempts | 47 | 41 | 88 |
| TP / FP / FN | 47 / 0 / 0 | 40 / 1 / 1 | 87 / 1 / 1 |
| Detection F1 | 100% | 97.56% | 98.86% |
| Full clip coverage | 47/47 | 38/41 | 85/88 |

All 88 exported candidates have a ground point (77 estimated, 11 uncertain). The equal totals of 88 manual attempts and 88 candidates conceal one false positive and one missed attempt. Availability is not localization accuracy. On 21 manually annotated shots from two development videos, release MAE is 0.90 frames, pre-takeoff MAE is 2.38 frames, and mean image-space ground error is 11.72 px. These are not held-out localization accuracy measurements.

Before building the final chart, review the false positive in `session_03`, the missed attempt and two partial clips in `session_03-2`, and the uncertain locations. See [STAGE1_RESULTS.md](../STAGE1_RESULTS.md) for exact IDs and limitations. The held-out split was excluded from the final parameter-selection experiments, although earlier unlabeled outputs were inspected. Do not use its annotations to tune Stage 1 after evaluation.

## 5. Troubleshooting

- Missing checkpoint: verify `stage1_pipeline/models/` or `--model-dir`.
- Existing output path: choose a new path; automatic resume is not implemented.
- Failed execution: inspect `stage1_intermediate/run.json` for status, timing and the last completed phase.
- Inference-time YOLO NMS warnings refer to box suppression, not Phase 5C shot deduplication. Check output validation and detection quality if warnings recur.

For internals, model choices, thresholds and validation rationale, read the [Stage 1 design README](../stage1/README.md).
