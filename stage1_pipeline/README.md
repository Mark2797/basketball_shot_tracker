# Stage 1 Pipeline

**Basketball Shot Tracker — CSCI 5561 Final Project**

This package is the frozen production implementation of Stage 1. It processes a continuous basketball shooting-practice video and exports shot candidates, video clips, release and pre-takeoff images, tracked observations, and estimated shooting locations in image coordinates. The output is ready for Stage 2 (shot validity, Make/Miss classification, court calibration and homography).

The pipeline is intended for nominally fixed-camera footage with one shooter, one active ball and one target hoop, without internal cuts. It preserves plausible attempts even when some observations are missing. It does not classify shot outcomes or produce a court-plane shot chart.

## 1. Pipeline Overview

```mermaid
flowchart TD
    V[Input video] --> P[Phase 1: Decode frames and timestamps]
    P --> D[Phase 2: YOLO object detection]
    D --> T[Phase 3: Merge and track observations]
    T --> G[Phase 4: Ball-to-hoop geometry]
    P --> A[Phase 4: MViTv2-S action recognition]
    G --> F[Group and fuse shot candidates]
    A --> F
    F --> X[Phase 5A: Extract clips and frame mappings]
    T --> X
    X --> K[Phase 5B: YOLO pose and local LS with Hard BIC]
    K --> E[Phase 5C: Validate and export]
    X --> E
    P --> E
    E --> O[stage1_output]
    O --> S[Stage 2]
    D -.-> I[stage1_intermediate]
    T -.-> I
    A -.-> I
    F -.-> I
    X -.-> I
    K -.-> I
```

Geometry and action recognition provide independent shot evidence. Pose, ball separation and foot elevation support release and pre-takeoff estimation; both change-point fits use local least squares with Hard BIC. The ground point combines ankle midpoint x with bounding-box bottom y when available. Fallback estimates are retained with reliability metadata.

For algorithm details, parameters, ablations and validation results, see the [development README](../stage1/README.md). This package does not import development modules, tests, annotations or experimental models.

## 2. Setup

Use the project Python environment (validated with Python 3.12 and Apple Silicon/MPS). Run the following commands from the **project root**, i.e. the directory containing `stage1_pipeline/`:

```bash
python -m pip install -r requirements.txt
python -m stage1_pipeline.stage1_exporter --help
```

The production dependencies are PyAV (with `libx264` encoding support), NumPy, OpenCV, PyTorch, Torchvision and Ultralytics. Make sure PyTorch and Torchvision are compatible with the intended device. If using the existing project environment, no additional experimental dependencies are required.

```text
stage1_pipeline/
├── __init__.py
├── video_processor.py
├── object_detector.py
├── object_tracker.py
├── action_recognizer.py
├── shot_detector.py
├── shot_extractor.py
├── shot_frame_estimator.py
├── stage1_exporter.py
├── README.md
└── models/
    ├── yolo11m.pt
    ├── basketball_yolov8.pt
    └── yolo11m-pose.pt
```

| Model | Purpose |
|---|---|
| `yolo11m.pt` | Person and complementary ball detections |
| `basketball_yolov8.pt` | Basketball-specific ball and hoop detections |
| `yolo11m-pose.pt` | Wrist and ankle keypoints |
| MViTv2-S (Kinetics-400) | Shooting-action recognition; managed by Torchvision's model cache |

The three `.pt` files must be available locally in `models/` (or in a directory specified by `--model-dir`). Torchvision downloads its pretrained weights on first use if not cached. No training is needed. Use trusted checkpoints and comply with their respective licenses.

## 3. Usage

### Process one video

```bash
python -m stage1_pipeline.stage1_exporter \
    --input data/raw/session_01.mp4 \
    --output outputs/session_01 \
    --device mps
```

The input and output paths may be absolute or relative to the current working directory. Quote paths containing spaces. **The per-video output directory must not already exist**; the pipeline creates it automatically. It never overwrites an existing run.

| Argument | Default / description |
|---|---|
| `--input` | Required: source video file |
| `--output` | Required: new output directory for this video |
| `--device` | Automatic CUDA → MPS → CPU selection; optionally set `mps`, `cuda`, `cpu`, etc. |
| `--model-dir` | `models/` beside the production modules; optional alternative checkpoint directory |
| `--reference-frame-id` | `0`; zero-based source frame to use for court calibration |
| `--validate-stage1-output` | Validate an existing handoff folder without inference; use instead of input/output |

For court calibration, select a reference frame with clearly visible court markings if frame 0 is unsuitable. The CLI uses the frozen algorithm defaults; no tuning or annotations are required.

### Process multiple videos

Run one invocation per video with a separate output directory. For example, in Bash or zsh:

```bash
for video in data/raw/*.mp4; do
    name="$(basename "$video" .mp4)"
    python -m stage1_pipeline.stage1_exporter \
        --input "$video" --output "outputs/$name" --device mps || break
done
```

Use a fresh output path when rerunning a video. If processing fails after initialization, inspect `stage1_intermediate/run.json` and the completed intermediate files. Automatic resume is not implemented.

## 4. Generated Files

For `--output outputs/session_01`:

```text
outputs/session_01/
├── stage1_intermediate/           # Debugging and reproducibility
│   ├── run.json                   # Status, timing, configuration provenance
│   ├── raw_detections.json
│   ├── tracked_detections.json
│   ├── action_timeline.json
│   ├── shot_candidates.json
│   ├── extraction/
│   │   ├── extraction_summary.json
│   │   └── shots/shot_001/
│   │       ├── clip.mp4
│   │       └── frames.json
│   └── keyframes/
│       ├── keyframe_summary.json
│       └── shots/shot_001/
│           ├── release_frame.png
│           ├── shot_frame.png
│           └── keyframes.json
└── stage1_output/                 # Portable Stage 2 input
    ├── stage1_manifest.json       # Entry point
    ├── reference_frame.png        # Court calibration image
    └── shots/
        ├── shot_001/
        │   ├── clip.mp4           # Full-frame candidate video, no audio
        │   ├── release_frame.png  # Estimated release frame
        │   ├── shot_frame.png     # Estimated pre-takeoff frame
        │   ├── frames.json        # Clip/source mapping and tracking
        │   └── keyframes.json     # Estimates and fitting diagnostics
        └── ...
```

Additional shot directories follow the same pattern. The final output uses real file copies, not symlinks. **Only `stage1_output/` is needed by Stage 2**; it may be copied, renamed or moved independently of the source video, code, model weights and intermediates. Per-frame pose tensors are not saved.

Clips are re-encoded as video-only H.264 MP4 at original resolution and source presentation cadence, without overlays or intentional frame resampling. Both shot PNGs are taken from the decoded exported clip; the reference PNG is decoded directly from the source. An empty candidate list is valid and produces a manifest and reference image with no shots.

## 5. Output Schema (v1.0)

### 5.1 Session manifest — `stage1_manifest.json`

All asset paths are relative to the directory containing this manifest, including paths in `keyframes.json`. No source video is required to consume the handoff.

| Field | Description |
|---|---|
| `schema_version` | String `"1.0"` |
| `metadata` | `source_video`, `width`, `height`, `fps`, `total_frames`, `duration_seconds`, `codec`; container-reported fields may be unavailable |
| `source_sha256` | SHA-256 digest of the source video |
| `reference_frame` | `path`, `source_frame_id`, `source_timestamp` |
| `coordinate_system` | `origin: "top_left"`, `x: "right"`, `y: "down"`, `units: "pixels"`, `width`, `height` |
| `path_base` | `"directory containing stage1_manifest.json"` |
| `configuration` | `extraction` and `keyframes` settings |
| `summary` | `shots`, `localized`, `uncertain`, `unavailable`; `localized` counts all non-null ground points, including uncertain ones |
| `shots` | Array of retained shot candidate records |
| `artifact_sha256` | Mapping of each relative asset path to its SHA-256 digest (manifest excluded) |

### 5.2 Shot records — `shots[]`

| Field(s) | Description |
|---|---|
| `shot_id`, `candidate_id` | Positive session-local shot ID and original candidate event ID |
| `source` | `both`, `geometry_only`, or `action_only` |
| `peak_time` | Candidate anchor time, **not** release time |
| `clip_start_time`, `clip_end_time`, `clip_frame_count` | Half-open source-time interval and actual exported frame count |
| `first_source_frame_id`, `last_source_frame_id`, `first_source_timestamp`, `last_source_timestamp` | Inclusive actual frame bounds |
| `max_timestamp_error_seconds` | Maximum verified clip timing error |
| `clip_path`, `frames_path`, `release_frame_path`, `shot_frame_path`, `keyframes_path` | Relative paths to five shot assets |
| `release`, `keyframe` | Estimated release and pre-takeoff frame references, respectively |
| `ground_contact_point` | Approximate shooting location `[x, y]` in source-image pixels, or `null` |
| `release_method`, `keyframe_method`, `point_method` | Fit or fallback methods used; point method is `ankle_x_bbox_y`, `bbox_bottom_center`, or `null` |
| `release_reliability`, `keyframe_reliability` | `supported` or `uncertain`; keyframe may also be `unavailable` |
| `localization_status` | `estimated`, `uncertain`, or `unavailable` |
| `shot_detection_verification` | Phase 4 diagnostic evidence; not a validity or outcome label |

Both `release` and `keyframe` use the same frame-reference structure. Example excerpt from a shot record (remaining fields omitted):

```json
{
  "shot_id": 1,
  "candidate_id": 1,
  "clip_path": "shots/shot_001/clip.mp4",
  "release_frame_path": "shots/shot_001/release_frame.png",
  "shot_frame_path": "shots/shot_001/shot_frame.png",
  "frames_path": "shots/shot_001/frames.json",
  "keyframes_path": "shots/shot_001/keyframes.json",
  "release": {"clip_frame_id": 18, "clip_timestamp": 0.6006, "source_frame_id": 18, "source_timestamp": 0.6006},
  "keyframe": {"clip_frame_id": 11, "clip_timestamp": 0.367033, "source_frame_id": 11, "source_timestamp": 0.3670333333333333},
  "ground_contact_point": [142.04, 712.07],
  "localization_status": "estimated"
}
```

The selected keyframes always refer to real frames for successfully processed nonempty clips. They may coincide if fallback is required. A missing location is represented by `null`, not `[0, 0]`.

### 5.3 Per-shot sidecars

- **`frames.json`:** `shot_id` and a `frames` array, one record per decoded clip frame. Each record contains `clip_frame_id`, `clip_timestamp`, `source_frame_id`, `source_timestamp`, `person`, `hoop`, `ball`. `person` is a detection object or `null`; `hoop` and `ball` contain tracked `bbox`, status and diagnostics. Missing ball observations have `bbox: null`; `predicted_center` is diagnostic, not a measured position.
- **`keyframes.json`:** `shot_id`, `candidate_id`, frame references (`release`, `keyframe`, `nominal_keyframe`), ground point, methods, reliability, localization status, three relative asset paths, `raw_release_fit`, `raw_takeoff_fit`, `person_observation_gap_s`, `diagnostics`, `pose_frames`, `matched_pose_frames` and `timing_seconds`. Use this file for detailed estimation diagnostics; the manifest already contains the downstream essentials.

**Coordinate and time conventions:** Boxes use `[x1, y1, x2, y2]`; points use `[x, y]`, all in original-image pixels with the origin at the top left. Frame IDs are zero-based; source timestamps are seconds relative to the first decoded source frame, and clip timestamps are seconds relative to the first decoded clip frame. Use the sidecar for frame alignment rather than nominal FPS.

## 6. Using the Output in Stage 2

Load the manifest, then resolve paths relative to its directory:

```python
import json
from pathlib import Path

root = Path("outputs/session_01/stage1_output")
manifest = json.loads((root / "stage1_manifest.json").read_text())
reference_frame = root / manifest["reference_frame"]["path"]

for shot in manifest["shots"]:
    clip = root / shot["clip_path"]
    release_frame = root / shot["release_frame_path"]
    pre_takeoff_frame = root / shot["shot_frame_path"]
    frames = json.loads((root / shot["frames_path"]).read_text())["frames"]
    point = shot["ground_contact_point"]
    status = shot["localization_status"]
    # Classify validity/outcome using the clip and tracked observations.
    # Project usable image-space points using the calibrated homography.
```

Treat each record as a **candidate**, not a confirmed shot. Do not equate `supported` or `estimated` with ground truth. Keep attempts with unavailable locations for outcome counting; flag uncertain points. Stage 2 must determine validity and outcome and perform court-plane projection.

### Validate a handoff

```bash
python -m stage1_pipeline.stage1_exporter \
    --validate-stage1-output outputs/session_01/stage1_output
```

This checks file existence, contained relative paths, SHA-256 hashes, image dimensions, frame identities, sidecar timing and summary counts without loading models or requiring the original video. It does not independently decode MP4s or rerun inference. The same command works after moving the output folder; replace the path accordingly.

---

**Validated scope:** Phase 1–4 detected 21/21 annotated attempts across two practice videos; Phase 5 production integration on the 14-shot development video exported all 14 clips, 28 keyframe PNGs and 14 ground points. Ground-point MAE was 11.24 image pixels. These results are not evidence of generalization to unseen camera viewpoints, multiple players or arbitrary game footage.
