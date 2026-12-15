# Progress Report Renderer

The [project overview](../README.md) shows the complete video-to-report workflow.
Use the [single-video guide](../video_pipeline/README.md#render-the-synchronized-progress-report)
to render the Make/Miss dashboard from a completed pipeline run.

This guide documents the renderer internals, dashboard evidence, and the
`progress_report.render_basketball` commands for existing Stage 1 and projection
artifacts. Those commands use the original recency markers on the court.

## How this video is produced

This is **offline analysis of a recorded video, not real-time monitoring**.
The display moves in sync with playback, but the Stage 1/2 results already
exist when rendering begins. Plots can show evidence after the time cursor.

```text
Recorded video
  -> Stage 1 production pipeline (only for new mode)
  -> retained shots, source-frame tracks, action scores, keyframe fits
  -> Stage 2 calibration and court projection (only for new mode)
  -> project-level renderer: source video + tracks + evidence charts + court
  -> silent H.264 MP4 + run report + decoded preview images
```

Existing mode begins at the saved-results handoff. It recomputes geometric and
bbox feature values from saved detections using production helper functions,
reads saved action scores, and evaluates saved hinge coefficients. It does not
redetect objects, retrack the ball, rerun the action model or refit keyframes.
By default, dashboard mode replays the production pose model on overlapping
retained clips when the selected signal needs wrist/ankle measurements. These
real replayed samples supply the green points; saved event times and orange
fits remain authoritative. `--skip-pose` disables this targeted replay.
New mode runs the original production stages first; their
algorithms and thresholds are not changed by the renderer.

### Referenced code and responsibility

Paths below are relative to this repository root. “Direct call” means the
integration imports/calls that implementation; “reference” describes a source
of conventions or labels, rather than a runtime dependency on its renderer.

| Code | Role in generation |
|---|---|
| [`render_basketball.py`](render_basketball.py), [`basketball_visualization/cli.py`](basketball_visualization/cli.py) | Module entry point; `execute()` selects existing/new mode and orchestrates the stages. |
| [`stage1_pipeline/stage1_exporter.py`](../stage1_pipeline/stage1_exporter.py) — `run_pipeline()` | Direct call in new mode. Runs the production Stage 1 pipeline and creates the manifest/intermediates. |
| [`stage1_pipeline/object_tracker.py`](../stage1_pipeline/object_tracker.py) — `ObjectTracker` | Producer of `tracked_detections.json`, including accepted ball observations, person/hoop boxes and Kalman diagnostics. Existing rendering reads these records without rerunning the tracker. |
| [`stage1_pipeline/video_processor.py`](../stage1_pipeline/video_processor.py) — `VideoProcessor.frames()` | Reference for zero-based source-frame IDs and timestamps relative to the first decoded frame. The integration implements its own PyAV decoding and checks each frame against saved tracking. |
| [`stage1_pipeline/shot_detector.py`](../stage1_pipeline/shot_detector.py) — `_geometry_arrays()` | Direct call from `Diagnostics.__init__()` to calculate ball-to-hoop distance from accepted observations, normalized by the image diagonal. |
| [`stage1_pipeline/shot_frame_estimator.py`](../stage1_pipeline/shot_frame_estimator.py) — `ShotFrameEstimator`, `pose_inference()`, `extract_features()`, `foot_signals()` | Direct calls to replay pose when needed and reconstruct the selected bbox/wrist/ankle/combined signal. The saved `keyframes.json` supplies selected methods, event timestamps, hinge coefficients and BIC gains. |
| [`stage1_pipeline/action_recognizer.py`](../stage1_pipeline/action_recognizer.py) — `ActionRecognizer` | Producer of `action_timeline.json`; existing/dashboard rendering reads saved `MViTv2-S.shooting_score` values rather than calling the recognizer. |
| [`stage1/visualization/grouped.py`](../stage1/visualization/grouped.py) — `render_group()` | Reference for the original chart names and their meaning. Its rendering function is not called by this dashboard. |
| [`stage1/visualization/visualize_shot.py`](../stage1/visualization/visualize_shot.py) — `hinge()`, `render()` | Reference for evaluating saved hinge fits and the idle label `Release separation`. The integration uses its own equivalent evaluator `saved_hinge()`; it does not call the pose-replay renderer. |
| [`stage2/court_model.py`](../stage2/court_model.py) — `annotate()`, `project()`, `template_spec()` | Direct calls: annotation/projection in new mode; template selection during rendering. Projection supplies court coordinates and calibration status. |
| [`stage2/custom_court.py`](../stage2/custom_court.py) | Court drawing and relative-to-template-pixel mapping, selected through `template_spec()`. Existing legacy NBA projections use their matching Stage 2 template. |
| [`basketball_visualization/diagnostics.py`](basketball_visualization/diagnostics.py) — `Diagnostics`, `load_pose_model()`, `saved_hinge()` | Loads/validates chart evidence, verifies the pose checkpoint/configuration, replays needed measurements, selects the active shot and draws saved fits and time cursors. Uses an explicit weights-only architecture allowlist for loading and independent Pillow drawing code. |
| [`basketball_visualization/renderer.py`](basketball_visualization/renderer.py) — `load_inputs()`, `Composer`, `render_video()` | Validates provenance, decodes the source by PTS, draws saved tracks and court markers, combines the dashboard, encodes and checks the delivered MP4. |

###  Stage 1 chart names

The four chart titles follow the presentation version in
`stage1/visualization/grouped.py`; changing them does not change the data:

| Title in the dashboard | Evidence shown |
|---|---|
| `Ball-to-hoop distance (normalized)` | Observed ball-to-hoop center distance divided by image diagonal; threshold from the manifest. |
| `Shooting score (2 s windows)` | Saved action-model score at each window center; threshold from the manifest. This is not make/miss probability. |
| `Release: ball-to-person distance` / `Release: ball-to-wrist distance` | Selected production release method; title switches for wrist-selected change-point fits. No active shot uses the original detailed-view label `Release separation`. |
| `Pre-takeoff: upward motion` | Original presentation title for the selected bbox/ankle/combined motion signal and saved fit. |

`bbox`, `combined` and BIC gains describe the original selected production
method/results. `fit only` is a disclosure used when pose replay is disabled or
has no usable samples, not a renamed Stage 1 method. A BIC gain is the saved linear-model
BIC minus hinge-model BIC, not an accuracy percentage. `both` means the retained
candidate has geometry and action evidence. Kalman diagnostics remain in Stage 1
data but residual numbers are not displayed in this dashboard. None of these labels classifies
make/miss.

## Synchronized tracking and court video

Run from the repository root with the project Python environment active.
Rendering needs PyAV with libx264, NumPy, Pillow and OpenCV. Dashboard pose replay
also needs the Stage 1 PyTorch/Torchvision/Ultralytics dependencies and matching
`yolo11m-pose.pt` checkpoint. New-video mode requires all production checkpoints.
Interactive calibration needs desktop OpenCV with GUI support.
The shared code and module entry point live in `progress_report/`.

### Reuse completed results

```bash
python -m progress_report.render_basketball existing \
  --video /path/to/session_02.mp4 \
  --session outputs/session_02 \
  --projection stage2/stage_2_outputs/session_02/runs/custom_reused_h_v1/court_projection.json
```

The default `--layout dashboard` shows the tracking video and court above four
synchronized Stage 1 charts: observed ball-to-hoop distance, shooting-action
score, release estimation, and pre-takeoff estimation. The white cursors follow the same source
timeline as the video. Keyframe charts switch to the active retained shot;
overlapping clips select the shot whose release is closest to the current time.
Between clips, geometry/action charts show a moving eight-second neighborhood,
and the two keyframe panels explicitly show no active shot.
The status below the video reads `Shot 1/2`, `Shot 2/2`, etc., using release
order and the total shots selected by `--start`/`--end`. These are presentation
indices; court labels and saved data retain the original shot IDs. Outside an
active selected shot the status reads `Between selected shots`.

Green curves are observations, orange curves are thresholds or saved hinge
fits, pink marks release, and blue marks pre-takeoff. The release and takeoff
panels use the selected production method and saved BIC gain. Wrist/ankle pose
tensors were not persisted, so the dashboard replays the original pose inference
and production feature functions to draw the selected signal's real green
samples. Model hash and observation/regression configurations must match the
production manifest. Replayed measurements can differ across runtime/device
versions; no keyframe time, fit, ground point or projection is replaced.
Samples are drawn above the orange fit so a close fit cannot hide them.
Use `--model-dir` and `--device` to configure replay, or `--skip-pose` for saved
fits only on pose-dependent panels. The report records replay/runtime provenance
and measurement counts per shot. BBox-based measurements reuse production feature functions. Missing
observations break curves rather than being interpolated. The plots show
offline evidence over their full interval, including samples after the cursor;
this is not a causal, live inference display.

Use `--layout tracking` for the simpler video-and-court layout. Dashboard mode
additionally requires `stage1_intermediate/action_timeline.json` and the final
per-shot frame/keyframe JSON files, whose manifest hashes are verified. Missing
evidence fails before an output directory is created. Diagnostic input hashes
and the selected layout are recorded in `run.json`.

### Select a time range (two-shot example)

The two-shot preview for `session_02` is a continuous crop from **2 to 16 seconds**
of the original video, not two separately extracted shots joined together:

```bash
python -m progress_report.render_basketball existing \
  --video /path/to/session_02.mp4 \
  --session outputs/session_02 \
  --projection stage2/stage_2_outputs/session_02/runs/custom_reused_h_v1/court_projection.json \
  --start 2 \
  --end 16 \
  --output progress_report/outputs/session_02/example_crop_2_16
```

Choose a fresh `--output` directory for each run; existing directories are
rejected. Replace the video path with the original source video on your machine.

| Option | Meaning | Default |
|---|---|---|
| `--start` | Inclusive start in original-video seconds; accepts decimals. | `0` |
| `--end` | Exclusive end in original-video seconds; accepts decimals. | End of video |
| Neither specified | Render the complete video. | Entire source range |

For example, `--start 30 --end 45` renders `[30, 45)` seconds; `--start 30`
renders from 30 seconds to the end. Times must be finite and satisfy
`0 <= start < end <= source duration`.

Both sides follow the original presentation timestamps, including variable
frame rates and nonzero stream start times. Crops show only shots released
inside the requested interval; earlier shots are not pre-populated.
The number of shots depends on saved results in that interval; these options
select time, not a fixed shot count or shot ID. The CLI has no `--shot-id` option.
Both `existing` and `new` support these options. In `new` mode they crop the
final visualization; Stage 1 still analyzes the complete input video.

### Required saved results

Existing mode requires the original source video, a completed
`stage1_intermediate/run.json`, full-video `tracked_detections.json`, the
`stage1_output/stage1_manifest.json`, and a Stage 2 projection containing all
retained shots. It checks source hashes, exact manifest identity, shot IDs,
release times, metadata, and decoded source/tracking alignment. Targeted pose
replay is the only repeated neural inference in dashboard mode; use
`--skip-pose` to disable it. A portable Stage 1 handoff alone lacks full-video tracking;
keep the intermediate directory for this visualization.

### Process a new video with manual court calibration

```bash
python -m progress_report.render_basketball new \
  --video /path/to/practice.mp4 \
  --session outputs/practice \
  --device mps
```

The new session directory must not exist. Stage 1 runs first. Then a court
annotation window opens: choose four floor landmarks for fitting and one
independent check point. The existing Stage 2 30-template-pixel check gate
applies. After calibration, Stage 2 and the synchronized renderer run in order.
The default court is the current custom sketch, with relative units and
unverified physical dimensions. This is an offline fixed-camera workflow.

Use `--annotation /path/to/calibration.json` to provide an existing annotation
for this session, or `--reuse-h /path/to/source/court_projection.json` to
explicitly reuse another video's original-pixel H. These options are mutually
exclusive. H reuse retains Stage 2's resolution and camera-group checks
(`-2` suffix or no suffix); target alignment remains unvalidated. No H is
selected automatically. New mode also accepts `--model-dir` and
`--reference-frame-id` (default 0).

If annotation is cancelled or calibration fails, completed Stage 1 results
remain. Finish calibration using the [Stage 2 CLI](../stage2/README.md), then use
`existing` mode; do not rerun `new` against the completed session. If Stage 1
retains no shots, the command reports this and skips Stage 2/rendering.

### Calibrate the court automatically

After Stage 1 finishes, use `auto-project` to fit a new homography from the
saved reference frame. It detects the baseline, both lane sides and the
free-throw line, then projects the Stage 1 ground-contact points onto the
existing custom half-court sketch. This workflow needs no manual landmarks.
Use `camera_1` or `camera_2` to match one of the two supported fixed views.

```bash
python -m stage2.court_model auto-project outputs/session_02/stage1_output \
  stage2/stage_2_outputs/session_02/runs/custom_auto_reference_next \
  --camera camera_1
```

Open the run's `court_chart.png` for the shot map and `line_validation_overlay.png`
for the detected lines and projected sketch. If the straight-line fit succeeds
but the independent three-point arc check is missing or exceeds 15 original
image pixels at P90, the output is labeled `unvalidated_preview`.
Add `--require-arc-check` to require a passing arc check. See the
[Stage 2 guide](../stage2/README.md#automatic-projection-from-one-reference-frame)
for details and the separate [constraint comparison](../stage2/README.md#compare-four-sets-of-reference-frame-constraints).

#### Automatic two-shot demo for `session_02`

[Synchronized MP4](outputs/session_02/automatic_two_shots/basketball.mp4) ·
[Two-shot half-court PNG](outputs/session_02/automatic_two_shots/half_court.png) ·
[Render report](outputs/session_02/automatic_two_shots/run.json)

The demo uses the automatic `custom_auto_reference_v1` projection and shows
Stage 1 shots 1 and 2 in the original video's 2–16 second interval. Both markers
are outside the fitted region, and the calibration is labeled
`unvalidated_preview`. The half-court image shows just those two shots.

```bash
python -m progress_report.render_basketball existing \
  --video /path/to/session_02.mp4 \
  --session outputs/session_02 \
  --projection stage2/stage_2_outputs/session_02/runs/custom_auto_reference_v1/court_projection.json \
  --layout tracking --start 2 --end 16 \
  --output progress_report/outputs/session_02/automatic_two_shots_next
```

### Outputs and interpretation

```text
outputs/<session>/
  stage1_intermediate/                    # Existing production evidence
  stage1_output/                          # Existing production handoff
  court_calibration/<run>.json            # New interactive annotation

stage2/stage_2_outputs/<session>/runs/<run>/  # Projection, charts and provenance

progress_report/outputs/<session>/<run>/
    basketball.mp4
    run.json
    preview_contact_sheet.jpg
    preview_<frame>.jpg
```

Use `--output /path/to/new-directory` to change the visualization directory.
Output directories must not exist; previous videos are never overwritten.
Default run names use UTC and include microseconds. The video is silent H.264,
1920×1080 at 30 FPS; duration rounds up to the next output frame.

The left panel preserves aspect ratio and shows saved person, hoop and observed
ball boxes. Ball predictions do not create boxes when observations are missing.
Hoop boxes retain Stage 1's smoothed/fallback behavior. The right panel adds
positions at saved release timestamps, highlights them orange for one second,
then retains them in blue. Diamonds indicate extrapolation outside the fitted
landmark hull; `?` indicates uncertain localization. Missing or off-canvas
positions are counted without clamping them onto the court. Colors indicate
recency, not make/miss. The calibration status remains visible.

`run.json` records inputs and hashes, range, timing checks, shot triggers,
undrawable positions and encoding verification. A release after the last
representable output timestamp is recorded as `after_last_output_frame`.
Rendering failures leave a `failed` report and may leave a partial MP4;
choose a fresh output directory after fixing the input. The renderer decodes
the delivered MP4 to check dimensions, H.264 encoding, silent audio, frame count
and timestamps, then saves previews around releases for visual review.

## Development checks

```bash
python -m unittest discover -s tests -v
python -m unittest discover -s stage2/tests -v
```

The new tests synthesize a short VFR video with a nonzero timestamp origin and
exercise actual encoding in both layouts, crop boundaries, source mismatches,
missing tracking, null/off-canvas positions, saved-fit evaluation, active-shot
selection, missing chart assets, hash mismatches and new-mode orchestration
with mocked pose inference. Real rendering additionally exercises the saved
pose checkpoint; use `--skip-pose` for rendering without model inference.

See [Stage 1 production usage](../stage1_pipeline/README.md),
[Stage 1 design](../stage1/README.md), [Stage 1 results](../STAGE1_RESULTS.md),
and [Stage 2 calibration/projection](../stage2/README.md).
