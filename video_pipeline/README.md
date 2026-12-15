# Single-video pipeline

Run the commands from the repository root. The input is a continuous, fixed-camera
recording with one shooter, one active ball and one target hoop.

## Environment

Use Python 3.12 on macOS or Linux with PyTorch, Torchvision, Ultralytics, OpenCV,
NumPy, Pillow, and PyAV with `libx264`. Use desktop OpenCV for interactive calibration.

```bash
conda create -n basketball-video python=3.12
conda activate basketball-video
python -m pip install -r video_pipeline/requirements.txt
```

The [pipeline requirements](requirements.txt) cover analysis and rendering.
To evaluate against the Excel annotations, also run
`python -m pip install openpyxl`.

Stage 1 reads the three YOLO checkpoints in `stage1_pipeline/models/`. Use
`--model-dir` for another copy of those checkpoints. Torchvision downloads and
caches the MViTv2-S action recognition checkpoint on first use. See the
[Stage 1 model details](../stage1_pipeline/README.md#2-quick-start).

## Analyze an original video

```bash
python -m video_pipeline.run --video "/path/to/session_04.mp4" \
  --output final_output
```

The six example videos reuse their saved [C calibration](../stage2/README.md#compare-four-sets-of-reference-frame-constraints)
when the source video and reference frame match. C fits four straight markings
and the free-throw semicircle. `session_01-2` and `session_02` also export charts,
with `unvalidated_preview` recorded in their reports.

Other videos open the interactive landmark picker by default. Use
`--annotation /path/to/calibration.json` to supply a manual calibration, or
`--camera camera_1` or `--camera camera_2` for a fresh straight-line fit.
For a new Stage 1 run, `--reference-frame-id` selects the calibration image
(frame zero by default) and `--device` overrides automatic device selection.

Choose a new `--output` directory. By default it is `outputs/<video_stem>_<UTC timestamp>`.
The default classifier uses the original two-class Make/Miss rule from the
six-session results table. Add `--classifier abstain` to allow Unknown when
fewer than two cues agree. With `--resume`, predictions are reused only for
the selected classifier.
From the repository root, open `final_output/<session>/court_outcomes.png`.
With `--output final_output`, the video filename without its extension becomes
the session name. For `session_04.mp4`, the chart and run files go in
`final_output/session_04/`. An explicit session directory uses its own name. Each successful run for
the same session name updates that chart. Green circles mark Make, red crosses
mark Miss, and gray squares mark Unknown.

`pipeline_run.json` records the repository-relative path as
`latest_success.final_chart`. It also records the calibration status and the
paths to the archived chart, `shot_results.csv`, and `shot_results.json` inside
the run's `stage2/runs/` directory.

An automatic projection whose independent check fails may be saved as
`unvalidated_preview`. If calibration produces no usable projection, the run
index points to any diagnostics. To retry with manual calibration, use:

```bash
python -m video_pipeline.run --video "/path/to/session_04.mp4" \
  --output final_output --resume
```

`--resume` also accepts `--camera` or `--annotation`. It verifies the video and
reuses completed Stage 1 data and matching predictions. Earlier attempts remain
available. A video with no retained shots produces an empty chart and tables
with `no_shots` status, and skips calibration.

## Render the synchronized progress report

```bash
python -m video_pipeline.render_progress --run-dir final_output/session_04 \
  --start 2 --end 16 --skip-pose
```

The default range is the full source video. Times are original-video seconds,
with an inclusive start and an exclusive end. Keep the source video and both
Stage 1 directories. Use `--video` if the original video moved, and `--output`
to choose a new destination. Otherwise results go to `progress_report/<UTC timestamp>/`
inside the run directory. Each render saves `basketball.mp4`, decoded preview
frames, a contact sheet, and a rendering `run.json`.

The dashboard combines full-video tracking, the half-court map, and four saved
Stage 1 evidence charts. A shot marker appears as Pending at release and changes
to the predicted outcome at the last timestamp of its saved clip. A clip ending
after the selected range stays Pending in that render. `--skip-pose` uses the
saved fits and skips pose replay. Rendering uses the latest successful projection.
A run with zero retained shots can be viewed through its static half-court report.
