# Basketball Shot Tracker

Analyze a recorded basketball practice video with a fixed camera, one shooter,
one active ball, and one hoop. The pipeline finds shot attempts, maps shooting
locations onto a 2D half court, classifies each attempt as Make, Miss, or Unknown,
and can render a synchronized Progress Report.

## Pipeline

```mermaid
flowchart TD
    A["Original video"] --> B["Stage 1 · Detect and track shots"]
    B --> C["Stage 1 handoff · Manifest, shot clips, and frame data"]
    C --> D["Stage 2 · Calibrate and project shot locations"]
    C --> E["Stage 2 · Predict Make/Miss"]
    D --> F["Court positions and predicted outcomes"]
    E --> F
    F --> G["Half-court chart and per-shot CSV/JSON"]
    A -.-> H["Optional Progress Report · MP4 and previews"]
    B -. saved tracking .-> H
    F --> H
```

Stage 1 estimates the release time and the shooter's pre-takeoff floor
position. Stage 2 projects that floor point and uses the ball trajectory, hoop
box change, and net motion to classify the shot. The optional dashboard reuses
the original video and saved analysis.

## Quick start

### Install dependencies

From the repository root, set up Python 3.12 on macOS or Linux.

```bash
conda create -n basketball-video python=3.12
conda activate basketball-video
python -m pip install -r video_pipeline/requirements.txt
```

The pipeline uses `torch`, `torchvision`, `ultralytics`, `numpy`,
`opencv-python`, `av` with `libx264`, and `Pillow`. To evaluate against the
Excel annotations, also run `python -m pip install openpyxl`.
See the [environment guide](video_pipeline/README.md#environment) for model weights.

### Analyze a video

With `--output final_output`, the pipeline uses the video filename without its extension.
For `session_04.mp4`, the run files and `court_outcomes.png` go in `final_output/session_04/`. Run the second command if you also want the synchronized MP4.

```bash
python -m video_pipeline.run --video "/path/to/session_04.mp4" --output final_output
python -m video_pipeline.render_progress --run-dir final_output/session_04
```

- **Calibrate the court.** The six example videos reuse their saved C
  calibration when the source video and reference frame match. No camera flag
  is needed. Use `--annotation` for an existing calibration
  or `--camera camera_1` or `--camera camera_2` to run a fresh straight-line fit.
- **Choose the classifier.** The default uses the original Make/Miss voting
  rule from the six-session table. Add `--classifier abstain` to allow Unknown
  when fewer than two cues agree.
- **Find the per-shot tables.** `final_output/session_04/pipeline_run.json` records the
  calibration status and the paths to `shot_results.csv` and `shot_results.json`.
- **Resume after a calibration failure.** Run the analysis command again with
  the same video, the same `--output`, and `--resume`. The pipeline reuses the
  completed Stage 1 handoff.
- **Render the report.** The second command saves `basketball.mp4` and previews
  in `final_output/session_04/progress_report/<render>/`. It renders the whole video by
  default. Add `--start 2 --end 16` to render a time range, or `--skip-pose` to
  use the saved fits during rendering.

## Half-court results

Green circles mark **Make**, red crosses mark **Miss**, and gray squares mark
**Unknown**. A **dashed ring (Extrapolated)** means the shooter's estimated
ground point falls outside the area covered by the calibration points, so its
court position is extrapolated. A `?` marks an uncertain ground-point estimate.
A shot can carry both markers. The six charts below use automatic projections
with `unvalidated_preview` recorded in their Stage 2 reports.

The comparison images show the predictions and manual Make/Miss labels side by
side. Matched shots use the same Stage 1 positions in both panels.

| Session | Half-court chart | Manually labeled attempts | Candidates | Actual Make | Predicted Make | Actual Miss | Predicted Miss | Correct / matched |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `session_01` | [PNG](final_output/session_01/court_outcomes.png) · [Compare](final_output/session_01/court_outcomes_comparison.png) | 14 | 14 | 4 | 4 | 10 | 10 | 14/14 |
| `session_01-2` | [PNG](final_output/session_01-2/court_outcomes.png) · [Compare](final_output/session_01-2/court_outcomes_comparison.png) | 7 | 7 | 3 | 3 | 4 | 4 | 7/7 |
| `session_02` | [PNG](final_output/session_02/court_outcomes.png) · [Compare](final_output/session_02/court_outcomes_comparison.png) | 14 | 14 | 9 | 8 | 5 | 6 | 13/14 |
| `session_02-2` | [PNG](final_output/session_02-2/court_outcomes.png) · [Compare](final_output/session_02-2/court_outcomes_comparison.png) | 12 | 12 | 7 | 8 | 5 | 4 | 11/12 |
| `session_03` | [PNG](final_output/session_03/court_outcomes.png) · [Compare](final_output/session_03/court_outcomes_comparison.png) | 30 | 31 | 15 | 17 | 15 | 14 | 26/30 |
| `session_03-2` | [PNG](final_output/session_03-2/court_outcomes.png) · [Compare](final_output/session_03-2/court_outcomes_comparison.png) | 11 | 10 | 5 | 5 | 6 | 5 | 8/10 |
| **Total** | | **88** | **88** | **43** | **45** | **45** | **43** | **79/87** |

Actual Make and Miss counts include all manually labeled attempts in
`data/annotations/<session>.mp4_log.xlsx`.
Candidate counts come from `outputs/<session>/stage1_output/stage1_manifest.json`.
The predicted Make/Miss counts come from the original two-class predictions in
`stage2/stage_2_outputs/<session>/shot_outcomes.json`, which also supplies the
labels for the half-court charts. The evaluation uses clip time overlap to match
candidates one-to-one with the manual annotations. [Matching code](stage2/make_miss.py#L55-L77)

The six sessions, including the development set, have 88 candidates and 88
manually labeled attempts. In `session_03`, candidate 23 was predicted as Miss
but had no matching annotation. In `session_03-2`, the detector missed the
annotated attempt at 70–73 seconds. This leaves 87 matched pairs, with
**79/87 (90.8%)** correct Make/Miss predictions. [Stage 1 detection results](STAGE1_RESULTS.md#4-known-issues-for-stage-2)

Counting the missed attempt, **79/88 (89.8%)** of all manually labeled attempts
were both detected and classified correctly. On the fixed held-out sessions
(`session_03` and `session_03-2`), Make/Miss accuracy among matched attempts was
**34/40 (85.0%)**. [Stage 2 evaluation](stage2/README.md#6-what-remains--evaluation)

## Documentation

- [Single-video guide](video_pipeline/README.md) covers installation, calibration, resuming, and rendering.
- [Stage 1 production guide](stage1_pipeline/README.md) covers tracking, shot detection, and the handoff. See also the [technical design](stage1/README.md) and [evaluation](STAGE1_RESULTS.md).
- [Stage 2 guide](stage2/README.md) covers court calibration, Make/Miss, and combined reports.
- [Progress Report guide](progress_report/README.md) documents dashboard plots, rendering, and the original CLI. The [saved dashboard preview](progress_report/outputs/session_02/basketball_visualization/dashboard_two_shots/basketball.mp4) shows the earlier recency markers.
