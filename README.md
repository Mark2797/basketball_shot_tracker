# Basketball Shot Tracker

Analyze a continuous practice recording of **one shooter, one ball and one hoop**
from a fixed camera. One command produces a shot chart, a per-attempt table
and a synchronized dashboard video. Each attempt includes its release time,
estimated shooting position and Make/Miss decision.

[Dataset](#dataset) · [Quick start](#quick-start) · [Directory structure](#directory-structure) · [Outputs](#outputs) · [Method](#method) · [Evaluation](#evaluation) · [Cross-platform verification](#cross-platform-verification) · [Results](#results) · [Limitations](#limitations) · [Repository guide](#repository-guide)

## Results at a glance

Across six recordings, the tracker matched **87 of 88 annotated attempts**
with one extra detection. It classified **78 of the 87 matches correctly
(89.66%)**. Mac and Windows agreed on all 88 predicted outcomes.
See the [per-session results](#results) and [cross-platform comparison](#cross-platform-verification).

### Court calibration

The tracker estimates a homography from the first frame of each recording.
Keep the camera stationary and the court markings in view. The filename only
names the session. All [six full runs](#results) passed a court marking check
and produced positions for all 88 attempts. See the [Stage 2 guide](stage2/README.md)
for the geometry, validation criteria and limits.

## Directory structure

Start with [tracker_pipeline/run.py](tracker_pipeline/run.py), browse the six
sessions in [outputs/](outputs/), or compare predictions with manual annotations
in [evaluation/results/](evaluation/results/).

```text
basketball_shot_tracker/
├── tracker_pipeline/          # Standalone application
│   ├── run.py                 # Command-line entry point
│   ├── requirements.txt       # Runtime dependencies
│   ├── models/                # Bundled YOLO weights and cached action model
│   ├── stage1/                # Tracking and shot detection
│   ├── stage2/                # Court calibration and Make/Miss classification
│   ├── visualization/         # Shot chart and dashboard video
│   └── utils/                 # Shared runtime helpers
├── data/
│   ├── raw/                   # Original videos (download from Google Drive)
│   └── annotations/           # Manual logs, hand-drawn maps and keyframes
├── outputs/<session>/         # One folder per input video
│   ├── final/                 # Dashboard, shot chart, CSV and JSON
│   ├── run.json               # Run settings and status
│   └── intermediate/          # Per-stage artifacts (local only)
├── evaluation/
│   ├── evaluate.py            # Compare predictions with manual labels
│   ├── baseline.json          # Six-session regression baseline
│   ├── results/               # Metrics and side-by-side comparisons
│   ├── cross_platform/        # Mac and Windows timings and per-shot differences
│   └── runs/                  # Optional custom evaluations (local only)
├── tests/                     # Unit and regression tests
├── stage1/                    # Original tracking research and notebooks
├── stage1_pipeline/           # Standalone Stage 1 exporter
├── stage2/                    # Calibration and outcome experiments
└── progress_report/           # Original dashboard development
```

The tracker runs the code inside `tracker_pipeline/stage1/` and
`tracker_pipeline/stage2/`. Changes to the top-level research folders
do not affect the tracker until you port them into `tracker_pipeline/`.

## Dataset

[Download the six original MP4 recordings from Google Drive](https://drive.google.com/drive/folders/1G8k4KXVhvwhHfaFVpFIvEdHZfq0Im7Nu?usp=sharing) (about 1.04 GB total). Anyone with the link can download them without signing in.

To reproduce the published runs, extract the download and place the six MP4
files directly in `data/raw/`, keeping their original names. For example,
the first recording should be at `data/raw/session_01.mp4`.

The [manual annotations](data/annotations/) and [published outputs](outputs/)
are included in the repository. You can [evaluate the saved predictions](#evaluation)
without downloading the videos.

## Quick start

Use Python 3.12. Run the commands below from the repository root.

### macOS and Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r tracker_pipeline/requirements.txt
python tracker_pipeline/run.py --video /path/to/practice.mp4
```

Replace the sample path with your own video. To reproduce all six sessions,
follow the [dataset instructions](#dataset) and run this loop from the project
root. It saves the new results in `rerun/` and preserves the published outputs.

```bash
for video in data/raw/session_*.mp4; do
  python tracker_pipeline/run.py --video "$video" --output rerun || break
done
```

The tracker estimates the homography from frame zero of the input video.
Court geometry is inferred from the image, without manual labels or saved
homographies.

### Windows with NVIDIA CUDA

Use PowerShell with `uv` installed and an NVIDIA driver compatible with the
PyTorch CUDA build. The six Windows runs used an RTX 4070 SUPER, PyTorch
`2.15.0+cu132` and Torchvision `0.29.2+cu132`.

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe --torch-backend=auto -r tracker_pipeline\requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

With the original recordings in `data\raw`, run all six from the repository
root. Choose a fresh output directory for each batch.

```powershell
Get-ChildItem -Path .\data\raw -Filter 'session_*.mp4' -File | ForEach-Object {
    .\.venv\Scripts\python.exe tracker_pipeline\run.py --video $_.FullName --output rerun --device cuda
    if ($LASTEXITCODE -ne 0) { throw "Tracker failed on $($_.Name)" }
}
```

### Standalone installation

Copy the entire [tracker_pipeline](tracker_pipeline/) folder, including
`models/`. From that folder, run these commands in your Python environment.

```bash
python -m pip install -r requirements.txt
python run.py --video /path/to/practice.mp4
```

The tracker verifies the SHA-256 hashes of three bundled YOLO checkpoints and
MViTv2-S. On first use it copies the action checkpoint from the Torch cache or
downloads it from Torchvision. Allow write access to `models/` during setup.
For offline use, keep `models/mvit_v2_s-ae3be167.pth` alongside the three
`.pt` files. The video encoder requires PyAV with `libx264`.

| Option | Behavior |
|---|---|
| `--video` | Required path to the source recording |
| `--output` | Parent directory for session folders. Defaults to `./outputs` in the current working directory |
| `--device` | `auto` prefers CUDA, then MPS, then CPU. Explicit choices are `cuda`, `mps` and `cpu` |
| `--help` | Display command usage |

For a second run, choose another output root. The tracker refuses to overwrite
an existing session, including a partial run.

```bash
python tracker_pipeline/run.py --video /path/to/practice.mp4 --output alternate --device cpu
```

## Outputs

For `practice.mp4`, open `outputs/practice/final/` after the command finishes.

| File | Contents |
|---|---|
| `court_outcomes.png` | Half-court chart with shot IDs and outcomes |
| `shot_results.csv` | One row per detected attempt, including clip bounds, release frame, position, outcome and voting evidence |
| `shot_results.json` | Summary, source metadata and hash, calibration status, shot timing, positions and classification evidence |
| `basketball.mp4` | Silent 1920 × 1080 H.264 dashboard at 30 fps |

The session's `run.json` records the status, settings, model hashes, device,
runtime versions, stage durations and relative paths to completed outputs.
If rendering fails, inspect the recorded phase and error. Earlier stages may
already have exported the shot table.

| Working directory | What it preserves |
|---|---|
| `intermediate/stage1/tracking/` | Detections, tracking, action windows, extracted clips and keyframe estimates |
| `intermediate/stage1/shot_detection/` | Validated manifest, reference frame and retained shot assets |
| `intermediate/stage2/court_calibration/` | Homography, projected positions, line measurements and validation overlay |
| `intermediate/stage2/make_miss/` | Per-shot decisions and evidence |
| `intermediate/visualization/` | Render diagnostics, preview frames and contact sheet |

Keep the intermediate files for recalibration, debugging or matrix comparison.
The final JSON is sufficient to score a session after the working files are removed.
The six published sessions used about 5.5 GiB for the full output tree,
including both candidate and retained clips. Git excludes the intermediate files.

## Method

```mermaid
flowchart TD
    A[Single video] --> B[Detect and track the shooter, ball and hoop]
    B --> C[Find attempts, release frames and ground positions]
    C --> D[Project ground positions using the reference frame]
    C --> E[Classify the shot clips]
    D --> F[Integrate per-shot results]
    E --> F
    F --> G[Final chart, CSV and JSON]
    F --> H[Dashboard MP4]
    A --> H
    B --> H
    G -. Final JSON .-> I[Offline evaluation]
    J[Manual Excel logs] --> I
    I --> K[Metrics and comparison charts]
```

1. **Detect attempts.** YOLO detects players, the ball and the hoop. The tracker
   combines ball-to-hoop geometry with MViTv2-S action scores, extracts shot
   clips and suppresses duplicates. Pose and tracking signals estimate release
   and the shooter's last grounded position before takeoff.
   For the six recordings, Stage 1 converts limited-range YUV420P to BGR
   with fixed rounding and records the reference pixel SHA-256 in the manifest.
   The clip encoder preserves native YUV samples with lossless H.264 (CRF 0)
   and source-relative frame timing. This avoids adding compression noise to
   the net motion signal. Other input formats may require pixel conversion.
2. **Map locations.** The tracker finds candidate court layouts from image lines
   and fits a homography to the baseline, lane lines, free-throw line and, when
   visible, free-throw arc. Sidelines and the three-point arc are held out of
   fitting and used to check alignment. Coordinates use the width of the
   [court sketch](original_sketch.png) as one unit. The baseline center is the
   origin, with x increasing rightward and y increasing into the court.
3. **Classify outcomes.** The trajectory through the hoop, change in the hoop
   bounding box and net motion each supply a vote. At least two positive votes
   produce Make. Otherwise the decision is Miss. Confidence reports vote
   agreement, expressed as the number of votes supporting the decision.
4. **Render the dashboard.** The original video and saved tracking drive the
   synchronized court map and four plots for ball-to-hoop distance, shooting
   score, release and takeoff. A shot appears as pending at release and changes
   to its predicted outcome at the end of its clip.

Green circles indicate makes and red crosses indicate misses. A dashed ring
marks a position outside the combined fit and validation hull. A question mark identifies an
uncertain ground-position estimate. Both markers may apply to the same shot.

## Evaluation

From the repository root, use the tracker environment with `openpyxl` installed.
Numerical scoring requires only the exported JSON files and the corresponding Excel logs.
It reads no source video, model checkpoint, intermediate file or calibration cache.

```bash
python -m pip install openpyxl
python -m evaluation.evaluate
python -m evaluation.evaluate --session session_03-2
python -m evaluation.evaluate --predictions rerun --output evaluation/runs/rerun
```

The batch command pairs `outputs/<session>/final/shot_results.json` with
`data/annotations/<session>.mp4_log.xlsx`. It reports sessions without logs
as skipped. Use `--predictions`, `--annotations` and `--output` to change the roots.
Batch reports go to `evaluation/results/`. Single-session runs use
`evaluation/runs/<session>/`. Custom input roots default to `evaluation/runs/batch/`.
Use `--output` to keep multiple experiments. Each run writes summary CSV and JSON,
a confusion matrix, and a comparison chart and match details for each session.
Re-running replaces the corresponding reports. The summary lists the included sessions.

The evaluator matches the longest positive time overlap first, using each
prediction and label at most once. The final logged second is inclusive.
Detection metrics count matches regardless of outcome. Classification accuracy
and the confusion matrix use only matched attempts. End-to-end accuracy divides
correct pairs by all manual attempts. Rates are fractions in the exports.
Undefined rates are null in JSON and blank in CSV. Aggregates pool attempts.
Sessions 01 and 02 (both views) form the development split. Both views of
session 03 are held out. Other sessions are grouped as unassigned.

### Compare the original hand-drawn shot maps

Place each original single-page sketch at `data/annotations/<session>.mp4.pdf`.
Install Poppler (`brew install poppler` on macOS or `sudo apt install poppler-utils`
on Ubuntu) for `pdftoppm`. The same evaluation command generates two views.

- **Hand-drawn map** (`handdrawn_comparison.png`) pairs predictions with the
  original ink from the PDF. The page is cropped and scaled uniformly to
  align the baseline. This supports a visual check of shot locations.
- **Excel outcomes** (`court_outcomes_comparison.png`) uses the predicted
  coordinates on both sides to isolate differences in Make/Miss labels.

The sketch has no shot IDs to pair with timestamps. Its markings do not
affect matching or classification metrics. Missing sketches or Poppler
leave the numerical evaluation available.

The orange shot IDs in the Excel comparison flag disagreements and unmatched
predictions. Use the [per-shot matches](evaluation/results/session_03-2/evaluation.json)
to review the source intervals and spreadsheet rows.

### Regression comparison

The [frozen baseline](evaluation/baseline.json) records the six Apple MPS
runs of tracker commit `912cc1c` (Phase 23). The check compares source
and chart hashes, shot IDs and timing, Make/Miss labels, calibration status,
coordinates and both coverage flags. It also checks the homography when
local intermediates are available. Coordinates and matrix entries have an
absolute tolerance of 1e-8.

```bash
python tests/compare_baseline.py          # Published outputs
python tests/compare_baseline.py rerun    # After running all six videos into rerun/
```

When comparing different calibration versions, use the following command
to check only the source videos, shot IDs, timing and Make/Miss labels.
Review changes to positions and coverage separately.

```bash
python tests/compare_baseline.py outputs --non-spatial
```

## Cross-platform verification

We ran all six recordings on an Apple M5 Mac (MPS) and a Windows PC
with an RTX 4070 SUPER (CUDA) using identical videos and model weights.
Both systems passed all six court calibration checks and agreed on **88/88
release frames and Make/Miss labels**. Both scored **98.86% detection F1**
and **89.66% classification accuracy** against the manual logs.

| Recording | Mac (MPS) | Windows (CUDA) | Speedup |
|---|---:|---:|---:|
| `session_01` | 17m 29s | 11m 18s | 1.55× |
| `session_01-2` | 8m 17s | 5m 00s | 1.66× |
| `session_02` | 17m 21s | 11m 31s | 1.51× |
| `session_02-2` | 14m 07s | 9m 46s | 1.44× |
| `session_03` | 33m 47s | 23m 43s | 1.42× |
| `session_03-2` | 11m 01s | 7m 25s | 1.48× |
| **Total** | **102m 02s** | **68m 44s** | **1.48×** |

Windows took **32.6% less time** across the six runs, including dashboard
rendering. Stage 1 ran 2.04× faster on Windows, while the Mac rendered the
dashboards 1.40× faster. These measurements describe the two tested systems.

One clip ended two frames later on Windows, and three shooting keyframes
differed by one frame. See the [verification report](evaluation/cross_platform/README.md)
for the affected shots, position differences and timings by stage.

## Results

All six original MP4 files were processed from frame zero through dashboard
rendering on Apple MPS. The six runs took about 102 minutes in total.
The chart, dashboard and shot tables for each session use the same projection.
The [evaluation](evaluation/results/) matches these predictions to the original
Excel logs. Use the hand-drawn comparisons for a visual check of shooting locations.

| Session | Manual | Detected | Actual makes | Predicted makes | Correct / matched | Files |
|---|---:|---:|---:|---:|---:|---|
| `session_01` | 14 | 14 | 4 | 4 | 14/14 | [Chart](outputs/session_01/final/court_outcomes.png) · [Video](outputs/session_01/final/basketball.mp4) · [Shots](outputs/session_01/final/shot_results.csv) · [Hand-drawn](evaluation/results/session_01/handdrawn_comparison.png) · [Excel](evaluation/results/session_01/court_outcomes_comparison.png) |
| `session_01-2` | 7 | 7 | 3 | 3 | 7/7 | [Chart](outputs/session_01-2/final/court_outcomes.png) · [Video](outputs/session_01-2/final/basketball.mp4) · [Shots](outputs/session_01-2/final/shot_results.csv) · [Hand-drawn](evaluation/results/session_01-2/handdrawn_comparison.png) · [Excel](evaluation/results/session_01-2/court_outcomes_comparison.png) |
| `session_02` | 14 | 14 | 9 | 8 | 13/14 | [Chart](outputs/session_02/final/court_outcomes.png) · [Video](outputs/session_02/final/basketball.mp4) · [Shots](outputs/session_02/final/shot_results.csv) · [Hand-drawn](evaluation/results/session_02/handdrawn_comparison.png) · [Excel](evaluation/results/session_02/court_outcomes_comparison.png) |
| `session_02-2` | 12 | 12 | 7 | 9 | 10/12 | [Chart](outputs/session_02-2/final/court_outcomes.png) · [Video](outputs/session_02-2/final/basketball.mp4) · [Shots](outputs/session_02-2/final/shot_results.csv) · [Hand-drawn](evaluation/results/session_02-2/handdrawn_comparison.png) · [Excel](evaluation/results/session_02-2/court_outcomes_comparison.png) |
| `session_03` | 30 | 31 | 15 | 17 | 26/30 | [Chart](outputs/session_03/final/court_outcomes.png) · [Video](outputs/session_03/final/basketball.mp4) · [Shots](outputs/session_03/final/shot_results.csv) · [Hand-drawn](evaluation/results/session_03/handdrawn_comparison.png) · [Excel](evaluation/results/session_03/court_outcomes_comparison.png) |
| `session_03-2` | 11 | 10 | 5 | 5 | 8/10 | [Chart](outputs/session_03-2/final/court_outcomes.png) · [Video](outputs/session_03-2/final/basketball.mp4) · [Shots](outputs/session_03-2/final/shot_results.csv) · [Hand-drawn](evaluation/results/session_03-2/handdrawn_comparison.png) · [Excel](evaluation/results/session_03-2/court_outcomes_comparison.png) |
| **Total** | **88** | **88** | **43** | **46** | **78/87** | |

| Split | Detection precision | Recall | F1 | Make/Miss on matches | End-to-end |
|---|---:|---:|---:|---:|---:|
| Development | 100.00% | 100.00% | 100.00% | 44/47 (93.62%) | 44/47 (93.62%) |
| Held out | 97.56% | 97.56% | 97.56% | 34/40 (85.00%) | 34/41 (82.93%) |
| All sessions | 98.86% | 98.86% | 98.86% | 78/87 (89.66%) | 78/88 (88.64%) |

The equal totals hide two detection errors. [Session 03](evaluation/results/session_03/evaluation.json)
had an extra candidate, shot 23, classified as Miss. [Session 03-2](evaluation/results/session_03-2/evaluation.json)
missed the annotated attempt at 70–73 seconds. Among the 87 matched shots,
three makes were classified as misses and six misses as makes.

**Court alignment.** Each session passed at least one independent marking
check at a P90 threshold of 15 source pixels. The table lists the strongest
passing marking and the number of shots outside each coverage region.

| Session | Passing marking | P90 (source px) | Outside fit hull | Outside fit + check hull |
|---|---|---:|---:|---:|
| `session_01` | Three-point arc | 14.7 | 10/14 | 3/14 |
| `session_01-2` | Left sideline | 1.5 | 5/7 | 4/7 |
| `session_02` | Left sideline | 3.0 | 12/14 | 10/14 |
| `session_02-2` | Left sideline | 3.0 | 10/12 | 9/12 |
| `session_03` | Left sideline | 1.5 | 28/31 | 4/31 |
| `session_03-2` | Left sideline | 3.0 | 7/10 | 5/10 |
| **Total** | | | **72/88** | **35/88** |

`outside_fit_hull` uses fitting samples only and supports comparison with the
baseline. `outside_validation_hull` adds samples from passing check markings.
The chart, dashboard and evaluation use the latter for dashed rings.
Coverage describes where the calibration has supporting observations.
It does not measure the accuracy of an individual shot location.

### Technical references

- [Stage 1 production guide](stage1_pipeline/README.md) covers tracking, shot detection, and the handoff. See also the [technical design](stage1/README.md) and [evaluation](stage1/STAGE1_RESULTS.md).
- [Stage 2 guide](stage2/README.md) covers court calibration, Make/Miss, and combined reports.
- [Progress Report guide](progress_report/README.md) documents dashboard plots, rendering, and the original CLI. The [saved dashboard preview](progress_report/outputs/session_02/basketball_visualization/dashboard_two_shots/basketball.mp4) shows the earlier recency markers.

## Limitations

- The six real recordings cover two camera views. A synthetic test exercises
  another perspective. Performance at new real camera angles remains unmeasured.
- A homography is estimated anew for each input video. The camera is assumed
  to remain stationary throughout each individual recording. Panning or zooming
  during a recording, cropping, occlusion, faint paint, or ambiguous line layouts
  can make a mapping unreliable or prevent calibration.
- The court template follows an approximate sketch. A passing held-out marking
  checks local alignment. Measuring shot-location accuracy requires independent
  ground-point labels, including for shots inside the coverage hull.
- Calibration quality and outcome classification are separate. The shot table
  can retain a Make/Miss result even when it cannot show a position.
- Development sessions were used to select parameters. The original split
  designates both session 03 views as held out. Their results were reviewed
  during cross-platform debugging and codec comparisons. Treat these scores
  as regression measurements. An independent estimate needs new recordings.

| Calibration status | Interpretation |
|---|---|
| `automatic_court_check_passed` | At least one held-out marking passed the image-space check and the layout was unambiguous |
| `unvalidated_preview` | Historical output with a fit that lacked a passing arc check. The current pipeline withholds coordinates when validation fails |
| `failed` | No usable calibration. Court coordinates remain null |
| `skipped_no_shots` | No retained attempts. The chart and table are empty and FG% is undefined |

## Repository guide

| Path | Purpose |
|---|---|
| [tests/](tests/) | Automated checks and six-session regression comparison |
| [stage1/](stage1/README.md) and [stage1_pipeline/](stage1_pipeline/README.md) | Original research, validation notebooks and standalone Stage 1 exporter |
| [stage2/](stage2/README.md) | Court calibration experiments and outcome research |
| [progress_report/](progress_report/README.md) | Original dashboard development and rendering tools |

For the Stage 1 research environment, install `stage1/requirements.txt` from
the repository root. It includes the runtime requirements by relative path.
The standalone tracker needs only its own requirements. To run the repository
tests, install the tracker dependencies and `openpyxl`, then run
`python -m unittest discover -s tests`.
