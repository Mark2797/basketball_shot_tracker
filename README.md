# Basketball Shot Tracker

Analyze a continuous practice recording of **one shooter, one ball and one hoop**
from a fixed camera. One command produces a shot chart, a per-attempt table
and a synchronized dashboard video. Each attempt includes its release time,
estimated shooting position and Make/Miss decision.

[Quick start](#quick-start) · [Directory structure](#directory-structure) · [Outputs](#outputs) · [Method](#method) · [Evaluation](#evaluation) · [Results](#results) · [Limitations](#limitations) · [Repository guide](#repository-guide)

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
│   ├── raw/                   # Original videos (local only)
│   └── annotations/           # Manual logs, hand-drawn maps and keyframes
├── outputs/<session>/         # One folder per input video
│   ├── final/                 # Dashboard, shot chart, CSV and JSON
│   ├── run.json               # Run settings and status
│   └── intermediate/          # Per-stage artifacts (local only)
├── evaluation/
│   ├── evaluate.py            # Compare predictions with manual labels
│   ├── baseline.json          # Original results for regression checks
│   └── results/               # Metrics and side-by-side comparisons
├── tests/                     # Unit and regression tests
├── stage1/                    # Original tracking research and notebooks
├── stage1_pipeline/           # Standalone Stage 1 exporter
├── stage2/                    # Calibration and outcome experiments
└── progress_report/           # Original dashboard development
```

The tracker runs the code inside `tracker_pipeline/stage1/` and
`tracker_pipeline/stage2/`. Changes to the top-level research folders
do not affect the tracker until you port them into `tracker_pipeline/`.

## Quick start

Use Python 3.12 on macOS or Linux. From the repository root, create a virtual
environment and install the tracker dependencies.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r tracker_pipeline/requirements.txt
python tracker_pipeline/run.py --video /path/to/practice.mp4
```

Replace the sample path with a real video. The six original recordings are
local files and are excluded from Git. With those recordings available, run
the following from the project root to reproduce all six sessions in a new directory.

```bash
for video in data/raw/session_*.mp4; do
  python tracker_pipeline/run.py --video "$video" --output rerun || break
done
```

Before running, choose a filename that
matches the camera view.

| Gym view | Filename convention | Example |
|---|---|---|
| First view | Any stem without a trailing `-2` | `session_01.mp4` |
| Second view | Stem ends in `-2` | `session_01-2.mp4` |

The suffix selects where to search for court markings. The tracker estimates
the homography from frame zero of that single video. No manual labels or
historical calibration files are needed.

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
2. **Map locations.** The selected camera profile narrows the search for the
   baseline, both lane lines and the free-throw line. Their intersections give
   an initial homography, refined against observed paint. The three-point arc
   serves as a separate alignment check. Coordinates use the width of the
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
marks a projection beyond the fitted region. A question mark identifies an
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

The [frozen baseline](evaluation/baseline.json) stores the original chart
hashes, shot timings, outcomes, coordinates and homographies. The historical
files remain available in Git at commit `1c20c1e`. Check the six published
sessions from the repository root.

```bash
python tests/compare_baseline.py outputs
```

This checks source hashes, chart bytes, shot timing, labels and projected
coordinates. If retained, the homographies are compared too. The absolute
tolerance for coordinates and matrix elements is 1e-8. This comparison
measures reproducibility. The Excel evaluation measures performance.

## Results

All six original MP4 files were processed from frame zero through dashboard
rendering on Apple MPS. The six runs took about 98 minutes in total.
The [current evaluation](evaluation/results/) pairs the resulting
JSON files with the manual Excel logs. All six sessions passed the regression
comparison, including byte-for-byte agreement on the court charts.

[Summary CSV](evaluation/results/summary.csv) · [Detailed metrics](evaluation/results/summary.json) · [Confusion matrix](evaluation/results/confusion_matrix.png)

| Session | Manual | Detected | Actual makes | Predicted makes | Correct / matched | Files |
|---|---:|---:|---:|---:|---:|---|
| `session_01` | 14 | 14 | 4 | 4 | 14/14 | [Chart](outputs/session_01/final/court_outcomes.png) · [Video](outputs/session_01/final/basketball.mp4) · [Shots](outputs/session_01/final/shot_results.csv) · [Hand-drawn](evaluation/results/session_01/handdrawn_comparison.png) · [Excel](evaluation/results/session_01/court_outcomes_comparison.png) |
| `session_01-2` | 7 | 7 | 3 | 3 | 7/7 | [Chart](outputs/session_01-2/final/court_outcomes.png) · [Video](outputs/session_01-2/final/basketball.mp4) · [Shots](outputs/session_01-2/final/shot_results.csv) · [Hand-drawn](evaluation/results/session_01-2/handdrawn_comparison.png) · [Excel](evaluation/results/session_01-2/court_outcomes_comparison.png) |
| `session_02` | 14 | 14 | 9 | 8 | 13/14 | [Chart](outputs/session_02/final/court_outcomes.png) · [Video](outputs/session_02/final/basketball.mp4) · [Shots](outputs/session_02/final/shot_results.csv) · [Hand-drawn](evaluation/results/session_02/handdrawn_comparison.png) · [Excel](evaluation/results/session_02/court_outcomes_comparison.png) |
| `session_02-2` | 12 | 12 | 7 | 8 | 11/12 | [Chart](outputs/session_02-2/final/court_outcomes.png) · [Video](outputs/session_02-2/final/basketball.mp4) · [Shots](outputs/session_02-2/final/shot_results.csv) · [Hand-drawn](evaluation/results/session_02-2/handdrawn_comparison.png) · [Excel](evaluation/results/session_02-2/court_outcomes_comparison.png) |
| `session_03` | 30 | 31 | 15 | 17 | 26/30 | [Chart](outputs/session_03/final/court_outcomes.png) · [Video](outputs/session_03/final/basketball.mp4) · [Shots](outputs/session_03/final/shot_results.csv) · [Hand-drawn](evaluation/results/session_03/handdrawn_comparison.png) · [Excel](evaluation/results/session_03/court_outcomes_comparison.png) |
| `session_03-2` | 11 | 10 | 5 | 5 | 8/10 | [Chart](outputs/session_03-2/final/court_outcomes.png) · [Video](outputs/session_03-2/final/basketball.mp4) · [Shots](outputs/session_03-2/final/shot_results.csv) · [Hand-drawn](evaluation/results/session_03-2/handdrawn_comparison.png) · [Excel](evaluation/results/session_03-2/court_outcomes_comparison.png) |
| **Total** | **88** | **88** | **43** | **45** | **79/87** | |

| Split | Detection precision | Recall | F1 | Make/Miss on matches | End-to-end |
|---|---:|---:|---:|---:|---:|
| Development | 100.00% | 100.00% | 100.00% | 45/47 (95.74%) | 45/47 (95.74%) |
| Held out | 97.56% | 97.56% | 97.56% | 34/40 (85.00%) | 34/41 (82.93%) |
| All sessions | 98.86% | 98.86% | 98.86% | 79/87 (90.80%) | 79/88 (89.77%) |

The equal totals hide two detection errors. [Session 03](evaluation/results/session_03/evaluation.json)
had an extra candidate, shot 23, classified as Miss. [Session 03-2](evaluation/results/session_03-2/evaluation.json)
missed the annotated attempt at 70–73 seconds. Among the 87 matched shots,
three makes were classified as misses and five misses as makes.

**Location quality.** All six projections have `unvalidated_preview` status.
The Excel panels share predicted positions. Use the hand-drawn maps for
visual review. A dashed ring means that the estimated ground point falls
outside the convex hull of the pixels used to fit the four straight markings.
This is a per-shot flag, separate from the session-level arc check.

### Technical references

- [Stage 1 production guide](stage1_pipeline/README.md) covers tracking, shot detection, and the handoff. See also the [technical design](stage1/README.md) and [evaluation](stage1/STAGE1_RESULTS.md).
- [Stage 2 guide](stage2/README.md) covers court calibration, Make/Miss, and combined reports.
- [Progress Report guide](progress_report/README.md) documents dashboard plots, rendering, and the original CLI. The [saved dashboard preview](progress_report/outputs/session_02/basketball_visualization/dashboard_two_shots/basketball.mp4) shows the earlier recency markers.

## Limitations

- The two camera profiles use fixed search regions. Changes in camera tilt,
  zoom, framing or court markings can prevent a fit or select incorrect lines.
  A filename selects the view even if the image content differs.
- The court template follows an approximate sketch. A successful arc check
  measures alignment, and independent position labels would be needed to
  measure location accuracy.
- Calibration quality and outcome classification are separate. The shot table
  can retain a Make/Miss result even when it cannot show a position.
- Development sessions were used to select parameters. The held-out split
  excludes those sessions. Earlier unlabeled outputs were inspected during
  development, as recorded in the [Stage 1 report](stage1/STAGE1_RESULTS.md).

| Calibration status | Interpretation |
|---|---|
| `automatic_arc_check_passed` | Straight markings and the independent arc pass the image-space checks |
| `unvalidated_preview` | The straight fit succeeded but the arc check failed or lacked evidence. Treat plotted locations as provisional |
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
