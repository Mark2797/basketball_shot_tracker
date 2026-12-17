# Stage 2 — Court projection and Make/Miss

Stage 2 projects Stage 1 shooting locations onto a 2D half court and predicts
Make/Miss from the shot clips. The [combined report](#makemiss-half-court-reports)
shows both results and retains the calibration and localization flags.

## Current calibration — automatic court geometry (standalone tracker)

The production implementation is in [tracker_pipeline/stage2/auto_court_geometry.py](../tracker_pipeline/stage2/auto_court_geometry.py), called by [tracker_pipeline/run.py](../tracker_pipeline/run.py). It estimates a new image-to-court homography from the reference frame of each input video, supporting different camera positions and viewing angles. The camera is assumed to remain stationary throughout each individual recording. Court layouts are inferred from detected paint lines and geometric constraints; the video filename is only the session name. No fixed `SEARCH_BANDS`, camera profiles, manual points, or saved homographies are required.

```bash
python tracker_pipeline/run.py --video /path/to/practice.mp4 --output outputs
```

### Fitting and validation

1. Detect candidate straight markings and rank possible court layouts using their geometry. Matching Stage 1 person and hoop detections can mask occlusions and help rank candidates.
2. Fit the baseline between the lane sides, both lane sides, the free-throw line and, when usable, the free-throw semicircle. Refine the homography using observed paint centers and the relative court template.
3. Check the left/right sidelines and outer three-point arc using observations excluded from homography fitting. Require at least one passing marking and reject competing ambiguous layouts. Thresholds are 4 px for fitted straight markings, 6 px for the fitted free-throw arc, and 10 px for checks in the working image (longest side 1280 px); diagnostics convert them to source-image pixels.

The projection status is `automatic_court_check_passed` on acceptance, `failed` on rejection, or `skipped_no_shots` for an empty handoff. Rejected calibrations retain diagnostics and Make/Miss results with null court coordinates. The historical `unvalidated_preview` status belongs to earlier versions. Inspect `intermediate/stage2/court_calibration/line_validation.json`, `line_validation_overlay.png`, and `court_projection.json` after a standalone run.

### Current six-session results

The current chart, CSV and JSON are published together in `outputs/<session>/final/`. Dashboard videos and published evaluation comparisons still use the historical projection. The archived baseline chart and tables are in `outputs/legacy_fixed_view/<session>/final/`.

Stage 2 was replayed from identical saved Stage 1 reference frames, tracking data, and 88 candidates. All six passed a held-out marking check and all 88 have drawable positions. Make/Miss labels matched the historical baseline. This replay did not rerun Stage 1 or render the dashboard from original videos.

| Session | Current chart | Passing marking | P90 (px) | Old fit hull outside | New fit hull outside | New joint hull outside |
|---|---|---|---:|---:|---:|---:|
| `session_01` | [PNG](../outputs/auto_calibration_half_courts/session_01_half_court.png) | Three-point arc | 14.7 | 7/14 | 10/14 | 3/14 |
| `session_01-2` | [PNG](../outputs/auto_calibration_half_courts/session_01-2_half_court.png) | Left sideline | 1.5 | 3/7 | 5/7 | 4/7 |
| `session_02` | [PNG](../outputs/auto_calibration_half_courts/session_02_half_court.png) | Left sideline | 3.0 | 13/14 | 12/14 | 10/14 |
| `session_02-2` | [PNG](../outputs/auto_calibration_half_courts/session_02-2_half_court.png) | Left sideline | 3.0 | 11/12 | 10/12 | 9/12 |
| `session_03` | [PNG](../outputs/auto_calibration_half_courts/session_03_half_court.png) | Left sideline | 1.5 | 26/31 | 29/31 | 4/31 |
| `session_03-2` | [PNG](../outputs/auto_calibration_half_courts/session_03-2_half_court.png) | Left sideline | 3.0 | 4/10 | 7/10 | 5/10 |
| **Total** | | | | **64/88** | **73/88** | **35/88** |

The three-point arc or sideline columns identify the strongest passing check. All six source-image check thresholds were 15 px. The [old/new zone comparison](../outputs/shot_zone_comparison/shot_zone_comparison.png) shows that only three shots changed zones under the same sketch boundaries (session_03, IDs 16, 17, 31). The [per-shot CSV](../outputs/shot_zone_comparison/shot_zone_comparison.csv) includes the relative coordinate shifts.

### Current limitations

- A new homography is estimated for each input video. The camera is assumed to remain stationary throughout that recording. Panning or zooming during recording, lens distortion, occlusions, weak paint, cropping, and competing court markings can reduce reliability or prevent calibration.
- The four straight features must be supported; the court layout search, geometric priors, and fixed relative template constrain the range of usable views. Generalization beyond the six real sessions and a synthetic alternate-view test remains unmeasured.
- `outside_fit_hull` flags extrapolation beyond fitted samples. The shorter baseline used by the new fit explains the increase from 64 to 73; `outside_validation_hull` adds passing check samples, leaving 35 outside. The chart uses the latter for dashed rings. These are spatial support indicators; the actual position error is unknown.
- A passing held-out marking measures local template alignment. The template is approximate, positions are relative to its width, and independent ground-point truth is needed to measure spatial accuracy.

## Historical Stage 2 workflows and results

The sections below preserve the earlier fixed-view calibration, manual annotation, alternative constraints, and research tools under `stage2/`. Their camera-profile arguments, preview statuses, output paths, and experiments describe their respective versions. The production entry point above uses the current automatic geometry implementation.

## Make/Miss half-court reports

Green circles mark **Make**, red crosses mark **Miss**, and gray squares mark
**Unknown**. A dashed ring marks extrapolation outside the validation hull when
available, or outside the fit hull otherwise. A `?` by the shot ID marks an
uncertain Stage 1 location. Every projected candidate remains in the JSON and
CSV. Candidates reviewed as invalid and candidates without a drawable position
are omitted from the chart and counted in its footer.

The six charts below come from the standalone tracker in
`outputs/legacy_fixed_view/<session>/final/`. They match the original Stage 2 chart checksums
in the [regression baseline](../evaluation/baseline.json). All six have
`unvalidated_preview` recorded as `calibration_status` in `shot_results.json`.

| Session | Half-court chart | Candidates | Make | Miss |
|---|---|---:|---:|---:|
| `session_01` | [PNG](../outputs/legacy_fixed_view/session_01/final/court_outcomes.png) | 14 | 4 | 10 |
| `session_01-2` | [PNG](../outputs/legacy_fixed_view/session_01-2/final/court_outcomes.png) | 7 | 3 | 4 |
| `session_02` | [PNG](../outputs/legacy_fixed_view/session_02/final/court_outcomes.png) | 14 | 8 | 6 |
| `session_02-2` | [PNG](../outputs/legacy_fixed_view/session_02-2/final/court_outcomes.png) | 12 | 8 | 4 |
| `session_03` | [PNG](../outputs/legacy_fixed_view/session_03/final/court_outcomes.png) | 31 | 17 | 14 |
| `session_03-2` | [PNG](../outputs/legacy_fixed_view/session_03-2/final/court_outcomes.png) | 10 | 5 | 5 |

### Report from an existing projection

```bash
session_dir=stage2/stage_2_outputs/session_02
python -m stage2.court_model report \
  "$session_dir/runs/custom_auto_reference_v1/court_projection.json" \
  "$session_dir/runs/custom_auto_outcomes_next"
```

A report uses the outcome path stored in the projection. Pass `--outcomes PATH`
to select another outcome file for the same Stage 1 handoff. The tool checks the
session, exact manifest hash, and shot IDs before writing `shot_results.json`,
`shot_results.csv`, `court_outcomes.png`, and `run.json` in a new directory.
Reports for projections created with `--shot-id` include that projected subset.

### Predict, project, and report a Stage 1 handoff

```bash
handoff=outputs/session_02/stage1_output
session_dir=stage2/stage_2_outputs/session_02
outcomes="$session_dir/shot_outcomes_next.json"
projection="$session_dir/runs/custom_auto_reference_next"

python -m stage2.make_miss predict "$handoff" --outcomes "$outcomes"
python -m stage2.court_model auto-project "$handoff" "$projection" \
  --camera camera_1 --outcomes "$outcomes"
python -m stage2.court_model report "$projection/court_projection.json" \
  "$session_dir/runs/custom_auto_outcomes_next"
```

Choose new output paths for each run. For a manually calibrated court, use
`project` or `reuse-h` with the same `--outcomes` path. Prediction reads the Stage 1
manifest, each shot's `frames.json`, and its clip. Pass `--raw-detections PATH`
to supply the matching Stage 1 intermediate cache for additional ball detections.
Only the labeled evaluation commands require `openpyxl` and the Excel annotations.

Each prediction uses three cues: the ball crossing through the hoop, the change
in hoop-box area, and motion in the net. The two numeric thresholds are frozen at
`0.13855` and `1.4605`. Net motion is normalized across the session and is
unavailable with fewer than two distinct positive scores. Two observed cues
must agree to label a shot `make` or `miss`. Missing or conflicting evidence
can produce `unknown`. The confidence field reports agreement between cues.

## Automatic projection from one reference frame

The automatic workflow is an alternative to [manual landmark annotation](#annotation-arguments).
Both project Stage 1 ground-contact points onto the same custom court sketch.

```bash
python -m stage2.court_model auto-project outputs/session_01/stage1_output \
  stage2/stage_2_outputs/session_01/runs/custom_auto_reference_next \
  --camera camera_1
```

Select `camera_1` for the first existing gym view and `camera_2` for the second.
The command detects the baseline, two lane sides and free-throw line in the Stage 1
reference frame, then fits an image-to-court homography for the existing custom sketch.
It needs no manual points or previously saved H. Choose a new run directory.

Open `run.json` for the shot chart, projected positions and `line_validation_overlay.png`.
The overlay shows the detected markings and the sketch projected into the reference frame.
The outer arc is reserved for an independent check. If the lane fit passes but the arc is
missing or exceeds the 15-image-pixel P90 threshold, the chart and JSON are marked
`unvalidated_preview`. The sketch uses approximate proportions and shots outside the
observed fit area are flagged as extrapolated. Use `--require-arc-check` to require the
arc check. A rejected fit exits with code 2 and saves the line report and overlay.

### Six automatic half-court previews

The six PNGs are grouped in [`half_court_auto_previews/`](stage_2_outputs/half_court_auto_previews/).
Each is a copy of its session's `runs/custom_auto_reference_v1/court_chart.png`.
The per-session run folders also retain the coordinates, homography, and line diagnostics.

| Session | Half-court PNG | Plotted candidates | Outside fit area |
|---|---|---:|---:|
| `session_01` | [PNG](stage_2_outputs/half_court_auto_previews/session_01_half_court.png) | 14 | 7 |
| `session_01-2` | [PNG](stage_2_outputs/half_court_auto_previews/session_01-2_half_court.png) | 7 | 3 |
| `session_02` | [PNG](stage_2_outputs/half_court_auto_previews/session_02_half_court.png) | 14 | 13 |
| `session_02-2` | [PNG](stage_2_outputs/half_court_auto_previews/session_02-2_half_court.png) | 12 | 11 |
| `session_03` | [PNG](stage_2_outputs/half_court_auto_previews/session_03_half_court.png) | 31 | 26 |
| `session_03-2` | [PNG](stage_2_outputs/half_court_auto_previews/session_03-2_half_court.png) | 10 | 4 |

All six are `unvalidated_preview` because their independent three-point arc
checks exceeded 15 image pixels at P90. Red markers indicate extrapolation beyond
the fitted area. The [separate two-shot Session 02 demo](../progress_report/outputs/session_02/automatic_two_shots/half_court.png)
shows only shots 1 and 2.

### Compare manual and automatic half-court charts

[`half_court_manual_comparisons/`](stage_2_outputs/half_court_manual_comparisons/)
contains a standalone chart and a side-by-side comparison for each session.
Both panels use the same court sketch and Stage 1 shot IDs. The left panel
uses landmarks clicked on the target video for `session_01` and `session_01-2`.
For the other four sessions, it uses the saved manual H from the matching view;
alignment on those target videos remains unvalidated. The right panel uses the
automatic fit from each session's own reference frame.

## Court-line calibration experiment

This workflow uses the existing custom sketch as the shared destination in relative court units. The [TVCalib paper](https://openaccess.thecvf.com/content/WACV2023/papers/Theiner_TVCalib_Camera_Calibration_for_Sports_Field_Registration_in_Soccer_WACV_2023_paper.pdf) motivates the image-space marking loss. Here the solver refines a floor homography with NumPy and OpenCV using reviewed samples of straight markings and arcs.

### Automatic fit trial for the two fixed views

```bash
python -m stage2.auto_court outputs/session_01/stage1_output \
  stage2/stage_2_outputs/session_01/diagnostics/automatic_line_trial_next
```

The trial loads the reference image, finds straight fragments with OpenCV and samples the dark paint near fragments with consistent orientation and location. It initializes H from the detected intersections and refines it with the same marking loss as the reviewed workflow. The search bands are specific to the two gym camera setups. The session suffix `-2` selects the second profile, and `--camera` can override it. The trial takes no calibration annotation or previously fitted H.

The current trial also detects the visible outer stripe independently in the original frame. It follows dark paint across the image and checks for observed samples in three horizontal regions. When the Stage 1 tracking cache has a person box for the reference frame, the detector excludes pixels covered by that box. The arc samples are never passed to the homography solver. This follows [KaliCalib](https://arxiv.org/html/2209.07795#S3.SS5) in spreading observations across the image. The detector here uses image processing for the two fixed views. KaliCalib predicts court keypoints with a trained network.

All six runs in `stage2/stage_2_outputs/<session>/diagnostics/automatic_line_trial_v2/` found the visible arc. The check produced 21.4–68.1 image-pixel P90 error against the drawn template, above the 15-pixel limit. A failed or insufficient check exits with code 2 after writing `automatic_fit.json` and `automatic_overlay.png`. These trial commands save candidate geometry and do not publish shot coordinates.

To compare the drawn arc with a curve estimated automatically from separate reference sessions, run:

```bash
python -m stage2.compare_auto_arc outputs outputs/court_template/automatic_arc_comparison_next \
  --learn session_01 session_01-2 --evaluate session_02 session_02-2 session_03 session_03-2
```

The saved comparison in `outputs/court_template/automatic_arc_comparison_v1/` keeps the target homographies fixed. It compares both curves on identical target samples inside the range visible in both reference sessions. For the four target sessions, the drawn arc gave 15.6–36.5 px P90 and the transferred arc gave 2.9–7.5 px P90. The report includes the number of scored samples and leaves the hand-drawn template intact.

### Automatic shot projection with two independent checks

```bash
python -m stage2.auto_project outputs custom_auto_validated_next
```

The batch recomputes the straight-line homographies from all six reference frames. The outer arc and right sideline are independently detected in raw frames and excluded from H fitting. For each target, both views of its numbered session are excluded from the reference pool. The arc uses both camera setups from the other sessions. The sideline uses the same camera setup so it can be compared over an observed interval, even where the first camera sees only a short section. Each check requires sufficient overlap and P90 at or below 15 original-image pixels. The report also records the errors against the sketch's original arc and sideline for comparison. The shot chart always uses the original relative court.

The saved `custom_auto_validated_v1` run passed only for `session_01-2` (arc 6.2 px, sideline 14.4 px), yielding seven shot positions, three outside the hull of all fit and scored check samples. Use `outside_validation_hull` for that coverage flag and `outside_fit_hull` for the original fit-only flag. The other five sessions have only diagnostic images and JSON. The batch summary is in `outputs/court_template/custom_auto_validated_v1/summary.json`.

### Fit the detected three-point arc in the reference frame

```bash
python -m stage2.auto_project outputs custom_auto_reference_arc_fit_next --fit-arc
```

This experiment fits the four straight markings and the detected three-point
arc. It constructs the reference arc from the other numbered sessions and
excludes both views of the target session. The shot chart still uses the original
court sketch.

It compares the straight-only and arc fits using the same independently
detected right-sideline points and the same sideline reference from other
sessions in the same camera view. Both comparisons use the overlap selected
with the straight-only H. A run exports shot positions when all four fitted
straight markings are within 5 image pixels at P90 and the held-out right
sideline is within 15 pixels. Each view saves a line report and overlay. The
batch summary is in `outputs/court_template/<run_name>/summary.json`.

### Compare four sets of reference-frame constraints

```bash
python -m stage2.auto_project outputs custom_auto_constraint_comparison_next --compare-constraints
```

This experiment compares four combinations on the same reference frames.
A fits four straight markings, B adds the observed three-point arc, C adds
the observed free-throw semicircle, and D adds both arcs. Free-throw reference
traces come from the same camera view in the other numbered sessions.
The right sideline stays out of the fit. Each view scores all four estimates
against the same sideline reference and detected points selected with A.

The table reports right-sideline P90 error in original-image pixels (lower is
better). **Bold** indicates that the result passed both gates: sideline P90
at most 15 px and P90 at most 5 px for each of the four fitted straight markings.

| Session | A: Four straight markings | B: Add three-point arc | C: Add free-throw semicircle | D: Add both arcs |
|---|---:|---:|---:|---:|
| `session_01` | 49.9 | 50.1 | **1.8** | 65.5 |
| `session_01-2` | **14.4** | 59.8 | 15.8 | 55.6 |
| `session_02` | 18.2 | 115.6 | 33.2 | 130.3 |
| `session_02-2` | 19.9 | 15.7 | **13.2** | 15.9 |
| `session_03` | 36.4 | 25.5 | **14.1** | 21.8 |
| `session_03-2` | 40.5 | **6.4** | **8.0** | **4.5** |
| **Passed** | **1/6** | **1/6** | **4/6** | **1/6** |

**Selected configuration in this historical experiment: C**, the four straight markings plus the observed
free-throw semicircle. It passed on four of the six videos and improved the
sideline error over A on four. A alone passed on `session_01-2`, and none
passed on `session_02`. This selection reflects the six-video comparison
of court alignment. Shot-location accuracy still needs independent ground truth.

See the [saved session 01 comparison](stage_2_outputs/session_01/runs/custom_auto_constraint_comparison_v1/constraint_comparison.json) for the per-view measurements.
New batch summaries are written to `outputs/court_template/<run_name>/summary.json`.
Each session stores a comparison report and four named overlays in its run
directory. The standalone `auto-project` command uses the four-straight-marking fit.

### Multi-frame background and outer-arc fit

```bash
python -m stage2.auto_project outputs custom_auto_multiframe_next --multiframe
```

This variant reads the Stage 1 shot clips and samples up to 48 unique source frames per session. It tracks floor points against the reference image and uses at least eight stable frames for a masked median background. The Stage 1 person boxes provide the masks. The frame report records the floor drift and why sampled frames were dropped. The background support image identifies pixels with observations in at least 25% of the accepted frames and a minimum of three frames.

The outer arc from other sessions supplies an additional fit constraint over the observed overlap. The right sideline and free-throw semicircle are held out. The scored points and their reference geometry are fixed across the single-frame, background straight-line, and background straight-plus-arc fits. References fall back to a single frame if their backgrounds lack usable observations. Each target's two views are excluded from its reference pool. The final fit requires both independent P90 errors to be at or below 15 px.

`outputs/court_template/custom_auto_multiframe_v1/summary.json` records the six-session run. `session_02-2` passed both checks (right sideline 14.6 px, free-throw arc 1.1 px) and exported 12 candidate positions, four outside the validation hull. `session_01` and `session_02` had too few stable frames. The other three sessions did not pass both line checks. Each session's run directory includes the background, support mask, validation report, and overlay.

### Reviewed fit and independent checks

```bash
session=session_01
handoff="outputs/${session}/stage1_output"
stage2_root="stage2/stage_2_outputs/${session}"
review_dir="${stage2_root}/line_review/custom_lines_next"
confirmed="${review_dir}/confirmed.json"

python -m stage2.court_lines prepare "$handoff" "$review_dir" \
  --annotation "stage2/annotations/${session}/court_v1.json"
python -m stage2.court_lines review "$handoff" "$review_dir/line_review.json" "$confirmed"
python -m stage2.court_lines fit "$handoff" "$confirmed" "${stage2_root}/runs/custom_lines_next"
```

For sessions without point annotations, use `--reuse-from <court_projection.json>` in `prepare` with the existing raw custom projection from `session_01` (same group) or `session_01-2` (group ending in `-2`). This only seeds the search. You confirm a fresh set of image samples and fit a fresh H for the target session.

In the review window, select a named marking at right. Yellow marks are suggestions near the seed. Press **A** to copy the suggestions for that marking, right click misplaced samples to remove them, and left click the painted center to add samples. Press **X** to clear a marking. Use **C** to reserve a whole marking and click its visible paint directly. In check mode the window hides seed predictions and disables copying suggestions. Use **F** to return the selected marking to fit mode. Switching roles clears that marking's samples. Confirm at least three fit markings spread across the floor and at least one separate check marking. Each marked feature needs at least three spaced samples. Press **S** to save or **Esc** to cancel.

`fit` reports median, P90 and maximum distances per marking before and after refinement, in original image pixels. The default threshold is 15 px at P90 for each reviewed marking. The check marking supplies no samples to the optimizer, and a target image seed landmark on that marking also disqualifies it as a check. The same threshold also catches fit markings that the model cannot explain. If a check fails, `fit` exits with code 2 and writes `line_validation.json` and `line_validation_overlay.png`. The overlay shows the initial and refined projections side by side with green fit samples and blue check samples. Accepted runs also use the standard Stage 2 projection artifacts. Shot locations beyond the hull of the fit samples are marked as extrapolated.

In the reviewed runs under `stage2/stage_2_outputs/<session>/runs/custom_lines_reviewed_v1/`, the lane and baseline were used for fitting and the outer arc was held out. The sketch's outer arc remained outside the threshold in all six views. The runs contain diagnostics for inspection. The existing point-based outputs remain available as separate experiments.

| Session | Held-out outer arc P90, initial → refined |
|---|---:|
| session_01 | 50.1 → 35.1 px |
| session_01-2 | 67.4 → 59.7 px |
| session_02 | 42.1 → 21.7 px |
| session_02-2 | 95.6 → 62.5 px |
| session_03 | 55.1 → 23.5 px |
| session_03-2 | 90.6 → 70.0 px |

## 1. Start here: files and current results

```text
stage2/
  README.md / README_ch.md         # English / local ignored Chinese guide
  court_model.py                  # annotation, projection, and report CLI
  make_miss.py                    # session prediction and evaluation
  outcome_report.py               # outcome join, CSV, and half-court chart
  court_annotator.py              # point-selection UI
  custom_court.py                 # current template
  geometry.py                     # loading, H fitting, point transforms
  artifacts.py                    # JSON, provenance, outcome preservation
  distortion.py / compare_court.py
  annotations/                    # manual court annotations, grouped or named by session
  tests/                          # current and retained legacy tests
  legacy/manual_court.py          # old rectangle prototype, not the main CLI
stage2/stage_2_outputs/<session>/
  shot_outcomes.json              # shared predicted or reviewed outcomes
  runs/<run_name>/
    run.json                      # index: start here
    calibration.json              # exact annotation snapshot
    court_projection.json         # H + positions + Stage 1 asset references
    shot_locations.csv
    court_chart.png
    source_overlay.png
    court_lines_overlay.png
  diagnostics/                    # rejected calibration evidence
```

Documentation is kept here in `stage2/`. `README_ch.md` is a local Chinese counterpart ignored by Git. Stage 1 data, models and evaluation annotations were retained. The previous flat output folders were moved into `runs/`; H and all shot coordinates were checked against the original outputs during migration.

Stage 2 outputs are grouped by session directory name in `stage2/stage_2_outputs/`.
Use distinct session names for different videos. `auto_project` and
`compare_auto_arc` accept `--output-root` to use a different parent directory;
their positional `root` still identifies the Stage 1 session inputs.

| Video/run | Positions | Check errors (template px) | Status |
|---|---:|---|---|
| session_01 / `custom_preview_v1_all_shots` | 14 | 16.9 / 84.1 | Unvalidated preview; 10 positions outside fit hull |
| session_01 / `custom_raw_v1_all_shots` | 14 | 14.75 | One-check calibration passed the gate; 10 positions outside fit hull |
| session_01-2 / `custom_raw_v1` | 7 | 6.05 | One-check calibration passed the gate; 5 positions outside fit hull |

**Open JSON directly:**

- session_01: [run index](stage_2_outputs/session_01/runs/custom_preview_v1_all_shots/run.json), [positions](stage_2_outputs/session_01/runs/custom_preview_v1_all_shots/court_projection.json), [shared outcomes](stage_2_outputs/session_01/shot_outcomes.json).
- session_01-2: [run index](stage_2_outputs/session_01-2/runs/custom_raw_v1/run.json), [positions](stage_2_outputs/session_01-2/runs/custom_raw_v1/court_projection.json), [shared outcomes](stage_2_outputs/session_01-2/shot_outcomes.json).
- The additional session_01 raw result has its own [run index](stage_2_outputs/session_01/runs/custom_raw_v1_all_shots/run.json). It uses the separately saved `annotations/session_01/court_v1.json`, not the recovered two-check preview annotation.

### Shot chart legend

| Color | Meaning |
|---|---|
| Blue | The shot’s ground point is inside the area enclosed by the landmarks used to fit H, and its location status is `estimated`. |
| Red | The ground point is outside that area, so its position is extrapolated using H. This color also takes priority when the location status is `uncertain`. |
| Orange | The ground point is inside the fit area and its location status is `uncertain`. |

Numbers are shot IDs within each video. Colors describe location estimates and calibration coverage. Make/miss is recorded separately. The charts below use original image coordinates.

### session_01: 14-point preview

![session_01 unvalidated projection](stage_2_outputs/session_01/runs/custom_preview_v1_all_shots/court_chart.png)

The four fit points are 1–4; points 6 and 8 are checks. The 84.1-pixel residual exceeds the default 30-pixel gate; `--preview-only` allows visualization without declaring acceptance. The saved annotation was recovered from the six previously inspected correspondences; the recovery note is preserved. Ten points are extrapolated, though all fourteen are inside the canvas.

### session_01-2: 7-point v1 result

![session_01-2 v1 projection](stage_2_outputs/session_01-2/runs/custom_raw_v1/court_chart.png)

Four points (1–4) fit H; point 6 is the single check. A 6.05-pixel check residual does not establish whole-court accuracy; five positions are extrapolated and the outer floor arc still differs from the template. Migration added provenance and JSON indexing without changing the projection geometry.

The views were independently trimmed, so their IDs/timestamps are not synchronized. Do not compare different check points' residuals as a direct accuracy ranking. For session_01-2, `court_v1.json` fits 1–4 and checks 6; `court_v2_rejected.json` fits 1–4,6,7,8 and checks 9,10. Its 115.5/82.8-pixel check errors failed; evidence remains in [diagnostics](stage_2_outputs/session_01-2/diagnostics/custom_v2_diagnostics/calibration_diagnostics.json). **v1/v2 are annotation versions, not raw/distortion-corrected versions.**

## 2. What Stage 2 reads from Stage 1

```text
ONE video's Stage 1 manifest + reference frame + court annotation
                          |
                 image-to-court homography H
                          |
          ground_contact_point -> H -> relative court position
                          |
         chart + projection JSON + CSV + link to shared outcomes
```

Each video gets its own H; cross-camera alignment and ORB are not required. The destination is the custom court, not another camera image. Ground points are transformed, not the whole video into a bird's-eye recording.

| Current projection input | Fields/use |
|---|---|
| `outputs/<session>/stage1_output/stage1_manifest.json` | Schema `1.0`, `metadata.width/height`, `reference_frame.path`, and retained `shots[]`; exact file bytes are hashed for provenance |
| Reference image from `reference_frame.path` | Usually `reference_frame.png`; calibration and source overlays |
| Shot location fields | `shot_id`, `ground_contact_point`, `keyframe.source_timestamp`, `localization_status` |
| Separate court annotation JSON | Template, image size and manual correspondences, each marked `fit` or `check` |
| Optional `--distortion` JSON | Accepted restricted radial model for a corrected projection |

Stage 1 estimates the last grounded pre-takeoff frame or a fallback. The preferred point is `(mean ankle x, person-box bottom y)`; otherwise it uses the person box's bottom center. Unavailable points are null. These are approximate original-image pixels, not measured court coordinates. H does not fix a wrong Stage 1 point.

The projection JSON retains `original_shot_id`, `candidate_id`, `release`, `keyframe`, `point_method`, and `source_assets` for tracing candidate results. `make_miss predict` consumes the clip and ball/hoop observations directly from the Stage 1 handoff. Asset paths resolve relative to the input manifest's directory. The predictor uses the stored source and clip timestamps.

Keep the complete Stage 1 handoff. No inference rerun is needed. See the [Stage 1 interface](../stage1_pipeline/README.md) and [algorithm description](../stage1/README.md).

## 3. Commands

Install NumPy and OpenCV in your Python environment. Stage 2 has been tested with Python 3.12. The annotation window requires the GUI-enabled `opencv-python` package. Run the commands below from the project root.

```bash
python -m pip install numpy opencv-python
```

### Choose the video and paths

To switch videos, change `session` on the first line and rerun the whole variable block. This updates `handoff`, `annotation`, and `run_dir` together. Run the subsequent commands in the same terminal.

```bash
session=session_01  # e.g. session_01-2, session_02, session_02-2, session_03, session_03-2
handoff="outputs/${session}/stage1_output"
annotation="stage2/annotations/${session}_custom_court_v1.json"
run_dir="stage2/stage_2_outputs/${session}/runs/custom_raw_v1_next"
```

If you already have an annotation, set `annotation` to that video's existing JSON and skip to projection. To annotate again, set `annotation` to a new filename.

### Annotation arguments

| Argument | Purpose |
|---|---|
| `handoff` | First positional argument, the video's `stage1_output` directory |
| `annotation_json` | Second positional argument, where the new annotation JSON will be saved |
| `--template {custom,nba}` | Defaults to `custom`, the template recommended for this project |
| `--fit-count N` | Points used to fit H, default and minimum 4 |
| `--check-count N` | Independent check points, default and minimum 1. These points are excluded from the fit. |

**Recommended command.** Specify `--template custom` and use the default total of five points.

```bash
python -m stage2.court_model annotate \
  "$handoff" \
  "$annotation" \
  --template custom
```

**Optional command.** If you can identify another reliable check point, explicitly request four fit points and two checks, for six points total. Run one of the two annotation commands.

```bash
python -m stage2.court_model annotate \
  "$handoff" \
  "$annotation" \
  --template custom \
  --fit-count 4 \
  --check-count 2
```

Select a template landmark, then click its floor position in the source image. Select fit points first and checks second. Selection order determines each point's role. Press `U` to undo or Esc to cancel. The file saves automatically after you reach the requested total.

### Project and preview

Pass the same `annotation` to `project`. All candidates are projected by default. Use `--shot-id` to select one. Set `run_dir` to a new or empty directory.

```bash
python -m stage2.court_model project "$handoff" "$annotation" "$run_dir"
```

The default check threshold is 30 template pixels. To inspect a result that exceeds it, use `--preview-only` with a separate output directory. The chart is marked unvalidated and the JSON still records check errors.

```bash
python -m stage2.court_model project \
  "$handoff" \
  "$annotation" \
  "stage2/stage_2_outputs/${session}/runs/custom_preview_next" \
  --preview-only
```

Each successful command prints the locations of the position JSON, shared outcomes and run index. By convention use `stage2/stage_2_outputs/<session>/runs/<name>`; its outcomes default to `stage2/stage_2_outputs/<session>/shot_outcomes.json`. `--outcomes <path>` selects another shared file **outside** the run directory. For a custom destination not directly under `runs/`, the default is its parent's `shot_outcomes.json`.

Add `--distortion <model.json>` for corrected projection: both calibration and ground points are undistorted, then H is refitted. That H must not be applied to raw pixels. This variant has tools but no real-video correction result yet.

**Other videos**

Reuse the `custom` template and landmark rules, and mark the points on each video’s own reference image. A change in camera position, angle, focal length or crop can change H even on the same camera. For each video, run the variable setup again with its session name, then annotate and project. Process `session_02` and `session_02-2` first. Calibrate and evaluate `session_03` and `session_03-2` after fixing the rules.

### Reuse an existing homography

Run this from the project root to apply the saved H from the matching camera group. The command requires matching image dimensions and a source H defined in original image pixels.

```bash
for session in session_02 session_02-2 session_03 session_03-2; do
  case "$session" in
    *-2) source="stage2/stage_2_outputs/session_01-2/runs/custom_raw_v1/court_projection.json" ;;
    *)   source="stage2/stage_2_outputs/session_01/runs/custom_raw_v1_all_shots/court_projection.json" ;;
  esac
  python -m stage2.court_model reuse-h \
    "outputs/${session}/stage1_output" \
    "$source" \
    "stage2/stage_2_outputs/${session}/runs/custom_reused_h_v1" || break
done
```

Each run is marked `reused_h_unvalidated`. Inspect `court_lines_overlay.png` on the target video, starting with the two session 02 views. The report records the source H and leaves target check errors empty. To repeat a run, choose a fresh output directory.

## 4. Outputs and coordinate conventions

### Where the complete output goes

All paths below are relative to the project root. With the settings in section 3, replace `<session>` with the video name, such as `session_02-2`. For another run of the same video, choose a new `run_dir` to keep the previous results.

| Step | File location |
|---|---|
| Manual annotation saved by `annotate` | `stage2/annotations/<session>_custom_court_v1.json`, set by `annotation` |
| Full projection saved by `project` | `stage2/stage_2_outputs/<session>/runs/custom_raw_v1_next/`, set by `run_dir` |
| Preview example | `stage2/stage_2_outputs/<session>/runs/custom_preview_next/` |
| Outcomes shared by runs of the same video | `stage2/stage_2_outputs/<session>/shot_outcomes.json`, configurable with `--outcomes` |

For example, with `session=session_02-2`, open `stage2/stage_2_outputs/session_02-2/runs/custom_raw_v1_next/` to find `court_chart.png`, `court_projection.json`, and `shot_locations.csv`. The `run.json` in the same directory lists the artifact paths, including the path to the shared outcome file at the session level. Each projection saves the annotation it used as `calibration.json`.

### What each file contains

| Artifact | Content |
|---|---|
| `run.json` | Index of relative paths to all run artifacts and shared outcomes, source manifest/hash, shot count and calibration status |
| `calibration.json` | Exact annotation snapshot used by this run |
| `court_projection.json` | Stage 2 schema `1.0`, source manifest provenance, template/units, raw/corrected variant, H, residuals and per-candidate coordinates plus source references |
| `shot_locations.csv` | Flat per-candidate times, image/court coordinates and reliability flags |
| `court_chart.png` | Numbered positions on the custom template |
| `source_overlay.png` / `court_lines_overlay.png` | Source points / template lines projected back onto the image |
| `undistorted_reference.png` | Additional image only when a distortion model is used |
| Shared `shot_outcomes.json` | Candidate validity and outcomes, kept outside individual projection runs |
| `shot_results.json`, `shot_results.csv`, `court_outcomes.png` | Combined report with coordinates, outcome evidence, and the Make/Miss chart |

The custom sketch has a top baseline, narrow lane, lower free-throw semicircle and outer arc. Proportions are not measured NBA or other regulation dimensions. H maps to **1000 × 1000 template pixels**. `court_x_relative`/`court_y_relative` have the baseline center as origin, x right, y into court; one unit is the drawn court width, not feet/meters.

The projection records `source_manifest_sha256` (SHA-256 of the exact manifest bytes), `source_manifest_path` (relative to the run), and `source_assets_path_base`. `source_video_sha256` is the separate video hash from Stage 1. For each shot, original IDs, release/keyframe references and asset paths support later tracing. Paths in `source_assets` resolve relative to the source manifest directory, not the run directory.

`calibration_status` is `check_gate_passed` or `unvalidated_preview`; `check_gate` records enforcement, threshold and pass/fail. Passing a gate is not proof of shot-location accuracy. Missing ground points retain candidate rows with null positions; off-canvas positions remain in JSON/CSV. The custom sketch has no measured half-court length, so `outside_half_court` stays null; use `outside_fit_hull` and `outside_template_canvas`.

**Chart footer**

- `UNVALIDATED PREVIEW - CHECK GATE NOT ENFORCED` appears for manual `--preview-only` runs and automatic runs that export an unvalidated preview. Each run retains its check results.
- `CUSTOM COURT (RELATIVE)` identifies the custom template. Coordinates are expressed in units of the drawn court width.

## 5. Outcome JSON

If the projection has no outcome file yet, it initializes one with `unknown`
labels. This example shows the shared format for one candidate.

```json
{
  "schema_version": "1.0",
  "session": "session_01",
  "source_manifest_sha256": "095db2a9bd4306473a8a023ed6c81ce82ff783e7023b8b2f19730b4ad1240647",
  "source_manifest_path": "../../../outputs/session_01/stage1_output/stage1_manifest.json",
  "source_assets_path_base": "source_manifest_directory",
  "shots": [
    {
      "shot_id": 1,
      "original_shot_id": 1,
      "candidate_id": 1,
      "attempt_status": "unreviewed",
      "outcome": {
        "label": "unknown",
        "method": null,
        "confidence": null,
        "evidence": []
      }
    }
  ]
}
```

| Field | Meaning |
|---|---|
| `schema_version`, `session`, `source_manifest_sha256` | Outcome format and exact Stage 1 input version |
| `source_manifest_path`, `source_assets_path_base` | Locate source assets; here the manifest path is relative to the outcome file's directory |
| `shot_id`, `original_shot_id`, `candidate_id` | Retained ID and earlier extraction/detection identities when available |
| `attempt_status` | `unreviewed`, `valid`, or `invalid` |
| `outcome.label` | `unknown`, `make`, or `miss` |
| `outcome.method`, `outcome.confidence` | Prediction or review method and the reported agreement, when available |
| `outcome.evidence` | Cue measurements, thresholds, and reasons for unavailable evidence |

Outcomes include **all retained Stage 1 candidates**, even if a run uses `--shot-id`. Reprojection using the same source version never rewrites an existing matching outcome file, preserving labels, evidence and even file formatting. A different manifest hash or candidate list is rejected; choose a new `--outcomes` path instead. Source versions are identified by exact bytes, so reformatting the input manifest also creates a different hash.

The report joins position and outcome records by **(source_manifest_sha256, session, shot_id)**. The outcome file records prediction and attempt review status separately. The chart omits candidates reviewed as invalid. Evaluation ground truth stays in the annotation files.

## 6. What remains / evaluation

Review floor-point identities and the outer-arc/template mismatch before claiming accurate court calibration. Complete the other development views, estimate radial k1 from real straight lines and compare raw/corrected results with identical court annotations.

The saved classifier achieved **85.0% (34/40)** on the fixed held-out sessions
and **89.2%** on average over ten session-level splits. With abstention enabled
and the optional raw cache supplied, the held-out result is **85.0% (34/40)**
among classified, labeled attempts, with **one Unknown among 41 candidates**.
The Unknown had no matched annotation. On development data it achieved
**97.8% (44/45)** among classified, labeled attempts, with two Unknowns among
47 candidates. Run `python -m stage2.make_miss --splits 10` for the original split
experiment or `python -m stage2.make_miss --abstain` for coverage and accuracy
using the new predictor.

Development: `session_01`, `session_01-2`, `session_02`, `session_02-2`. Final evaluation: `session_03`, `session_03-2` after pipeline rules are frozen. Do not use their shot truth to select templates, thresholds or methods. Stage 1 records prior inspection of unlabeled test outputs; see [results and limitations](../stage1/STAGE1_RESULTS.md).

## 7. Main workflow files

| File or folder | Purpose |
|---|---|
| `court_model.py` | CLI for annotation, projection, reusing H, and combined reports |
| `make_miss.py`, `outcome_report.py` | Make/Miss inference, evaluation, and result charts |
| `court_annotator.py`, `custom_court.py` | Manual annotation interface and custom court template |
| `geometry.py`, `artifacts.py` | Load Stage 1 data, transform coordinates, and save projections and outcomes |
| `annotations/` | Manual calibration files for fitting H. To reuse H directly, use the source run’s `court_projection.json`. |

## 8. Optional reading for the experiment record

**You can skip this section.** The instructions above cover annotation, projection, reusing H, and handing off the data for outcome review.

### Retained experiment tools and artifacts

| File or folder | Original purpose |
|---|---|
| `distortion.py` | Experimental radial distortion estimation from straight lines. Projection uses it when `--distortion` is supplied. |
| `compare_court.py` | Compare projections of the same data with and without distortion correction. |
| `legacy/manual_court.py` | Early prototype that used an arbitrary rectangle as the destination plane. |
| `annotations/session_01/court_preview_recovered.json` | Two-check annotation for reproducing the unvalidated preview shown in the README. |
| `annotations/session_01-2/court_v2_rejected.json`, `custom_v2_diagnostics/` | Retain the rejected v2 annotation, its check errors, and its landmark visualization. |
| `outputs/court_template/` | Template illustrations. The program draws its template from `custom_court.py` at runtime. |
| `tests/` | Tests for verifying program behavior after code changes. |

### Earlier cross-camera experiments whose scripts were removed

| Former file | Original purpose |
|---|---|
| `homography.py` | ORB + RANSAC image-to-image alignment |
| `reference_overlay.py` | Manual cross-camera floor-point alignment |
| `final_homography.py` | Manual seed + automatic floor matches and weighted fitting |
| `multipoint_floor.py` | Expanded correspondences and independent cross-camera checks; historical median about 6.25 camera-image pixels |
| `video_preview.py` | Blend a warped source clip against another camera's reference |

The 6.25-pixel figure in the table is a check-point error measured in the camera image during the earlier cross-view experiment.
