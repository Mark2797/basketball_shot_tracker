# Stage 2 — Court projection and JSON handoff

**Successful projection now writes both images and JSON.** `court_projection.json` stores H and positions; `shot_outcomes.json` contains separate outcome placeholders. All current labels are `unknown`: Make/Miss classification has not been implemented.

## 1. Start here: files and current results

```text
stage2/
  README.md / README_ch.md         # English / local ignored Chinese guide
  court_model.py                  # annotate / project CLI
  court_annotator.py              # point-selection UI
  custom_court.py                 # current template
  geometry.py                     # loading, H fitting, point transforms
  artifacts.py                    # JSON, provenance, outcome preservation
  distortion.py / compare_court.py
  annotations/                    # manual court annotations, grouped or named by session
  tests/                          # current and retained legacy tests
  legacy/manual_court.py          # old rectangle prototype, not the main CLI
outputs/<session>/stage2_output/
  shot_outcomes.json              # shared outcomes: initially unknown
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

| Video/run | Positions | Check errors (template px) | Status |
|---|---:|---|---|
| session_01 / `custom_preview_v1_all_shots` | 14 | 16.9 / 84.1 | Unvalidated preview; 10 positions outside fit hull |
| session_01 / `custom_raw_v1_all_shots` | 14 | 14.75 | One-check calibration passed the gate; 10 positions outside fit hull |
| session_01-2 / `custom_raw_v1` | 7 | 6.05 | One-check calibration passed the gate; 5 positions outside fit hull |

**Open JSON directly:**

- session_01: [run index](../outputs/session_01/stage2_output/runs/custom_preview_v1_all_shots/run.json), [positions](../outputs/session_01/stage2_output/runs/custom_preview_v1_all_shots/court_projection.json), [shared outcomes](../outputs/session_01/stage2_output/shot_outcomes.json).
- session_01-2: [run index](../outputs/session_01-2/stage2_output/runs/custom_raw_v1/run.json), [positions](../outputs/session_01-2/stage2_output/runs/custom_raw_v1/court_projection.json), [shared outcomes](../outputs/session_01-2/stage2_output/shot_outcomes.json).
- The additional session_01 raw result has its own [run index](../outputs/session_01/stage2_output/runs/custom_raw_v1_all_shots/run.json). It uses the separately saved `annotations/session_01/court_v1.json`, not the recovered two-check preview annotation.

### Shot chart legend

| Color | Meaning |
|---|---|
| Blue | The shot’s ground point is inside the area enclosed by the landmarks used to fit H, and its location status is `estimated`. |
| Red | The ground point is outside that area, so its position is extrapolated using H. This color also takes priority when the location status is `uncertain`. |
| Orange | The ground point is inside the fit area and its location status is `uncertain`. |

Numbers are shot IDs within each video. Colors describe location estimates and calibration coverage. Make/miss is recorded separately. The charts below use original image coordinates.

### session_01: 14-point preview

![session_01 unvalidated projection](../outputs/session_01/stage2_output/runs/custom_preview_v1_all_shots/court_chart.png)

The four fit points are 1–4; points 6 and 8 are checks. The 84.1-pixel residual exceeds the default 30-pixel gate; `--preview-only` allows visualization without declaring acceptance. The saved annotation was recovered from the six previously inspected correspondences; the recovery note is preserved. Ten points are extrapolated, though all fourteen are inside the canvas.

### session_01-2: 7-point v1 result

![session_01-2 v1 projection](../outputs/session_01-2/stage2_output/runs/custom_raw_v1/court_chart.png)

Four points (1–4) fit H; point 6 is the single check. A 6.05-pixel check residual does not establish whole-court accuracy; five positions are extrapolated and the outer floor arc still differs from the template. Migration added provenance and JSON indexing without changing the projection geometry.

The views were independently trimmed, so their IDs/timestamps are not synchronized. Do not compare different check points' residuals as a direct accuracy ranking. For session_01-2, `court_v1.json` fits 1–4 and checks 6; `court_v2_rejected.json` fits 1–4,6,7,8 and checks 9,10. Its 115.5/82.8-pixel check errors failed; evidence remains in [diagnostics](../outputs/session_01-2/stage2_output/diagnostics/custom_v2_diagnostics/calibration_diagnostics.json). **v1/v2 are annotation versions, not raw/distortion-corrected versions.**

## 2. What Stage 2 reads from Stage 1

```text
ONE video's Stage 1 manifest + reference frame + court annotation
                          |
                 image-to-court homography H
                          |
          ground_contact_point -> H -> relative court position
                          |
         chart + projection JSON + CSV + shared outcome placeholders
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

The new projection JSON also copies small **references** for later classification: `original_shot_id`, `candidate_id`, `release`, `keyframe`, `point_method` and `source_assets` containing `clip_path`, `frames_path`, `keyframes_path`, release/shot image paths. It does **not** currently open those clips or tracking files. Future classification can use `clip.mp4`, the ball/hoop/person observations in `frames.json`, release times and keyframe diagnostics. Asset paths resolve relative to the input manifest's directory; use stored source/clip timestamps rather than nominal-FPS arithmetic.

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
run_dir="outputs/${session}/stage2_output/runs/custom_raw_v1_next"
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
  "outputs/${session}/stage2_output/runs/custom_preview_next" \
  --preview-only
```

Each successful command prints the locations of the position JSON, shared outcomes and run index. By convention use `stage2_output/runs/<name>`; its outcomes default to `stage2_output/shot_outcomes.json`. `--outcomes <path>` selects another shared file **outside** the run directory. For a custom destination not directly under `runs/`, the default is its parent's `shot_outcomes.json`.

Add `--distortion <model.json>` for corrected projection: both calibration and ground points are undistorted, then H is refitted. That H must not be applied to raw pixels. This variant has tools but no real-video correction result yet.

**Other videos**

Reuse the `custom` template and landmark rules, and mark the points on each video’s own reference image. A change in camera position, angle, focal length or crop can change H even on the same camera. For each video, run the variable setup again with its session name, then annotate and project. Process `session_02` and `session_02-2` first. Calibrate and evaluate `session_03` and `session_03-2` after fixing the rules.

### Reuse an existing homography

Run this from the project root to apply the saved H from the matching camera group. The command requires matching image dimensions and a source H defined in original image pixels.

```bash
for session in session_02 session_02-2 session_03 session_03-2; do
  case "$session" in
    *-2) source="outputs/session_01-2/stage2_output/runs/custom_raw_v1/court_projection.json" ;;
    *)   source="outputs/session_01/stage2_output/runs/custom_raw_v1_all_shots/court_projection.json" ;;
  esac
  python -m stage2.court_model reuse-h \
    "outputs/${session}/stage1_output" \
    "$source" \
    "outputs/${session}/stage2_output/runs/custom_reused_h_v1" || break
done
```

Each run is marked `reused_h_unvalidated`. Inspect `court_lines_overlay.png` on the target video, starting with the two session 02 views. The report records the source H and leaves target check errors empty. To repeat a run, choose a fresh output directory.

## 4. Outputs and coordinate conventions

### Where the complete output goes

All paths below are relative to the project root. With the settings in section 3, replace `<session>` with the video name, such as `session_02-2`. For another run of the same video, choose a new `run_dir` to keep the previous results.

| Step | File location |
|---|---|
| Manual annotation saved by `annotate` | `stage2/annotations/<session>_custom_court_v1.json`, set by `annotation` |
| Full projection saved by `project` | `outputs/<session>/stage2_output/runs/custom_raw_v1_next/`, set by `run_dir` |
| Preview example | `outputs/<session>/stage2_output/runs/custom_preview_next/` |
| Outcomes shared by runs of the same video | `outputs/<session>/stage2_output/shot_outcomes.json`, configurable with `--outcomes` |

For example, with `session=session_02-2`, open `outputs/session_02-2/stage2_output/runs/custom_raw_v1_next/` to find `court_chart.png`, `court_projection.json`, and `shot_locations.csv`. The `run.json` in the same directory lists the artifact paths, including the path to the shared outcome file at the session level. Each projection saves the annotation it used as `calibration.json`.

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
| Shared `shot_outcomes.json` | Candidate validity and unknown outcome placeholders, kept outside individual runs |

The custom sketch has a top baseline, narrow lane, lower free-throw semicircle and outer arc. Proportions are not measured NBA or other regulation dimensions. H maps to **1000 × 1000 template pixels**. `court_x_relative`/`court_y_relative` have the baseline center as origin, x right, y into court; one unit is the drawn court width, not feet/meters.

The projection records `source_manifest_sha256` (SHA-256 of the exact manifest bytes), `source_manifest_path` (relative to the run), and `source_assets_path_base`. `source_video_sha256` is the separate video hash from Stage 1. For each shot, original IDs, release/keyframe references and asset paths support later tracing. Paths in `source_assets` resolve relative to the source manifest directory, not the run directory.

`calibration_status` is `check_gate_passed` or `unvalidated_preview`; `check_gate` records enforcement, threshold and pass/fail. Passing a gate is not proof of shot-location accuracy. Missing ground points retain candidate rows with null positions; off-canvas positions remain in JSON/CSV. The custom sketch has no measured half-court length, so `outside_half_court` stays null; use `outside_fit_hull` and `outside_template_canvas`.

**Chart footer**

- `UNVALIDATED PREVIEW - CHECK GATE NOT ENFORCED` appears when using `--preview-only`. The program still calculates and records check errors, and it draws the chart even if they exceed the threshold.
- `CUSTOM COURT (RELATIVE)` identifies the custom template. Coordinates are expressed in units of the drawn court width.

## 5. Outcome JSON: implemented placeholders, classifier not implemented

The initializer now creates the following **real output**; this excerpt includes only the first candidate:

```json
{
  "schema_version": "1.0",
  "session": "session_01",
  "source_manifest_sha256": "095db2a9bd4306473a8a023ed6c81ce82ff783e7023b8b2f19730b4ad1240647",
  "source_manifest_path": "../stage1_output/stage1_manifest.json",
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
| `attempt_status` | Starts `unreviewed`; future review may set `valid` or `invalid` |
| `outcome.label` | Starts `unknown`; future classification may set `make` or `miss` |
| `outcome.method`, `outcome.confidence` | Start null; later record model/version or review method and an optional meaningful score |
| `outcome.evidence` | Starts empty; later cite clip/tracking references and source/clip times or frame IDs |

Outcomes include **all retained Stage 1 candidates**, even if a run uses `--shot-id`. Reprojection using the same source version never rewrites an existing matching outcome file, preserving labels, evidence and even file formatting. A different manifest hash or candidate list is rejected; choose a new `--outcomes` path instead. Source versions are identified by exact bytes, so reformatting the input manifest also creates a different hash.

Join position and outcome records by **(source_manifest_sha256, session, shot_id)**. Location reliability, candidate validity and outcome are independent: a missing position need not prevent outcome judgment, and an invalid candidate is not a Miss. Do not infer a score or outcome from missing detections. Keep evaluation ground truth in separate files, not model-prediction fields. No Make/Miss classifier or outcome editor is implemented yet.

## 6. What remains / evaluation

Review floor-point identities and outer-arc/template mismatch before claiming accurate court calibration. Complete the other development views, estimate radial k1 from real straight lines and compare raw/corrected results with identical court annotations. The restricted model fixes the principal point at image center and `fx=fy=max(width,height)`; it is not measured phone intrinsics. Then implement Make/Miss classification and final evaluation.

Development: `session_01`, `session_01-2`, `session_02`, `session_02-2`. Final evaluation: `session_03`, `session_03-2` after pipeline rules are frozen. Do not use their shot truth to select templates, thresholds or methods. Stage 1 records prior inspection of unlabeled test outputs; see [results and limitations](../STAGE1_RESULTS.md).

## 7. Main workflow files

| File or folder | Purpose |
|---|---|
| `court_model.py` | CLI for annotation, projection, and reusing H |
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
