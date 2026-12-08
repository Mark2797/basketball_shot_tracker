# Stage 1 — Progress Demo Visualization

Render individual, editing-ready diagnostic clips from **one retained shot in the latest production outputs**. This optional tool does not modify Stage 1 algorithms, outputs, annotations, or evaluation results. The default grouped layout is designed for the 10–20-second progress demo.

## 1. Choose a shot

Run from the project root. Use the existing project Python environment (NumPy, OpenCV, PyAV, PyTorch and Ultralytics); FFmpeg and FFprobe must be installed (`brew install ffmpeg` on macOS). The pose checkpoint is `stage1_pipeline/models/yolo11m-pose.pt` by default.

Rank shots using the **actual final frame sidecars** on your machine:

```bash
# Rank one session
python -m stage1.visualization.visualize_shot --input outputs/session_01 --rank-shots

# Rank every session below outputs/
python -m stage1.visualization.visualize_shot --input outputs --rank-shots
```

The ranking is a presentation heuristic, not a measure of detection accuracy. It prefers candidates with both geometry and action evidence and supported release/pre-takeoff estimates. It then rewards accepted ball-box coverage in the key interval (pre-takeoff minus 0.25 s through the later of the release/event anchor plus 0.5 s), release-to-anchor coverage, full-clip coverage, person coverage, central shooting locations, and short missing-observation gaps. The `--rank-shots` mode does not run models. It verifies the hashes of the frame sidecars it reads. `--list-shots` still lists shot IDs without scoring.

Suggested starting point: `session_01`, final `shot_id=10`; alternative `session_01` shot 9 or `session_01-2` shot 7. These candidates had stronger observation coverage than shot 6 in the available earlier tracking cache when indexed using the final manifest. Verify the rankings against your local latest outputs, then visually review the clip. A non-null box is not proof of correct ball tracking or physical visibility.

## 2. Render a grouped demo

This distribution contains all three required files: `visualize_shot.py`, `grouped.py`, and this README. Extract the archive at the repository root. It can replace the previous visualization folder; no generated outputs or production modules are included. Retain any previously rendered assets you still want to use.

```bash
python -m stage1.visualization.visualize_shot \
    --input outputs/session_01 \
    --shot-id 10 \
    --output stage1/visualization/outputs/session_01_shot_010_grouped \
    --device mps
```

Omit `--shot-id` to automatically select the highest-ranked candidate in the specified session. Use an explicit final shot ID when you want to compare the same shot across runs. `--input` is the session directory containing `stage1_output/` and `stage1_intermediate/`; `--output` must be a new directory. No production artifacts are overwritten.

Fast preview (no pose inference; saved hinge fits remain visible):

```bash
python -m stage1.visualization.visualize_shot \
    --input outputs/session_01 --shot-id 10 \
    --output stage1/visualization/outputs/preview_010_grouped \
    --skip-pose --width 960 --fps 15
```

## 3. Grouped assets — 18-second edit

| File | Duration at 30 FPS | Contents |
|---|---:|---|
| `00_demo_input.mp4` | 2.5 s | Original shot footage, full view, no boxes. |
| `01_detection_and_merge.mp4` | 3.0 s | Raw ball candidates from three sources, person/hoop boxes, complete-link merged clusters, accepted/unselected tracking candidates, and identical ball-region insets. |
| `02_tracking_and_kalman.mp4` | 3.0 s | Selected observations, observation trail, prior predicted center, innovation and Mahalanobis distance. |
| `03_geometry_action_fusion.mp4` | 3.0 s | Ball-hoop gate and observed distance, normalized geometry plot, shooting scores, top action label and fused candidate. |
| `04_pose_and_keyframes.mp4` | 3.0 s | Magnified pose skeleton and instantaneous foot proxy, release and pre-takeoff plots with saved local hinge fits and BIC gains. |
| `05_final_result.mp4` | 3.5 s | Tracked shot and both exported keyframe images (zoomed for display), saved image-space ground point and reliability. |
| **Total** | **18.0 s** | Import these six clips in order into the video editor. |

Additional files: `00_original.mp4` is the **unmodified complete production clip**, not part of the 18-second total; `final_result.png` is a static result figure; `visualization_report.json` records the source intervals, effective playback speeds, output lengths, frame counts and replay comparison. The grouped videos are not automatically concatenated.

The presentation interval centers on the actual estimated takeoff, release and event anchor; the pose/keyframe view uses a tighter interval. The default schedule fits the selected interval into each fixed-duration asset, so shorter intervals play in slow motion rather than spending several seconds frozen or showing unrelated dribbling. A short final frame hold aids readability. `--speed` sets an explicit requested minimum playback speed for grouped assets, but the source interval can be accelerated to fit. At 30 FPS the output duration is exactly the nominal slot length; at other FPS values the frame count is rounded. No interpolated ball positions are introduced. The visual zoom is a fixed crop enclosing the observed person, ball and hoop over the relevant part of the shot, with no geometric stretching; the raw input remains full frame. Crop and timing apply only to rendered demo assets, not the production clip or annotations.

### Reading the detection and merge view

The top counter shows **raw ball detections → merged clusters → accepted ball observations**. Merging removes spatially redundant candidates; it does not force all detections into one cluster. The tracker may select at most one merged observation. Green identifies the cluster matching the saved accepted box and sources; red identifies other (unselected) clusters, which are not necessarily false positives. Gray boxes show person/hoop context and are excluded from the ball count. Raw colors remain gold (basketball YOLOv8), blue (YOLO11m full frame), and pink (person ROI). Both insets use the same source region. If no observation is accepted, the count is zero, not a fabricated prediction. For example, session_01 final shot 10 at source frame 2227 has 2 raw ball detections, 2 distinct clusters, and 1 accepted observation.

Grouped panel headings use the fitted image bounds rather than the surrounding layout cells. Tracking labels are placed without overlapping other labels or object boxes where feasible (omitted if no free placement is available). Plot text is enlarged and the Mahalanobis gate is shown next to the recorded squared distance. The original assets, model outputs, tracking choices, and saved keyframes are unchanged.

## 4. Detailed assets (previous layout)

Use `--layout detailed` to retain the original individual videos at full clip length (default 1x speed), or choose specific views with `--views`:

```bash
python -m stage1.visualization.visualize_shot \
    --input outputs/session_01 --shot-id 10 \
    --output stage1/visualization/outputs/shot_010_detailed \
    --layout detailed --device mps

python -m stage1.visualization.visualize_shot \
    --input outputs/session_01 --shot-id 10 \
    --output stage1/visualization/outputs/shot_010_slow \
    --device mps --speed 0.5 --views merge kalman pose keyframes final
```

Detailed view keys: `detection`, `merge`, `tracking`, `kalman`, `geometry`, `action`, `fusion`, `pose`, `keyframes`, `final`. Grouped view keys: `input`, `detection_merge`, `tracking_filter`, `hybrid`, `pose_keyframes`, `result`. All annotated videos are silent H.264 MP4, 1920 × 1080, 30 FPS by default. `--width` supports 960, 1280 or 1920; `--fps` controls editing frame rate. `--views` overrides the layout. With `--skip-pose`, the grouped pose/keyframe view still displays saved fitting results and bbox-derived features, explicitly without skeleton replay; the standalone detailed pose view is omitted.

## 5. Data integrity and interpretation

The renderer validates source SHA-256 identity, selected final asset hashes, the relevant production module hashes against `run.json`, candidate configuration, frame mapping and PTS. Raw and tracked records are matched by source-frame ID to the final sidecar; merging is replayed with the production function and original thresholds and checked against accepted boxes. Geometry uses the production distance function. Kalman predictions and model scores are from existing caches, not a second tracker or classifier. The only neural inference repeated is the selected clip's YOLO11m-Pose because full pose tensors are not persisted; the same production function, configuration and checkpoint hash are used. A replay can differ across environments; saved manifest estimates and keyframe images are always authoritative for the visualization. The report compares replayed keyframe estimates when enabled.

The visualizations are offline evidence, not a live real-time inference demo. Gaps are not interpolated. The geometry anchor is not necessarily release or hoop entry, and MViTv2-S scores are window-level. The instantaneous foot proxy during a jump is not necessarily ground contact; the saved pre-takeoff ground point is the approximate shooting location. No Make/Miss labels or court-plane coordinates are invented. Keep the original outputs unchanged; Stage 0 conversion is not needed.

For the progress demo, combine the six grouped assets and, if desired, replace the last portion with your teammate's actual Stage 2 result. Include the original and updated expected-results sketches, brief statements about what works/what is uncertain/remaining work, and individual contribution statements if applicable.
