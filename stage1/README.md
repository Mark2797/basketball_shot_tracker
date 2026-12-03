# Basketball Shot Tracker — Stage 1 Pipeline

**CSCI 5561 Final Project**  
Object Detection, Object Tracking, Shot Identification, and Shot Frame Estimation

## 1. Goal and Scope

Adapt OmniScorer's Stage 1 to fixed-camera basketball practice videos containing one shooter and one basketball. The objective is to identify each shot attempt, extract its video clip, and estimate a representative pre-takeoff frame for court localization in Stage 2.

Each input is a manually selected, continuous video segment without internal cuts or additional players or basketballs. The shooter and ball may temporarily leave the field of view. Minor camera vibration and other visible hoops may be present, but one target hoop is assumed.

| Input | Intended output |
|---|---|
| Continuous single-shooter, single-ball MP4 | Individual shot clips and representative shot frames |
| Nominally fixed camera and one target hoop | Selected shooter, basketball, and hoop bounding boxes |
| Original video frames and timestamps | Shot metadata and source-frame mappings |

**Stage 2 handles:** Make/Miss classification, court calibration, homography, and 2D shot localization. Stage 1 identifies attempts independently of their outcomes, including airballs.

Object tracking supports shot identification rather than serving as an end in itself. Continuous, accurate tracking throughout retrieval, dribbling, and other non-shooting intervals is not required, provided that sufficient reliable observations are available around shot events.

## 2. Overall Pipeline

```mermaid
flowchart TD
    A[Continuous single-shooter video] --> B[Phase 1: Decode frames and preserve timestamps]
    subgraph P2[Phase 2: Object Detection]
        B --> C1[YOLO11m: Person and ball]
        B --> C2[Basketball YOLOv8: Ball and hoop]
        C1 --> R[Expanded person ROI]
        B --> R
        R --> C3[YOLO11m: ROI ball]
        C3 --> T[Restore full-frame coordinates]
        C1 --> Q[Raw detection cache]
        C2 --> Q
        T --> Q
    end
    subgraph P3[Phase 3: Object Tracking]
        Q --> P[Highest-confidence shooter selection]
        Q --> H[Time-based hoop localization]
        Q --> M[Scale-aware ball candidate merging]
        M --> K[Time-based source-first Kalman association]
        P --> K
        P --> U[Tracked detection cache]
        H --> U
        K --> U
    end
    U --> F[Phase 4: Shot attempt detection]
    F --> G[Phase 5: Shot clip extraction]
    F --> J[Phase 5: Pre-takeoff frame estimation]
    G --> O[Export clips, frames and metadata]
    J --> O
    O --> S[Stage 2: Make/Miss and court mapping]
    S --> Z[2D shot chart]
```

Phases 1–3 produce reusable frame-level detection and tracking caches. Sections 4.4–4.5 describe the proposed downstream design for shot identification and extraction; those rules and output conventions are not yet finalized.

## 3. Pretrained Models

| Model | Weights | Target classes |
|---|---|---|
| [YOLO11m](https://docs.ultralytics.com/models/yolo11/) | `yolo11m.pt` | `person` (COCO 0), `sports ball` (COCO 32) |
| [Basketball-specific YOLOv8](https://github.com/avishah3/AI-Basketball-Shot-Detection-Tracker) | [`best.pt`](https://github.com/avishah3/AI-Basketball-Shot-Detection-Tracker/blob/master/best.pt), renamed `basketball_yolov8.pt` | `Basketball` (0), `Basketball Hoop` (1) |

The basketball-specific model provides primary ball and hoop detections, while YOLO11m provides person detections and complementary ball candidates. The same YOLO11m weights are reused for full-frame and ROI inference. This combines basketball-specific recognition with general object detection without training an additional model.

Both models use pretrained weights without fine-tuning. Court segmentation, pose estimation, full trajectory reconstruction, and multi-object identity tracking are not required by the current Stage 1 design.

The detector sets `ULTRALYTICS_SAFE_LOAD=1` and `TORCH_FORCE_WEIGHTS_ONLY_LOAD=1` before importing Ultralytics. Restricted loading does not establish the trustworthiness or redistribution permission of third-party weights.

## 4. Pipeline Details

### 4.1 Video Preprocessing and Object Detection

#### Timestamp-preserving video decoding

`VideoProcessor` uses PyAV to decode every frame in the selected time interval and converts it into a BGR array for model inference. It retains zero-based frame IDs relative to the source segment and normalizes decoded timestamps relative to the first source frame. The processing interval is start-inclusive and end-exclusive.

Actual timestamps, rather than frame indices divided by nominal FPS, preserve the original inter-frame timing and support time-based tracking on footage with different or variable frame rates. No frame skipping or temporal resampling is used.

#### Multi-pass detection

`ObjectDetector` runs two full-frame passes and one conditional ROI pass per frame:

| Detection pass | Input | `imgsz` | Retained classes and minimum confidence |
|---|---|---:|---|
| YOLO11m | Full frame | 640 | Person: 0.50; sports ball: 0.15 |
| Basketball YOLOv8 | Full frame | 1920 | Basketball: 0.15; hoop: 0.50 |
| YOLO11m | Expanded person ROI | 640 | Sports ball: 0.15 |

The higher inference resolution of the basketball-specific model helps preserve small ball and hoop features. A relatively low ball confidence threshold retains difficult candidates for temporal association, while higher person and hoop thresholds reduce unreliable reference detections. Each full-frame model runs once with inference confidence 0.15, followed by class-specific filtering.

#### Person-centered ROI detection

Select the highest-confidence person detection under the single-shooter assumption. Given its bounding box `(x1, y1, x2, y2)`, let `h = y2 - y1` and `cx = (x1 + x2) / 2`. For image width `W` and height `H`, construct the ROI as follows:

```text
left   = max(0, int(cx - h))
right  = min(W, int(cx + h))
top    = max(0, int(y1 - 0.65 * h))
bottom = min(H, int(y2 + 0.10 * h))
```

Scaling the ROI by person height adapts its size to the shooter's apparent scale. The expansion covers space beside and above the shooter for possession, dribbling, and early release. Cropping the original image gives the ball a larger effective input scale when resized for YOLO11m inference.

Run ROI inference whenever a valid person box and nonempty crop are available, regardless of the full-frame detection results. Restore each ROI detection to the original image coordinate system by adding the crop origin:

```text
(x1_roi + left, y1_roi + top, x2_roi + left, y2_roi + top)
```

The ROI supplements rather than replaces full-frame inference, which is necessary when the ball moves away from the shooter. If the person is missing, only ROI inference is skipped. The original frames are never spatially cropped for downstream extraction.

#### Raw detection cache

Retain every filtered candidate before cross-source merging or temporal association. Each detection contains its `class`, `bbox`, `confidence`, and `source`. Separate lists preserve person, primary ball, fallback ball, hoop, and ROI ball detections, including empty lists for unavailable observations.

Caching separates computationally expensive model inference from lightweight tracking and shot identification, allowing downstream rules to be evaluated without rerunning YOLO.

### 4.2 Shooter and Dynamic Hoop Localization

**Shooter selection:** Select the highest-confidence retained person detection independently in each frame. The single-shooter assumption removes the need for person identity tracking. If no person is detected, return `null`; do not interpolate a shooter box.

**Hoop localization:** The hoop is redetected in every frame instead of relying on one fixed bounding box. Its approximately stationary position provides a useful spatial reference despite detector jitter and minor camera movement.

1. Initialize or reacquire with the highest-confidence hoop candidate.
2. While a valid track exists, select the candidate nearest to the previous smoothed hoop center, provided its center is within 60 pixels.
3. Apply a coordinate-wise rolling median over accepted boxes in the trailing time window `(t - 5/30, t]` seconds. Median smoothing reduces sensitivity to isolated box fluctuations, including changes in the detected net region.
4. If no candidate is accepted, reuse the last smoothed box for at most `5/30` seconds since the last accepted detection. After this timeout, clear the old state and allow fresh initialization.

Using elapsed time rather than frame counts keeps the smoothing window and fallback duration approximately consistent across frame rates. The output includes the selected box, its corresponding raw box, the raw detector confidence, and a status of `smoothed`, `fallback`, or `missing`. Fallback confidence and raw boxes are `null`; missing hoop boxes are also `null`.

The 60-pixel association gate remains a fixed threshold because the camera is assumed to be nominally stationary. Initialization is automatic and may select the wrong hoop if several are visible. Dynamic hoop localization is not camera-motion compensation and does not update the court homography.

### 4.3 Single-Ball Association and Tracking

`ObjectTracker` combines the three ball candidate lists, merges duplicate observations, and selects at most one observed ball box per frame. Although only one physical ball is present, different detection passes may produce duplicate boxes, partial detections, and false positives.

#### Scale-aware duplicate removal

Fixed pixel-distance thresholds are sensitive to the apparent ball size. Instead, for boxes $A$ and $B$, define their linear scales $s_A$ and $s_B$, normalized center distance $d_n$, and size similarity $r_s$:

$$
 s_A=\sqrt{\operatorname{area}(A)},\qquad s_B=\sqrt{\operatorname{area}(B)}
$$

$$
 d_n=\frac{\lVert c_A-c_B\rVert_2}{(s_A+s_B)/2},\qquad
 r_s=\frac{\min(s_A,s_B)}{\max(s_A,s_B)}
$$

Treat two boxes as duplicates when:

$$
 \operatorname{IoU}(A,B)\geq 0.50
 \quad\text{or}\quad (d_n\leq0.40\ \land\ r_s\geq0.60).
$$

IoU identifies overlapping detections; normalized distance also permits nearby boxes with imperfect overlap, while the size-similarity check limits inappropriate merges through the distance branch. These measures are invariant to uniform image scaling, although different viewpoints and partial occlusions can still change box geometry.

Use greedy complete-link grouping: a candidate joins the first existing cluster only if it satisfies the duplicate condition with every member. This avoids merging distinct boxes through a chain of intermediate detections. Represent each cluster using the coordinate-wise median bounding box, preserving its contributing sources and the number of distinct detection passes (`source_count`). Median merging avoids weighting boxes by confidence scores from different models, which are not directly comparable.

#### Time-based Kalman Filter

A fixed displacement gate can reject a rapidly moving ball, particularly during release or flight. Use a constant-velocity Kalman Filter to predict the next ball center and quantify prediction uncertainty rather than assuming a fixed maximum displacement per frame.

Normalize the observed center by the image diagonal $D=\sqrt{W^2+H^2}$ to reduce sensitivity to image resolution. The state contains normalized position and velocity:

$$
 \mathbf{x}=[p_x,p_y,v_x,v_y]^T.
$$

For the actual elapsed time $\Delta t$ between successive frames, predict the state and covariance:

$$
 F=\begin{bmatrix}I_2&\Delta t I_2\\0&I_2\end{bmatrix},\qquad
 Q=\sigma_a^2\begin{bmatrix}
 \frac{\Delta t^3}{3}I_2&\frac{\Delta t^2}{2}I_2\\
 \frac{\Delta t^2}{2}I_2&\Delta t I_2
 \end{bmatrix}.
$$

$$
 \hat{\mathbf{x}}=F\mathbf{x},\qquad \hat P=FPF^T+Q.
$$

The continuous white-acceleration noise model allows departures from constant velocity and increases uncertainty during observation gaps. With observation matrix $H=[I_2\;0]$ and measurement covariance $R=\sigma_z^2 I_2$, evaluate each normalized candidate center $\mathbf{z}$ using squared Mahalanobis distance:

$$
 \mathbf{e}=\mathbf{z}-H\hat{\mathbf{x}},\qquad
 S=H\hat P H^T+R,\qquad
 d_M^2=\mathbf{e}^T S^{-1}\mathbf{e}.
$$

Accept candidates for ranking only when $d_M^2\leq11.83$. Unlike a fixed pixel gate, this accounts for both predicted motion and its uncertainty. The current noise settings are measurement standard deviation $\sigma_z=0.003$, acceleration-noise parameter $\sigma_a=1.0$, and initial velocity standard deviation $0.8$ in normalized coordinates. These are heuristic settings, not calibrated probabilities of correct detection.

#### Source-first candidate association

Among candidates passing the Mahalanobis gate, select the highest `source_count`, breaking ties with the lowest squared Mahalanobis distance. This prioritizes agreement across detection passes without allowing candidates outside the motion gate to override it. Full-frame and ROI YOLO11m detections share model weights, so their agreement is not independent statistical evidence.

Source-first ranking reduces the risk of reinforcing an incorrect prediction when a plausible true ball has stronger detection support. On initialization or reacquisition, select the candidate with the highest source count and break ties by proximity to the shooter center when available. No hard person-proximity constraint is imposed during flight. Initialize velocity to zero with relatively high uncertainty, allowing motion to be estimated from subsequent observations.

Update the Kalman state using the selected measurement and the Joseph covariance update for numerical stability. The exported ball box is the selected merged observation, not a box reconstructed from the filtered state.

```mermaid
flowchart TD
    A[Combine all three ball candidate lists] --> B[Scale-aware duplicate merging]
    B --> C{Active track within timeout?}
    C -->|No| D{Candidates available?}
    D -->|Yes| E[Initialize: source count, then shooter proximity]
    D -->|No| N[Missing observation]
    C -->|Yes| F[Predict using actual elapsed time]
    F --> G[Mahalanobis gating]
    G --> H{Plausible candidate?}
    H -->|Yes| I[Rank by source count, then Mahalanobis distance]
    I --> J[Measurement update]
    H -->|No| K[Missing or rejected observation]
    K --> L[Retain predicted state until timeout]
    E --> M[Export observed ball bbox]
    J --> M
    L --> N2[Export null bbox and diagnostic prediction]
    N --> O[Continue to next frame]
    M --> O
    N2 --> O
```

#### Missing observations and reacquisition

Predict on every frame while the track is active, including frames without accepted measurements. If no candidates exist, return `missing`; if candidates exist but none passes the gate, return `rejected`. Both statuses retain a `null` observed bounding box. Reset the track when more than `10/30` seconds have elapsed since the last accepted observation, before associating the next frame.

Store `predicted_center` separately as a diagnostic, together with the selected observation's association error and squared Mahalanobis distance when available. Predictions are not observations and are not used to fabricate missing boxes. Abrupt acceleration, bounces, and false-positive measurements can still cause incorrect associations or temporary rejection of genuine balls. The downstream shot detector must tolerate short gaps rather than require uninterrupted tracking.

### 4.4 Shot Attempt Detection (Planned)

Use a rule-based finite state machine (FSM) with time-based motion windows and observed person, ball, and hoop geometry:

- **Possession:** establish evidence that the ball is near the shooter.
- **Shooting candidate:** detect sustained motion consistent with a shot preparation and upward release.
- **Release:** confirm separation from the shooter over a short interval, using subsequent ball motion as supporting evidence.
- **Flight and reset:** record the attempt and prevent duplicate counts from flight or rebounds before accepting another attempt.

```mermaid
stateDiagram-v2
    [*] --> Searching
    Searching --> Possession: Ball near shooter
    Possession --> Candidate: Sustained shooting motion
    Candidate --> Possession: Unsupported release or dribble
    Candidate --> Searching: Candidate expires
    Candidate --> ShotConfirmed: Release evidence confirmed
    ShotConfirmed --> InFlight: Record attempt and release time
    InFlight --> Searching: Flight ends or timeout
    InFlight --> Possession: Possession regained after flight
```

Use shooter-relative geometry and scale-normalized motion where appropriate. Decreasing image y-coordinate and motion toward the hoop can support shot detection, but perspective changes the apparent direction and magnitude of motion. Avoid making either a rigid universal requirement across camera viewpoints. Hoop contact is not required because missed shots and airballs must count. Missing observations are unknown evidence, not proof of release or possession loss.

The objective is reliable event identification rather than reconstructing the entire trajectory. Thresholds and confirmation logic will be evaluated using shot-level precision and recall and release timing, not only frame-level detection coverage.

### 4.5 Shot Clip Extraction and Shot Frame Estimation (Planned)

**Shot clip:** Extract original full-frame footage around the estimated release timestamp, initially using 1 second before and 3 seconds after release. Clamp to source-video bounds and adjust as necessary to retain the complete shot through its outcome without including another attempt. Stage 2 determines Make/Miss.

**Representative shot frame:** Following OmniScorer, estimate the shooter's last grounded position before takeoff. Start with a frame approximately 0.2 seconds before release and examine the shooter bounding box's bottom edge for evidence of takeoff. This is an approximation rather than a pose-based takeoff detector; the offset and selection rules require validation.

```text
                    Shot frame     Release                Outcome
                         |            |                      |
Time  -------------------+------------+----------------------+------>
       |<------ 1 second before ----->|<---- 3 seconds after ------>|
       |<------------------------- Shot clip ---------------------->|
```

Use the selected shooter box's bottom center, `((x1 + x2) / 2, y2)`, as an approximate ground-contact point for Stage 2's court homography. Mark the location as unreliable if the feet are occluded, the box is clipped, or a suitable pre-takeoff observation cannot be found. The camera viewpoint and person box geometry can affect this estimate.

## 5. Output Interface

All bounding boxes use original-image pixel coordinates in `xyxy` format. Both caches preserve source metadata, the processed time interval, frame order, zero-based source frame IDs, and source-relative timestamps.

| Artifact | Content |
|---|---|
| Raw detection cache (`raw_detections.json` in pipeline tests) | All filtered candidates and detection configuration |
| Tracked detection cache (`tracked_detections.json`) | Selected person, hoop, and ball records, with detection and tracking configurations |
| Annotated videos (diagnostic) | Raw and tracked bounding boxes, status, and prediction visualization |

**Raw detection record** (illustrative):

```json
{
  "frame_id": 120,
  "timestamp": 4.0,
  "persons": [{"class": "person", "bbox": [720, 450, 820, 850], "confidence": 0.96, "source": "YOLO11m"}],
  "primary_balls": [{"class": "primary_ball", "bbox": [800, 350, 830, 380], "confidence": 0.85, "source": "Basketball YOLOv8"}],
  "fallback_balls": [],
  "hoops": [{"class": "hoop", "bbox": [897, 356, 960, 419], "confidence": 0.92, "source": "Basketball YOLOv8"}],
  "roi_balls": [{"class": "roi_ball", "bbox": [801, 351, 831, 381], "confidence": 0.81, "source": "YOLO11m ROI"}]
}
```

**Tracked detection record** (illustrative):

```json
{
  "frame_id": 120,
  "timestamp": 4.0,
  "person": {"class": "person", "bbox": [720, 450, 820, 850], "confidence": 0.96, "source": "YOLO11m"},
  "hoop": {
    "bbox": [898, 356, 960, 419],
    "raw_bbox": [897, 356, 960, 419],
    "confidence": 0.92,
    "status": "smoothed"
  },
  "ball": {
    "frame_id": 120,
    "timestamp": 4.0,
    "bbox": [800.5, 350.5, 830.5, 380.5],
    "status": "tracked",
    "sources": ["Basketball YOLOv8", "YOLO11m ROI"],
    "source_count": 2,
    "predicted_center": [813.0, 365.5],
    "association_error": 2.5,
    "mahalanobis_sq": 0.1
  }
}
```

The tracked ball record does not contain a fused detector confidence. Hoop confidence refers to the accepted raw detection, not the smoothed estimate. Ball statuses distinguish `initialized`, `tracked`, `missing`, and `rejected`.

**Planned shot-level outputs:** A clean session reference frame for court calibration, original shot clips, representative shot frames, and per-shot JSON metadata containing shot IDs, clip boundaries, release and representative frame IDs/timestamps, shooter position and reliability, and frame-level person/ball/hoop records. Preserve mappings between clip-local and source frame IDs. Do not export Make/Miss labels from Stage 1.

## References

- Cheng et al., [OmniScorer: Real-Time Shot Spot Analysis for Court View Basketball Videos](https://doi.org/10.1145/3595916.3626349), ACM Multimedia Asia 2023, Figure 1 and Section 2.
- CSCI 5561 — Basketball Shot Tracker Project Proposal.
- [Ultralytics YOLO11 documentation](https://docs.ultralytics.com/models/yolo11/).
- [AI-Basketball-Shot-Detection-Tracker](https://github.com/avishah3/AI-Basketball-Shot-Detection-Tracker), source of the basketball-specific checkpoint.
