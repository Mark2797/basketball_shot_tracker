# Mac and Windows verification

Both platforms ran the complete tracker from commit `912cc1c`, including
model inference and dashboard rendering. Input video and model SHA-256
hashes matched. The Mac used Apple M5 with MPS and PyTorch 2.15.0.
The Windows PC used an RTX 4070 SUPER and PyTorch 2.15.0+cu132.

[Per-shot measurements](shots.csv) · [Timing data](timing.csv) · [Evaluation summary](../results/summary.csv)

## Agreement and accuracy

Both systems detected the same 88 attempts, with identical release frames,
Make/Miss labels, vote confidence and coverage flags. The six reference
PNGs matched byte for byte. Both platforms passed all six calibration checks.
The P90 errors agreed to one decimal place. The largest difference between
corresponding homography entries was 8.04 × 10⁻⁷.

Both runs matched 87 manual attempts and classified 78 correctly. Each had
the same extra detection (shot 23 of `session_03`) and missed the same
attempt (70–73 s of `session_03-2`). The following errors are shared.

| Recording | Misclassified shot IDs |
|---|---|
| `session_02` | 14 |
| `session_02-2` | 2, 5 |
| `session_03` | 4, 11, 14, 24 |
| `session_03-2` | 2, 9 |

## Differences by shot

A shooting keyframe estimates the last grounded frame before takeoff.
The release frame marks the ball leaving the shooter's hands. All frame
numbers below refer to the original video and start at zero.

| Recording | Shot | Measurement | Mac | Windows | Both predicted | Manual |
|---|---:|---|---:|---:|---|---|
| `session_02` | 14 | Last frame of clip | 3489 | 3491 | Miss | Make |
| `session_02-2` | 2 | Shooting keyframe | 481 | 480 | Make | Miss |
| `session_02-2` | 9 | Shooting keyframe | 2021 | 2020 | Make | Make |
| `session_03-2` | 3 | Shooting keyframe | 495 | 496 | Make | Make |

**Clip boundaries.** For shot 14 of `session_02`, the action window ending
at 116.0 s scored 0.6699477 on Mac and 0.6700429 on Windows. Only the
Windows score reached the 0.67 threshold. The resulting clips started at
frame 3327 and contained 163 and 165 frames respectively. All 163 shared
frames had identical decoded pixels and timestamps. The other 87 MP4
clips had identical SHA-256 hashes.

**Positions.** The median distance between predictions was 0.00155% of
the court sketch width. The maximum was 0.2043% for shot 3 of
`session_03-2`. These distances measure agreement across systems. The
hand-drawn maps have no per-shot IDs for measuring absolute location error.

In [shots.csv](shots.csv), `truth` comes from the paired Excel row.
`unmatched` marks an extra prediction. First and last frame IDs are
inclusive. The `key` columns give shooting keyframes, and the x and y
columns use the relative court coordinates in the final JSON.
`delta_pct_width` is the Euclidean distance between those coordinates
multiplied by 100. The strict [Mac regression check](../../README.md#regression-comparison)
also checks chart bytes and coordinates, so it can flag differences even
when classification metrics agree.

## Performance

Each system processed each recording once. We summed elapsed seconds
from each session's `run.json` before rounding. Speedup is Mac time divided
by Windows time. These measurements include rendering and exclude offline
evaluation. Stage 1 details come from `intermediate/stage1/tracking/run.json`
and are already included in the Stage 1 total.

| Operation | Mac seconds | Windows seconds | Mac / Windows |
|---|---:|---:|---:|
| **Stage 1 total** | **4,892.9** | **2,395.4** | **2.04×** |
| Object detection | 2,147.1 | 1,022.5 | 2.10× |
| Action recognition | 1,911.7 | 620.0 | 3.08× |
| Shot extraction | 228.6 | 287.4 | 0.80× |
| Keyframe estimation | 593.9 | 447.9 | 1.33× |
| Court calibration | 5.7 | 11.2 | 0.51× |
| Make/Miss classification | 36.3 | 41.5 | 0.88× |
| Dashboard rendering | 1,180.0 | 1,654.0 | 0.71× |
| **Full pipeline** | **6,121.8** | **4,123.8** | **1.48×** |

The [timing CSV](timing.csv) includes the remaining operations and the
individual recording times. The total saving on Windows was 33m 18s.

### Changes from the previous Mac results

Compared with the published results at `f7ba4f2`, the six homographies,
88 clip intervals and 88 release frames stayed the same. Rerunning pose
estimation changed 19 shooting keyframes. The median position shift was
0.016% of the sketch width and the largest was 2.12%.

One outcome changed. For [shot 2 of session 02-2](../results/session_02-2/evaluation.json),
the manual label is Miss. The normalized net motion score rose from 1.4595
to 1.4790, crossing the unchanged 1.4605 threshold and changing the prediction
to Make. This reduced the total correct count from 79 to 78. The two
held-out recordings retained their previous 34 correct classifications.
