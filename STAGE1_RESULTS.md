# Stage 1 Pipeline Results

**CSCI 5561 — Basketball Shot Tracker | Stage 2 Handoff | December 5, 2026**

[Production quick start and output guide](stage1_pipeline/README.md) · [Technical design and schema](stage1/README.md) · [Final validation notebook](stage1/notebooks/06_final_validation.ipynb)

## 1. Results at a Glance

All six practice videos were processed from their original MP4 files using the finalized Stage 1 pipeline. The outputs and 446 referenced assets passed Notebook 06 validation.

| Metric | Final result |
| --- | ---: |
| Correctly detected attempts | **87 / 88** |
| False positives / false negatives | **1 / 1** |
| Overall detection F1 | **98.86%** |
| Held-out detection F1 | **97.56%** |
| Full annotated clip coverage | **85 / 88 (96.59%)** |
| Available shooting locations | **88 / 88 exported candidates** |
| Uncertain localizations | **11 / 88 (12.50%)** |

**Stage 2 review priorities:** one false positive in `session_03`, one missed attempt and two partial clips in `session_03-2`, and the eleven uncertain localizations listed in Section 4. The false positive is also one of the uncertain candidates. Stage 1 does not determine Make/Miss or court-plane coordinates. For file formats and usage, see the production README above.

## 2. Shot Detection Results

| Session | Split | Manual Attempts | Before NMS | Exported | TP | FP | FN | Full Clip Coverage |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| session_01 | Development | 14 | 14 | 14 | 14 | 0 | 0 | 14/14 |
| session_01-2 | Development | 7 | 7 | 7 | 7 | 0 | 0 | 7/7 |
| session_02 | Development | 14 | 17 | 14 | 14 | 0 | 0 | 14/14 |
| session_02-2 | Development | 12 | 13 | 12 | 12 | 0 | 0 | 12/12 |
| session_03 | Held-out | 30 | 31 | 31 | 30 | 1 | 0 | 30/30 |
| session_03-2 | Held-out | 11 | 10 | 10 | 10 | 0 | 1 | 8/11 |
| **Total** | | **88** | **92** | **88** | **87** | **1** | **1** | **85/88** |

| Metric | Development | Held-out | Overall |
| --- | ---: | ---: | ---: |
| Precision | 100.00% | 97.56% | 98.86% |
| Recall | 100.00% | 97.56% | 98.86% |
| F1 | 100.00% | 97.56% | 98.86% |
| Full clip coverage | 100.00% | 92.68% | 96.59% |

- Detection uses one-to-one matching between predicted event timestamps and manually annotated shot intervals. TP = matched attempt, FP = unmatched prediction, and FN = unmatched manual attempt. Strict event matching, event matching with a ±0.5 s tolerance, and release-time matching with a ±0.5 s tolerance produced identical counts.
- NMS removed four duplicate candidates, with no loss of matched attempts.
- Full clip coverage requires the extracted clip to contain the entire annotated interval. Distinct full coverage also reached 85/88.
- The pipeline exported 88 candidates, but this does **not** mean all 88 are true shots: one false positive and one missed attempt offset each other in the total count.
- The held-out result is the more relevant estimate of generalization, but it covers only two videos (41 attempts). Their annotations were excluded from final parameter selection; earlier unlabeled outputs had been inspected. The six-video overall score includes development data.

## 3. Keyframe and Shooting Location Results

| Session | Estimated | Uncertain | Unavailable |
| --- | ---: | ---: | ---: |
| session_01 | 14 | 0 | 0 |
| session_01-2 | 6 | 1 | 0 |
| session_02 | 12 | 2 | 0 |
| session_02-2 | 11 | 1 | 0 |
| session_03 | 27 | 4 | 0 |
| session_03-2 | 7 | 3 | 0 |
| **Total** | **77** | **11** | **0** |

![Localization status per session from the final validation notebook](stage1/diagrams/final_localization_status.png)

All 88 exported candidates have a release frame, a pre-takeoff frame (or proxy), and an image-space ground contact point. Localization availability is 100%; 87.50% are marked `estimated` and 12.50% are marked `uncertain`. These flags describe heuristic reliability, not verified correctness. Release is supported for 84/88 candidates; pre-takeoff is supported for 77/88. Counts include the false-positive candidate.

### Manual keyframe evaluation

Only `session_01` and `session_01-2` have manually annotated release frames, pre-takeoff frames and ground contact points. All 21 selected annotations were matched.

| Mean Absolute Error | session_01 (14) | session_01-2 (7) | Combined (21) |
| --- | ---: | ---: | ---: |
| Release (frames) | 0.71 | 1.29 | 0.90 |
| Release (ms) | 23.83 | 42.90 | 30.19 |
| Pre-takeoff (frames) | 1.86 | 3.43 | 2.38 |
| Pre-takeoff (ms) | 61.97 | 114.40 | 79.44 |
| Ground contact (pixels; Euclidean distance) | 11.24 | 12.68 | 11.72 |

Combined values are weighted by the number of annotations. Errors are measured in the source video timeline and original 1920 × 1080 image coordinates. No precise keyframe or ground-point accuracy is established for the remaining four videos, including the held-out set.

![Estimated shooting locations on the actual session 01 reference frame](stage1/diagrams/final_session01_locations.png)

*Example from final Notebook 06. These are estimated image-space locations, not a calibrated court chart or a new accuracy measurement.*

## 4. Known Issues for Stage 2

| Session | ID / Interval | Issue |
| --- | --- | --- |
| session_03 | Exported shot 23; 179.75–182.75 s | False positive. Action-only candidate (score 0.7136), no geometry event; both temporal estimates are uncertain. Review the clip before including it in a shot chart. |
| session_03-2 | Manual attempt 10; 70–73 s | Missed attempt (ground-truth outcome: Miss). No exported clip corresponds to this attempt. |
| session_03-2 | Exported shot 5; manual interval 27–31 s | Clip ends at 30.695 s, approximately 0.305 s before the annotated end. |
| session_03-2 | Exported shot 7; manual interval 42–46 s | Clip starts at 42.412 s, approximately 0.412 s after the annotated start. |

![Actual held-out detection timeline for session 03-2](stage1/diagrams/final_session03_2_timeline.png)

*Final Notebook 06 timeline. Event anchors and annotated time intervals are different quantities.*

The missed attempt and false positive are identified against manual intervals. Their underlying visual causes have not been confirmed. In `session_03-2`, no action window reached the shooting threshold of 0.67; all ten exported candidates came from geometry detection. This is a limitation of the action branch on this video, not an inference execution failure reported by the pipeline.

### Candidates flagged for localization review

The following are final exported shot IDs, not manual annotation IDs:

| Session | Pre-takeoff uncertain only | Both release and pre-takeoff uncertain |
| --- | --- | --- |
| session_01 | None | None |
| session_01-2 | 4 | None |
| session_02 | 5, 13 | None |
| session_02-2 | 11 | None |
| session_03 | 2, 28 | 17, 23 (FP) |
| session_03-2 | 2 | 1, 5 |
| **Total** | **7** | **4** |

Seven candidates have uncertain pre-takeoff estimates only; four have both uncertain release and pre-takeoff estimates. Do not automatically discard these candidates: a fallback estimate may still be useful. Inspect the exported frames and clips as needed.

## 5. Validation and Runtime

- `stage1/notebooks/06_final_validation.ipynb`, executed with `MODE = "final_production"`.
- Validation report: `stage1/outputs/final_validation_notebook/final_production/20261205_160500_465269/`.
- Manual shot intervals and keyframe annotations: `data/annotations/`.
- Final configuration: Fixed Moderate (1.0 s geometry grouping gap, 0.75 s association margin, 0.03 image-diagonal distance threshold), Hard–Hard BIC keyframe estimation, and dual-anchor NMS with a 1.0 s temporal threshold.
- Total recorded production runtime: approximately 78.46 minutes across all six videos (MPS), including 35.81 min for object detection and 30.75 min for action recognition. This is recorded elapsed time, not a hardware-independent throughput guarantee.
- The local notebook reported all six sessions validated and all 446 referenced assets present and hash-verified. Detection and keyframe accuracy use separate manual annotations; structural validation alone cannot establish accuracy.

For output formats, integration and reuse instructions, refer to the [production README](stage1_pipeline/README.md). For algorithm details and full schemas, refer to the [technical README](stage1/README.md).

Stage 1 is frozen. The known limitations above are retained as part of the final evaluation rather than tuning the pipeline using the held-out labels.
