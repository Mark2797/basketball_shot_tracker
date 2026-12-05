# Phase 5B — Pretrained pre-takeoff benchmark

## Scope
Only `session_01.mp4`, the 14 development clips. Do not use `session_01-2`. No training, release reference, or LS/BIC for the new methods. `current_local` is the existing calibrated development baseline. All selected frames use the existing COCO17 cache for identical ground-point estimation. Unknown/blocked/error results remain null (no artificial midpoint fallback in this research benchmark). Compare coverage as well as conditional errors.

## Install
Use the project Python 3.12 environment or a separate clone of it; keep production requirements unchanged until choosing a model. Existing test dependencies, PyAV, Pillow, PyTorch and torchvision are required. Install experimental packages:

```bash
python -m pip install transformers mlx-vlm rtmlib onnxruntime colorama scikit-image matplotlib scipy timm
python -m pip check
```

MLX is Apple Silicon-specific. CLIP runs using `--device mps` (or `cpu`); RTMLib and the two contact repositories use CPU. Downloads occur locally; no video is sent to a hosted inference API. Model download and repo dependencies have not been executed in the authoring environment.

Clone the official repos into a non-versioned local directory (ignore this directory in git). Inspect their code and licenses before execution:

```bash
mkdir -p stage1/models/experimental_repos
git clone https://github.com/DaeeYong/ContactVision.git stage1/models/experimental_repos/ContactVision
git clone https://github.com/davrempe/contact-human-dynamics.git stage1/models/experimental_repos/contact-human-dynamics
git clone https://github.com/fangevo/ViT-LSTM-Foot-Contact-Detection.git stage1/models/experimental_repos/ViT-LSTM-Foot-Contact-Detection
```

ContactVision expects `checkpoints/best_model.pth`. If not present after clone, obtain it from the official repository (check Git LFS if applicable). Rempe's official `pretrained_weights/download.sh` references `http://download.cs.stanford.edu/orion/contact_human_dynamics/contact_detection_weights.pth`; try the HTTPS equivalent first, and do not disable TLS verification. If unavailable, mark the model blocked rather than downloading from an unknown mirror. Save it as `pretrained_weights/contact_detection_weights.pth` within the cloned repository. No synthetic training dataset or physics optimizer is needed. ViT-LSTM weights: https://drive.google.com/file/d/1fAFRAi2CZWLprRo158a0964dfXdIXCnX/view?usp=drive_link ; do not train or download its large dataset simply to perform inference. The checkpoint's actual availability/compatibility is not verified here.

## Run
Put `test_pretrained_pretakeoff.py` beside the previous Phase 5B scripts. From the project root:

```bash
python stage1/test/test_phase5/test_pretrained_pretakeoff.py --self-test
python stage1/test/test_phase5/test_pretrained_pretakeoff.py \
    --development-run stage1/test/test_phase5/outputs/session_01/20261204_194109_832159 \
    --development-cache stage1/test/test_input_adaptation/outputs/session_01/20261204_185018_995305/original \
    --pose-cache stage1/test/test_phase5/outputs/keyframe_models/20261204_203637_590027/development/pose_cache.json \
    --contactvision-repo stage1/models/experimental_repos/ContactVision \
    --rempe-repo stage1/models/experimental_repos/contact-human-dynamics \
    --rempe-weights stage1/models/experimental_repos/contact-human-dynamics/pretrained_weights/contact_detection_weights.pth \
    --device mps
```

Optional `--limit 1` smoke test, `--models current_local clip qwen4b qwen8b` for only general models, or `--models contactvision rempe` for the contact models. Each run gets a distinct output directory. `--body25-dir <previous-run>/body25` reuses aligned pose arrays. Body25 is generated from actual RTMLib COCO WholeBody 133 foot landmarks (not native OpenPose), so this is explicitly a cross-pose-estimator adaptation. ContactVision runs the original preprocessing/inference scripts. Rempe uses its original real-video test script with CPU and a narrowly scoped NumPy legacy alias shim; no repo files changed. Original 1920x1080 dimensions required for Rempe. Both contact predictions must have exact T x 4 length. A contact is accepted if an observable foot landmark is predicted grounded; airborne requires all four relevant landmarks to have confidence >=0.3 and all four contact labels to be zero. Candidate rule: longest complete grounded-airborne-grounded interval, earliest tie. This is an untrained heuristic and can select an unrelated jump.

## ViT-LSTM: native preparation required
The published model uses a specific normalized 19-joint layout and cropped ankle RGB images. The public code does not automatically produce these inputs for arbitrary video. Do NOT pad COCO17 or substitute arbitrary 19 points. The adapter implements the published architecture and loads a full state dict strictly; once the native preprocessing is verified, prepare the following:

```
<vit-input-dir>/shot_001/
    manifest.json
    poses.npy              # T x 19 x 2, native normalized coordinates
    frames/00000000.png    # author-compatible ankle crop, source clip frame 0
    frames/00000001.png
    ...
```

Manifest: `{"source_frame_ids":[...],"sidecar_sha256":"...","preprocessing":"describe exact joint order, normalization and crop method"}`. The source IDs and sidecar SHA-256 are available in the extraction sidecars and benchmark provenance. No labels should be used to prepare inference inputs. Add `--vit-input-dir <dir> --vit-weights <checkpoint.pth>` and `--models vit_lstm` to the same command. Model execution, native joint layout, and checkpoint have NOT been verified locally. If unavailable, status is blocked. Classes 1–3 count as grounded, class 0 airborne, class 4 (sandpit) unknown.

## SportsJumpMotion (JES): pretrained weights not verified
Official repository: https://github.com/yinmayoo185/SportsJumpMotion . It describes the dataset and annotations but no confirmed downloadable inference checkpoint. Do not substitute training data or manual keyframes as predictions. If an authentic inference checkpoint and implementation become available, export native model results through the external interface below.

## Optional external predictions
`--external-labels <dir>` imports frame-aligned results for `vit_lstm` or `jes`. One `shot_001.json` per shot under `<dir>/vit_lstm/` or `<dir>/jes/`. Required keys are `model`, `source_frame_ids` (complete source frame ID list in order), and nonempty `provenance` (model/checkpoint version, preprocessing and decoding). ViT-LSTM adds `labels` (T integer labels, -1 unknown, 0–4 official classes); JES adds `clip_frame_id` (last grounded zero-based frame, or null), optionally `native_events`. The interface evaluates supplied predictions; it does not generate or independently verify them.

## Results
`stage1/test/test_phase5/outputs/pretrained_pretakeoff/<timestamp>/` contains incremental `experiment.json`, `comparison.json`, `comparison.csv`, `per_shot.csv`, `predictions.json`, VLM contact sheets/raw responses, contact model raw output and logs, and shared body25 cache. Send the directory as a zip; no model weights or original videos are needed. Inspect `selected`, `unknown`, `blocked`, `errors` and denominators, not merely conditional MAE. Timing excludes model loading and may include shared pose cache generation in the first contact method, so it is not a fair isolated model speed comparison.

## Sources
- https://github.com/DaeeYong/ContactVision
- https://github.com/davrempe/contact-human-dynamics
- https://github.com/fangevo/ViT-LSTM-Foot-Contact-Detection
- https://github.com/yinmayoo185/SportsJumpMotion
- https://github.com/Tau-J/rtmlib
- https://huggingface.co/mlx-community/Qwen3-VL-4B-Instruct-4bit
- https://huggingface.co/mlx-community/Qwen3-VL-8B-Instruct-4bit
- https://huggingface.co/openai/clip-vit-large-patch14
