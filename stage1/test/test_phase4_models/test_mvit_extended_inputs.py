#!/usr/bin/env python3
"""Extended MViTv2-S input ablation (development-only, no training).

Place beside test_action_models.py, test_frame_level_actions.py and
 test_mvit_input_modes.py. Reuse the original and input-mode benchmark caches.
New modes use the same official weights and two-second sampled windows.
Nonstandard tensor sizes use the existing model's relative-position
interpolation, with the actual post-patchification grid passed to every block.
No learned weights are changed. Multi-crop uses three overlapping fixed views.
All modes are independent; a failed mode is logged without dropping others.
"""
import argparse
import copy
import gc
import sys
import time
import traceback
from contextlib import closing
from datetime import datetime
from pathlib import Path

import numpy as np
import test_action_models as bench
from test_frame_level_actions import prepare_run
from test_mvit_input_modes import fixed_evaluation

# H, W; input type; number of temporal samples.
MODES = {
    'full-stretch': (224, 224, 'stretch', 16),
    'full-multicrop': (224, 224, 'multicrop', 16),
    'full-rect-126x224': (126, 224, 'fit', 16),
    'full-rect-160x288': (160, 288, 'fit', 16),
    'full-rect-224x398': (224, 398, 'fit', 16),
    'roi-112': (112, 112, 'roi', 16),
    'full-letterbox-112': (112, 112, 'fit', 16),
    'full-stretch-112': (112, 112, 'stretch', 16),
    'roi-8frames': (224, 224, 'roi', 8),
}
BASELINE = 'ROI-cached'
NAME = 'mvit-v2-s'


def dynamic_forward(model, x):
    """Same forward path as torchvision MViT, except use actual patch grid.

    MViTv2 uses relative (not absolute) positional embeddings. The attention
    implementation already interpolates those embeddings to its q/k grids.
    Do not mutate pos_encoding, rebuild layers or replace learned parameters.
    """
    if x.ndim != 5 or x.shape[1] != 3:
        raise ValueError(f'Expected B,C,T,H,W: {tuple(x.shape)}')
    if any(getattr(model.pos_encoding, name, None) is not None
           for name in ('spatial_pos', 'temporal_pos', 'class_pos')):
        raise ValueError('Dynamic path only supports relative positional embeddings')
    if any(getattr(block.attn, name, None) is None for block in model.blocks
           for name in ('rel_pos_h', 'rel_pos_w', 'rel_pos_t')):
        raise ValueError('Expected MViTv2 relative positional embeddings')
    x = model.conv_proj(x)
    thw = tuple(x.shape[2:])
    x = model.pos_encoding(x.flatten(2).transpose(1, 2))
    for block in model.blocks:
        x, thw = block(x, thw)
    return model.head(model.norm(x)[:, 0])


def resize_clip(x, height, width):
    from torchvision.transforms import functional as F, InterpolationMode
    return F.resize(x, [height, width], interpolation=InterpolationMode.BILINEAR,
                    antialias=True)


def normalize_clip(x, processor):
    import torch
    from torchvision.transforms import functional as F
    x = F.convert_image_dtype(x, torch.float32)
    return F.normalize(x, processor.mean, processor.std).permute(1, 0, 2, 3).contiguous()


def prepare_views(images, mode, processor):
    """Return named C,T,H,W tensors; preserve temporal consistency."""
    import torch
    from torchvision.transforms import functional as F
    h, w, kind, frames = MODES[mode]
    x = torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2)
    if len(x) != 16:
        raise ValueError('Expected the original 16 sampled frames')
    if frames == 8:
        # Choose one observed frame per adjacent pair, no synthetic frames.
        x = x[1::2]
    if kind == 'roi':
        transform = copy.deepcopy(processor)
        if h != 224:
            # Scale the original resize/crop ratio together with resolution.
            transform.resize_size = [round(processor.resize_size[0] * h / 224)]
            transform.crop_size = [h, w]
        return [('roi', transform(x))]
    if kind == 'stretch':
        return [('full', normalize_clip(resize_clip(x, h, w), processor))]
    ih, iw = x.shape[-2:]
    if kind == 'fit':
        scale = min(h / ih, w / iw)
        rh, rw = max(1, round(ih * scale)), max(1, round(iw * scale))
        x = resize_clip(x, rh, rw)
        dh, dw = h - rh, w - rw
        x = F.pad(x, [dw//2, dh//2, dw-dw//2, dh-dh//2], fill=128)
        return [('full', normalize_clip(x, processor))]
    if kind == 'multicrop':
        # Fixed overlapping squares span the long axis. No extra center crop.
        side = min(ih, iw)
        length = max(ih, iw) - side
        offsets = [0, length//2, length]
        if max(ih, iw) > 3 * side:
            raise ValueError('Three square views cannot cover this aspect ratio')
        views = []
        for label, offset in zip(('left/top', 'center', 'right/bottom'), offsets):
            crop = (x[:, :, :, offset:offset+side] if iw >= ih
                    else x[:, :, offset:offset+side, :])
            views.append((label, normalize_clip(resize_clip(crop, h, w), processor)))
        return views
    raise ValueError(mode)


def read_prior(args, original, timeline):
    """Validate previous full-frame and ROI score caches before reuse."""
    if args.input_run_dir is None:
        parent = Path(__file__).resolve().parent / 'input_mode_outputs' / Path(args.video).stem
        runs = sorted(p for p in parent.glob('*')
                      if (p/'comparison.json').is_file() and (p/'score_timelines.json').is_file())
        if not runs:
            raise FileNotFoundError('No input-mode benchmark; use --input-run-dir')
        args.input_run_dir = runs[-1]
    args.input_run_dir = args.input_run_dir.resolve()
    report = bench.read_json(args.input_run_dir/'comparison.json')
    previous = bench.read_json(args.input_run_dir/'score_timelines.json')
    if report['metadata'] != bench.metadata or previous['windows'] != bench.windows:
        raise ValueError('Input-mode benchmark metadata/windows mismatch')
    if report['ground_truth'] != bench.ground_truth or report['geometry_events'] != bench.geometry_events:
        raise ValueError('Input-mode benchmark ground truth/geometry mismatch')
    for key in ('timeline_sha256', 'tracking_sha256', 'annotations_sha256'):
        if report['provenance'][key] != original['provenance'][key]:
            raise ValueError(f'Input-mode benchmark provenance mismatch: {key}')
    series = {}
    for name in (BASELINE, 'full-center', 'full-letterbox'):
        s = np.asarray(previous['scores'][name], dtype=float)
        mask = bench.common_mask if name == BASELINE else np.ones(len(bench.windows), bool)
        if s.shape != mask.shape or not np.array_equal(np.isfinite(s), mask):
            raise ValueError(f'Unexpected score availability: {name}')
        if not np.all((s[mask] >= 0) & (s[mask] <= 1)):
            raise ValueError(f'Invalid scores: {name}')
        series[name] = s
    if not np.array_equal(series[BASELINE], np.asarray(timeline['scores'][NAME], float), equal_nan=True):
        raise ValueError('Cached ROI scores differ from the original benchmark')
    print('Using input-mode benchmark:', args.input_run_dir, flush=True)
    return report, series


def infer_mode(args, out, mode, model, processor, labels):
    import torch
    import cv2
    bench.cv2 = cv2
    from stage1.video_processor import VideoProcessor
    video = VideoProcessor(args.root/'data/raw'/args.video)
    if video.get_metadata() != bench.metadata:
        raise ValueError('Original video metadata mismatch')
    shoot = next(i for i, name in enumerate(labels) if name.strip().lower() == 'shooting basketball')
    h, w, kind, frames = MODES[mode]
    # Include valid ROI windows in smoke test even if initial windows lack persons.
    indices = (np.flatnonzero(bench.common_mask)[:3].tolist() if args.smoke_test
               else list(range(len(bench.windows))))
    selected = [bench.windows[i] for i in indices]
    scores = np.full(len(bench.windows), np.nan)
    predictions = []
    preprocess_seconds = forward_seconds = 0.
    calls = 0
    start = time.perf_counter()
    with closing(bench.iter_sampled_windows(video, selected)) as samples:
        for i, sample in zip(indices, samples):
            images = sample['images']
            bbox = None
            if kind == 'roi':
                roi = bench.create_temporal_roi(sample, bench.tracking_frames,
                                               padding_ratio=.5, min_person_coverage=0.)
                cached = bench.timeline_results[i]
                if roi['bbox'] != cached['roi_bbox'] or not np.isclose(roi['person_coverage'], cached['person_coverage']):
                    raise ValueError('ROI differs from original cache')
                images, bbox = roi['images'], roi['bbox']
            views_out = []
            if images is not None:
                bench.sync(args.device)
                t0 = time.perf_counter()
                views = prepare_views(images, mode, processor)
                preprocess_seconds += time.perf_counter() - t0
                for label, tensor in views:
                    if tuple(tensor.shape) != (3, frames, h, w):
                        raise ValueError(f'{mode}: incorrect tensor shape {tuple(tensor.shape)}')
                    bench.sync(args.device)
                    t0 = time.perf_counter()
                    tensor = tensor.unsqueeze(0).to(args.device)
                    bench.sync(args.device)
                    preprocess_seconds += time.perf_counter() - t0
                    t0 = time.perf_counter()
                    with torch.inference_mode():
                        logits = (model(tensor) if (frames,h,w)==(16,224,224)
                                  else dynamic_forward(model, tensor))
                        probs = logits.float().softmax(-1)[0].cpu().numpy()
                    bench.sync(args.device)
                    forward_seconds += time.perf_counter() - t0
                    calls += 1
                    if probs.shape != (len(labels),) or not np.all(np.isfinite(probs)):
                        raise ValueError('Invalid classifier output')
                    rank = np.argsort(-probs)
                    views_out.append(dict(view=label, shooting_score=float(probs[shoot]),
                        shooting_rank=int(np.flatnonzero(rank==shoot)[0]+1),
                        top_predictions=[dict(label=labels[j], score=float(probs[j])) for j in rank[:5]]))
                    del tensor, logits, probs
                best = max(views_out, key=lambda r:r['shooting_score'])
                scores[i] = best['shooting_score']
            else:
                best = None
            predictions.append(dict(window_id=sample['window_id'], roi_bbox=bbox,
                                    prediction=best, views=views_out))
            if len(predictions)%25==0 or len(predictions)==len(selected):
                print(f'{mode}: {len(predictions)}/{len(selected)} windows | {time.perf_counter()-start:.1f}s', flush=True)
    expected = (bench.common_mask if kind=='roi' else np.ones(len(scores),bool)).copy()
    if args.smoke_test:
        expected &= np.isin(np.arange(len(scores)), indices)
    if not np.array_equal(np.isfinite(scores), expected):
        raise ValueError('Unexpected prediction availability')
    info = dict(model=NAME, mode=mode, device=args.device, smoke_test=args.smoke_test,
                input_shape=[3,frames,h,w], num_inferred_windows=int(np.isfinite(scores).sum()),
                model_calls=calls, preprocess_seconds=preprocess_seconds, model_forward_seconds=forward_seconds,
                inference_seconds=preprocess_seconds+forward_seconds, runtime_seconds=time.perf_counter()-start,
                scores=[float(s) if np.isfinite(s) else None for s in scores], predictions=predictions)
    bench.save_json(out/f'{mode}_inference.json', info)
    return scores, {k:v for k,v in info.items() if k not in ('predictions','scores')}


def align_threshold(scores, source, target):
    """Monotonic piecewise mapping: 0->0, source->target, 1->1.

    Preserve decisions at the original operating point. Cross-mode peaks are
    heuristic, not calibrated probabilities; report this explicitly.
    """
    if not (0 < source < 1 and 0 < target < 1):
        raise ValueError('Threshold must be strictly inside (0,1)')
    scores = np.asarray(scores, float)
    aligned = np.where(scores < source, scores * target / source,
                       target + (scores-source)*(1-target)/(1-source))
    return aligned


def fallback_reports(out, series, results, timing, provenance, threshold):
    """No extra inference: only replace unavailable ROI windows."""
    dest = out/'fallback_comparison'
    dest.mkdir()
    roi = series[BASELINE]
    fallback_scores = {BASELINE:roi}
    mappings = {}
    for name, s in series.items():
        if name.startswith('full-') and not name.endswith('-common-mask'):
            th = results[name]['selected_threshold']
            mappings[name] = align_threshold(s, th, threshold)
            fallback_scores['ROI+fallback-'+name] = np.where(bench.common_mask, roi, mappings[name])
    if mappings:
        # Only the unavailable windows use the OR; other windows stay untouched.
        combined = np.full_like(roi, np.nan)
        for s in mappings.values():
            combined = np.fmax(combined, s)
        fallback_scores['ROI+fallback-full-OR'] = np.where(bench.common_mask, roi, combined)
    comparisons = {name:fixed_evaluation(s, threshold) for name,s in fallback_scores.items()}
    # No threshold retuning of the combined scores.
    fallback_provenance = {**provenance,'selection':'fixed ROI threshold, individual fallback scores aligned to each selected threshold',
                           'threshold_alignment':'piecewise linear, not probability calibration',
                           'fallback_source_thresholds':{n:results[n]['selected_threshold'] for n in mappings},
                           'fallback_windows':int((~bench.common_mask).sum())}
    bench.write_reports(dest, fallback_scores, comparisons, {}, {}, fallback_provenance)
    # The shared reporter normally describes a threshold sweep. Override its
    # generic configuration here because fallback policies are evaluated fixed.
    report = bench.read_json(dest/'comparison.json')
    report['configuration']['thresholds'] = [threshold]
    report['configuration']['selection'] = 'fixed_threshold_aligned_fallback_no_retuning'
    report['configuration']['runtime_scope'] = 'cache_only; actual fallback inference runtime not measured'
    bench.save_json(dest/'comparison.json', report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[3])
    p.add_argument('--video', default='session_01.mp4')
    p.add_argument('--device', default='mps')
    for name in ('run-dir','input-run-dir','timeline','tracking','annotations','output-dir'):
        p.add_argument('--'+name, type=Path)
    p.add_argument('--modes', nargs='+', choices=list(MODES), default=list(MODES))
    p.add_argument('--smoke-test', action='store_true', help='Three available windows per requested mode')
    p.add_argument('--fallback-only', action='store_true', help='Use existing ROI/center/letterbox scores only, no inference')
    args = p.parse_args()
    if args.smoke_test and args.fallback_only:
        p.error('--smoke-test and --fallback-only are mutually exclusive')
    original, timeline = prepare_run(args)
    prior, series = read_prior(args, original, timeline)
    out = args.output_dir or Path(__file__).resolve().parent/'extended_input_outputs'/Path(args.video).stem/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    print('Outputs:',out,flush=True)
    results = {n:prior['models'][n] for n in ('Geometry-only',BASELINE,'full-center','full-letterbox','full-center-common-mask','full-letterbox-common-mask')}
    timing = dict(prior['timing'])
    for n in ('full-center','full-letterbox'):
        series[n+'-common-mask'] = np.where(bench.common_mask, series[n], np.nan)
    threshold = float(original['models'][NAME]['selected_threshold'])
    failures = {}
    modes = [] if args.fallback_only else list(dict.fromkeys(args.modes))
    parity = None
    if modes:
        sys.path.insert(0,str(args.root))
        import torch
        from torchvision.models.video import mvit_v2_s, MViT_V2_S_Weights
        weights = MViT_V2_S_Weights.DEFAULT
        processor = weights.transforms()
        labels = weights.meta['categories']
        model = mvit_v2_s(weights=weights).to(args.device).eval()
        # Fail before any nonstandard inference if the wrapper is not numerically
        # equivalent to the stock forward at the standard input dimensions.
        with torch.inference_mode():
            x = torch.linspace(-1,1,3*16*224*224, dtype=torch.float32).reshape(1,3,16,224,224).to(args.device)
            a, b = model(x), dynamic_forward(model,x)
            torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-5)
            parity = float((a-b).abs().max().cpu())
            del x,a,b
        print('Standard forward parity max absolute error:',parity,flush=True)
        bench.save_json(out/'forward_validation.json',dict(device=args.device,max_abs_logit_error=parity,standard_input_shape=[1,3,16,224,224],passed=True))
        for mode in modes:
            try:
                scores, info = infer_mode(args,out,mode,model,processor,labels)
                timing[mode] = info
                if not args.smoke_test:
                    variants = {mode:scores}
                    if mode.startswith('full-'):
                        variants[mode+'-common-mask'] = np.where(bench.common_mask,scores,np.nan)
                    for name,s in variants.items():
                        results[name] = bench.compare_model(name,s)
                        series[name] = s
            except Exception:
                failures[mode] = traceback.format_exc()
                (out/f'{mode}_error.txt').write_text(failures[mode],encoding='utf-8')
                print(f'{mode} failed; see error log',flush=True)
            finally:
                gc.collect()
                if args.device.startswith('mps'):
                    torch.mps.empty_cache()
                elif args.device.startswith('cuda'):
                    torch.cuda.empty_cache()
    if args.smoke_test:
        print('Smoke test completed; failures:',list(failures),flush=True)
        return int(bool(failures))
    provenance = {**original['provenance'],'source_run':str(args.run_dir),
                  'input_mode_run':str(args.input_run_dir),'device':args.device,
                  'modes':{n:list(MODES[n]) for n in modes},'fixed_threshold':threshold,
                  'standard_forward_max_abs_error':parity,
                  'nonstandard_grid':'actual conv_proj T,H,W; stock attention relative-position interpolation; unchanged weights',
                  'multicrop':'three overlapping fixed square views, direct resize, maximum shooting probability',
                  'roi_8frames':'second frame of each adjacent sampled pair; ROI from all 16 frames'}
    bench.write_reports(out,series,results,timing,failures,provenance)
    fixed = {n:fixed_evaluation(s,threshold) for n,s in series.items()}
    bench.save_json(out/'fixed_threshold_comparison.json',dict(metadata=bench.metadata,provenance=provenance,models=fixed))
    fallback_reports(out,series,results,timing,provenance,threshold)
    print('Saved:',out,'| failures:',list(failures),flush=True)
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
