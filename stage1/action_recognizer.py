"""Phase 4: full-frame MViTv2-S action recognition.

Uses the validated rectangular input path, actual presentation timestamps and
bounded sequential decoding. No person boxes, annotations or training required.
"""
import os
os.environ['TORCH_FORCE_WEIGHTS_ONLY_LOAD'] = '1'
os.environ['ULTRALYTICS_SAFE_LOAD'] = '1'

import json
import time
from contextlib import closing
from pathlib import Path

import numpy as np


def save_cache(payload, output_path):
    """Save a JSON-compatible payload; missing scores are represented by null."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    return path


def load_cache(path):
    with Path(path).open(encoding='utf-8') as f:
        return json.load(f)


def frame_timing(tracked):
    """Validate full-video frame IDs and timestamps, independent of detections."""
    frames = tracked['frames']
    ids = np.asarray([f['frame_id'] for f in frames], dtype=int)
    times = np.asarray([f['timestamp'] for f in frames], dtype=float)
    if (not len(ids) or not np.array_equal(ids, np.arange(len(ids)))
            or not np.isfinite(times).all() or abs(times[0]) > 1e-6
            or np.any(np.diff(times) <= 0)):
        raise ValueError('Expected a complete, ordered, source-relative frame timeline')
    if tracked.get('start_time', 0) != 0 or tracked.get('end_time') is not None:
        raise ValueError('Phase 4 expects a full-video tracking cache')
    count = tracked['metadata'].get('total_frames')
    if count and count != len(ids):
        raise ValueError('Tracking frame count does not match metadata')
    return ids, times


def create_windows(tracked, window_seconds=2.0, stride_seconds=0.25, num_frames=16):
    """Reproduce notebook midpoint sampling and the final end-aligned window."""
    ids, timestamps = frame_timing(tracked)
    if window_seconds <= 0 or stride_seconds <= 0 or num_frames <= 0:
        raise ValueError('Window, stride and frame count must be positive')
    last_start = float(timestamps[-1]) - window_seconds
    if last_start < 0:
        raise ValueError('Video is shorter than window duration')
    starts = np.arange(0., last_start + 1e-9, stride_seconds)
    if last_start - starts[-1] > 1e-6:
        starts = np.append(starts, last_start)
    windows = []
    for i, start in enumerate(starts, 1):
        end = start + window_seconds
        targets = start + (np.arange(num_frames) + .5) * window_seconds / num_frames
        indices = np.searchsorted(timestamps, targets, side='left')
        if np.any(indices >= len(ids)):
            raise ValueError('Sampling target outside video')
        selected_ids, selected_times = ids[indices], timestamps[indices]
        if len(np.unique(selected_ids)) != num_frames or np.any(selected_times >= end):
            raise ValueError(f'Insufficient distinct frames for window {i}')
        windows.append(dict(window_id=i, start_time=float(start), end_time=float(end),
                            center_time=float((start+end)/2), frame_ids=selected_ids.tolist(),
                            timestamps=selected_times.tolist()))
    return windows


def iter_sampled_windows(video, windows):
    """Decode selected windows once, retaining only the needed RGB frames."""
    required = {fid: t for w in windows for fid, t in zip(w['frame_ids'], w['timestamps'])}
    buffer = {}
    last = -1
    with closing(video.frames()) as decoder:
        for window in windows:
            ids = window['frame_ids']
            for fid in list(buffer):
                if fid < ids[0]:
                    del buffer[fid]
            while last < ids[-1]:
                sample = next(decoder, None)
                if sample is None:
                    raise ValueError('Video ended before the last sampled frame')
                last = sample['frame_id']
                if last in required and last >= ids[0]:
                    if not np.isclose(sample['timestamp'], required[last], rtol=0, atol=1e-6):
                        raise ValueError(f'Frame timestamp mismatch: {last}')
                    buffer[last] = np.ascontiguousarray(sample['image'][..., ::-1])
            if not all(fid in buffer for fid in ids):
                raise ValueError(f"Missing frames for window {window['window_id']}")
            yield window, np.stack([buffer[fid] for fid in ids])


def dynamic_forward(model, x):
    """Use actual patch grid; keep all original MViTv2 weights and blocks."""
    if x.ndim != 5 or x.shape[1] != 3:
        raise ValueError(f'Expected B,C,T,H,W: {tuple(x.shape)}')
    if any(getattr(model.pos_encoding, name, None) is not None
           for name in ('spatial_pos', 'temporal_pos', 'class_pos')):
        raise ValueError('Expected relative, not absolute, positional embeddings')
    if any(getattr(block.attn, name, None) is None for block in model.blocks
           for name in ('rel_pos_h', 'rel_pos_w', 'rel_pos_t')):
        raise ValueError('Expected MViTv2 relative positional embeddings')
    x = model.conv_proj(x)
    thw = tuple(x.shape[2:])
    x = model.pos_encoding(x.flatten(2).transpose(1, 2))
    for block in model.blocks:
        x, thw = block(x, thw)
    return model.head(model.norm(x)[:, 0])


def prepare_clip(images, processor, height=160, width=288):
    """Aspect-preserving bilinear fit, RGB128 padding and official normalization."""
    import torch
    from torchvision.transforms import functional as F, InterpolationMode
    x = torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2)
    ih, iw = x.shape[-2:]
    scale = min(height / ih, width / iw)
    rh, rw = max(1, round(ih * scale)), max(1, round(iw * scale))
    x = F.resize(x, [rh, rw], interpolation=InterpolationMode.BILINEAR, antialias=True)
    dh, dw = height - rh, width - rw
    x = F.pad(x, [dw//2, dh//2, dw-dw//2, dh-dh//2], fill=128)
    x = F.convert_image_dtype(x, torch.float32)
    return F.normalize(x, processor.mean, processor.std).permute(1, 0, 2, 3).contiguous()


def synchronize(device):
    import torch
    device = torch.device(device)
    if device.type == 'mps':
        torch.mps.synchronize()
    elif device.type == 'cuda':
        torch.cuda.synchronize(device)


class ActionRecognizer:
    """Load official MViTv2-S weights and score every sampled video window.

    Defaults reproduce the selected development configuration. The model is
    loaded lazily; cache-only use does not require torch or torchvision.
    Batch size is configurable, but defaults to 1 for lower memory use.
    """
    def __init__(self, device=None, batch_size=1):
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError('batch_size must be a positive integer')
        self.device = device
        self.batch_size = batch_size
        self.model = None
        self.processor = None
        self.labels = None
        self.shooting_class_id = None

    def load_model(self):
        import torch
        from torchvision.models.video import mvit_v2_s, MViT_V2_S_Weights
        if self.model is not None:
            return
        if self.device is None:
            self.device = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
        self.device = str(torch.device(self.device))
        weights = MViT_V2_S_Weights.KINETICS400_V1
        self.processor = weights.transforms()
        self.labels = weights.meta['categories']
        self.shooting_class_id = next(i for i, label in enumerate(self.labels) if label.strip().lower() == 'shooting basketball')
        self.model = mvit_v2_s(weights=weights).to(self.device).eval()

    def predict_batch(self, clips):
        """Return one shooting score and ranked class summary per clip."""
        import torch
        self.load_model()
        synchronize(self.device)
        start = time.perf_counter()
        with torch.inference_mode():
            x = torch.stack(clips).to(self.device)
            probabilities = dynamic_forward(self.model, x).float().softmax(-1).cpu().numpy()
        synchronize(self.device)
        elapsed = time.perf_counter() - start
        if probabilities.shape != (len(clips), len(self.labels)) or not np.isfinite(probabilities).all():
            raise ValueError('Invalid MViTv2 output')
        results = []
        for row in probabilities:
            ranked = np.argsort(-row)
            results.append(dict(shooting_score=float(row[self.shooting_class_id]),
                                shooting_rank=int(np.flatnonzero(ranked == self.shooting_class_id)[0])+1,
                                top_predictions=[dict(class_id=int(i), label=self.labels[int(i)], score=float(row[i])) for i in ranked[:5]],
                                inference_time=elapsed / len(clips)))
        return results

    def process_video(self, video, tracked, skip_window_ids=None, progress_every=50):
        """Score full-video windows using tracking timestamps only.

        `video` is the existing VideoProcessor. `tracked` supplies timing, not
        person/ball/hoop observations. Optional skipped IDs must be explicitly
        supplied by the caller; skipped windows keep null scores, not zeros.
        """
        if video.get_metadata() != tracked['metadata']:
            raise ValueError('Video and tracking metadata do not match')
        windows = create_windows(tracked)
        skip = set(skip_window_ids or [])
        if not skip.issubset({w['window_id'] for w in windows}):
            raise ValueError('Unknown skipped window ID')
        results = [{**w, 'status': 'skipped' if w['window_id'] in skip else 'pending', 'MViTv2-S': None} for w in windows]
        selected = [w for w in windows if w['window_id'] not in skip]
        start = time.perf_counter()
        if selected:
            self.load_model()
        clips, indices = [], []
        completed = 0

        def flush():
            nonlocal completed
            for index, prediction in zip(indices, self.predict_batch(clips)):
                results[index]['status'] = 'available'
                results[index]['MViTv2-S'] = prediction
            completed += len(indices)
            clips.clear()
            indices.clear()
            if progress_every and (completed % progress_every < self.batch_size or completed == len(selected)):
                print(f'MViTv2-S: {completed}/{len(selected)} windows', flush=True)

        with closing(iter_sampled_windows(video, selected)) as samples:
            for window, images in samples:
                clips.append(prepare_clip(images, self.processor))
                indices.append(window['window_id'] - 1)
                if len(clips) == self.batch_size:
                    flush()
            if clips:
                flush()
        return dict(metadata=tracked['metadata'], configuration=dict(model='MViTv2-S', weights='KINETICS400_V1',
                    input_mode='full-rect-160x288', height=160, width=288, num_frames=16, window_seconds=2.,
                    stride_seconds=.25, letterbox_fill=128, batch_size=self.batch_size, device=self.device,
                    selective_inference=bool(skip)), summary=dict(total_windows=len(windows), inferred_windows=completed,
                    skipped_windows=len(skip), runtime_seconds=time.perf_counter()-start), windows=results)

    save_cache = staticmethod(save_cache)
    load_cache = staticmethod(load_cache)
