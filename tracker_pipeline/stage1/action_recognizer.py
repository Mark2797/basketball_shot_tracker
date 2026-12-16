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
            or np.any(np.diff(times) < 0)):
        raise ValueError('Expected a complete, ordered, source-relative frame timeline')
    if tracked.get('start_time', 0) != 0 or tracked.get('end_time') is not None:
        raise ValueError('Phase 4 expects a full-video tracking cache')
    # Container-reported frame counts can be absent or inaccurate (e.g. VFR).
    # Use the complete sequentially decoded tracking timeline, not that hint.
    return ids, times


def create_windows(tracked, window_seconds=2.0, stride_seconds=0.25, num_frames=16):
    """Keep the validated sampler; fall back to real frames for sparse timing.

    Every scored window has 16 samples by default. On irregular timing, choose
    distinct in-window frames when possible, otherwise repeat genuine frames.
    No synthetic motion is generated. A window with insufficient temporal
    evidence is explicitly unavailable; it must not suppress geometry events.
    """
    ids, timestamps = frame_timing(tracked)
    if (not np.isfinite([window_seconds, stride_seconds]).all()
            or window_seconds <= 0 or stride_seconds <= 0
            or not isinstance(num_frames, int) or num_frames <= 0):
        raise ValueError('Window, stride and frame count must be positive')
    last_start = float(timestamps[-1]) - window_seconds
    if last_start < 0:
        # Do not silently shorten the pretrained model's temporal context.
        # The caller may still obtain geometry-only candidates.
        return []
    starts = np.arange(0., last_start + 1e-9, stride_seconds)
    if last_start - starts[-1] > 1e-6:
        starts = np.append(starts, last_start)
    windows = []
    for i, start in enumerate(starts, 1):
        end = start + window_seconds
        targets = start + (np.arange(num_frames) + .5) * window_seconds / num_frames
        indices = np.searchsorted(timestamps, targets, side='left')
        # Preserve the exact development-video sampling whenever valid.
        if (np.all(indices < len(ids)) and len(np.unique(indices)) == num_frames
                and np.all(timestamps[indices] < end)):
            mode = 'midpoint_ceiling'
        else:
            lo = int(np.searchsorted(timestamps, start, side='left'))
            hi = int(np.searchsorted(timestamps, end, side='left'))
            available = timestamps[lo:hi]
            if len(np.unique(available)) < min(2, num_frames):
                indices = np.empty(0, dtype=int)
                mode = 'unavailable'
            else:
                right = np.clip(np.searchsorted(available, targets, side='left'), 0, len(available)-1)
                left = np.maximum(right-1, 0)
                nearest = np.where(abs(available[left]-targets) <= abs(available[right]-targets), left, right)
                if len(available) >= num_frames:
                    # Monotone constrained nearest sampling: reserve enough
                    # observations for the remaining bins, ensuring distinct IDs.
                    previous = -1
                    chosen = []
                    for j, k in enumerate(nearest):
                        k = int(np.clip(k, previous+1, len(available)-(num_frames-j)))
                        chosen.append(k)
                        previous = k
                    indices = lo + np.asarray(chosen, dtype=int)
                    mode = 'nearest_distinct'
                else:
                    indices = lo + nearest
                    mode = 'nearest_repeated'
        if num_frames > 1 and len(np.unique(timestamps[indices])) < 2:
            indices = np.empty(0, dtype=int)
            mode = 'unavailable'
        selected_ids, selected_times = ids[indices], timestamps[indices]
        windows.append(dict(window_id=i, start_time=float(start), end_time=float(end),
                            center_time=float((start+end)/2), frame_ids=selected_ids.tolist(),
                            timestamps=selected_times.tolist(), sampling_mode=mode,
                            unique_frame_count=int(len(np.unique(selected_ids)))))
    return windows


def iter_sampled_windows(video, windows):
    """Decode once; retain requested RGB frames until their final use.

    This also supports repeated frame IDs and irregular sampling, where a later
    window may request an earlier frame than the preceding window's first ID.
    """
    required = {fid: t for w in windows for fid, t in zip(w['frame_ids'], w['timestamps'])}
    last_use = {fid: i for i, w in enumerate(windows) for fid in w['frame_ids']}
    buffer = {}
    last = -1
    with closing(video.frames()) as decoder:
        for i, window in enumerate(windows):
            ids = window['frame_ids']
            if not ids:
                continue
            while last < max(ids):
                sample = next(decoder, None)
                if sample is None:
                    raise ValueError('Video ended before the last sampled frame')
                last = sample['frame_id']
                if last in required:
                    if not np.isclose(sample['timestamp'], required[last], rtol=0, atol=1e-6):
                        raise ValueError(f'Frame timestamp mismatch: {last}')
                    buffer[last] = np.ascontiguousarray(sample['image'][..., ::-1])
            if not all(fid in buffer for fid in ids):
                raise ValueError(f"Missing frames for window {window['window_id']}")
            yield window, np.stack([buffer[fid] for fid in ids])
            for fid in set(ids):
                if last_use[fid] == i:
                    del buffer[fid]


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
        from ..config import MODELS, MViT_FILE
        state = torch.load(MODELS / MViT_FILE, map_location='cpu', weights_only=True)
        self.model = mvit_v2_s(weights=None)
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()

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

    def process_video(self, video, tracked, progress_every=50):
        """Score full-video windows using tracking timestamps only.

        `video` is the existing VideoProcessor. `tracked` supplies timing, not
        person/ball/hoop observations. Score every available window; unavailable
        windows retain null scores, not zeros.
        """
        if video.get_metadata() != tracked['metadata']:
            raise ValueError('Video and tracking metadata do not match')
        windows = create_windows(tracked)
        results = [{**w, 'status': ('unavailable' if not w['frame_ids'] else
                    'pending'), 'MViTv2-S': None} for w in windows]
        selected = [w for w, result in zip(windows, results) if result['status'] == 'pending']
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
                    sampling_policy='midpoint_ceiling_with_in_window_fallback'), summary=dict(total_windows=len(windows), inferred_windows=completed,
                    unavailable_windows=sum(w['status']=='unavailable' for w in results),
                    repeated_sampling_windows=sum(w['sampling_mode']=='nearest_repeated' for w in results),
                    decoded_frame_count=len(tracked['frames']),
                    reported_frame_count_matches=(tracked['metadata']['total_frames']==len(tracked['frames'])
                        if tracked['metadata'].get('total_frames') else None),
                    action_unavailable_reason='video_shorter_than_window' if not windows else None,
                    runtime_seconds=time.perf_counter()-start), windows=results)

    save_cache = staticmethod(save_cache)
    load_cache = staticmethod(load_cache)
