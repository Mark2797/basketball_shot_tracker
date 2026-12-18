"""Phase 5A: extract every Phase 4 candidate and preserve source-frame mapping.

Video-only H.264 MP4 output; re-encoded at the original dimensions and
presentation cadence. No neural inference, boundary refinement, or filtering.
"""
from bisect import bisect_left
from contextlib import closing
from fractions import Fraction
import json
import math
from pathlib import Path
import tempfile

from .video_processor import CONVERSION_FLAGS, VideoProcessor


# x264 auto-selects thread counts from host hardware, affecting rate control.
ENCODER_THREADS = 4
TIME_BASE = Fraction(1, 1_000_000)
TIMESTAMP_TOLERANCE = 2e-6  # allow source/MP4 time-base rounding


def save_json(path, payload):
    with Path(path).open('w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, allow_nan=False)
        f.write('\n')


def load_json(path):
    with Path(path).open(encoding='utf-8') as f:
        return json.load(f)


def plan_clips(tracked, shot_candidates):
    """Validate caches and map half-open candidate intervals to source IDs.

    The tracker must cover the entire source, starting with frame zero.
    Every candidate is preserved, including overlapping and uncertain ones.
    """
    if tracked['metadata'] != shot_candidates['metadata']:
        raise ValueError('Tracking and candidate metadata do not match')
    if tracked.get('start_time', 0) != 0 or tracked.get('end_time') is not None:
        raise ValueError('Extraction requires the full source tracking timeline')
    frames = tracked['frames']
    if not frames:
        raise ValueError('Empty tracking timeline')
    times = []
    for i, record in enumerate(frames):
        t = float(record['timestamp'])
        if record['frame_id'] != i or not math.isfinite(t) or t < 0:
            raise ValueError(f'Invalid tracked frame identity/timestamp at {i}')
        if times and t < times[-1]:
            raise ValueError(f'Decreasing tracked timestamp at {i}')
        if not all(k in record for k in ('person', 'hoop', 'ball')):
            raise ValueError(f'Missing tracked observations at frame {i}')
        times.append(t)
    if abs(times[0]) > TIMESTAMP_TOLERANCE:
        raise ValueError('Expected source-relative timestamps starting at zero')
    plans = []
    ids = set()
    for shot_id, c in enumerate(shot_candidates['candidates'], 1):
        cid = c['event_id']
        if not isinstance(cid, int) or isinstance(cid, bool) or cid < 1 or cid in ids:
            raise ValueError(f'Invalid or duplicate candidate ID: {cid}')
        ids.add(cid)
        start, end = float(c['clip_start_time']), float(c['clip_end_time'])
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
            raise ValueError(f'Invalid candidate interval: {cid}')
        first, stop = bisect_left(times, start), bisect_left(times, end)
        if first == stop:
            raise ValueError(f'Candidate {cid} contains no decoded source frames')
        plans.append(dict(shot_id=shot_id, candidate_id=cid, start=start, end=end,
                          first=first, stop=stop, candidate=c))
    return plans


class _ClipWriter:
    """Own a single output container and encode independently timed YUV frames."""
    def __init__(self, path, width, height, rate, crf, preset):
        import av
        self.path = path
        self.container = av.open(str(path), mode='w', format='mp4',
                                 options={'video_track_timescale': '1000000',
                                          'movflags': '+faststart'})
        try:
            self.stream = self.container.add_stream('libx264', rate=rate)
            self.stream.width = width
            self.stream.height = height
            # 4:2:0 is broadly compatible but requires even dimensions.
            self.stream.pix_fmt = 'yuv420p' if width % 2 == height % 2 == 0 else 'yuv444p'
            self.stream.time_base = TIME_BASE
            self.stream.codec_context.time_base = TIME_BASE
            self.stream.codec_context.max_b_frames = 0
            self.stream.codec_context.thread_count = ENCODER_THREADS
            self.stream.options = {'crf': str(crf), 'preset': preset,
                                   'x264-params': 'cpu-independent=1'}
            self.records = []
            self.last_pts = None
        except BaseException:
            self.container.close()
            raise

    def write(self, source, tracked_record):
        import av
        t = source['timestamp']
        origin = self.records[0]['source_timestamp'] if self.records else t
        pts = round((t - origin) / float(TIME_BASE))
        # MP4/H.264 needs distinct presentation times. Fail rather than
        # silently drop, duplicate, or retime coincident timestamps.
        if self.last_pts is not None and pts <= self.last_pts:
            raise ValueError(f'Clip has coincident timestamps at source frame {source["frame_id"]}')
        # Preserve native YUV samples. Each overlapping clip needs its own
        # frame with independent PTS and no inherited source picture type.
        fmt = self.stream.pix_fmt
        decoded = source['frame']
        if not self.records and decoded.format.name == fmt:
            # Native samples must keep their original matrix and range tags.
            self.stream.codec_context.colorspace = decoded.colorspace
            self.stream.codec_context.color_range = decoded.color_range
        samples = decoded.to_ndarray(format=fmt, interpolation=CONVERSION_FLAGS)
        frame = av.VideoFrame.from_ndarray(samples, format=fmt)
        frame.pts = pts
        frame.time_base = TIME_BASE
        for packet in self.stream.encode(frame):
            self.container.mux(packet)
        self.records.append(dict(clip_frame_id=len(self.records),
                                 clip_timestamp=pts * float(TIME_BASE),
                                 source_frame_id=source['frame_id'],
                                 source_timestamp=t,
                                 person=tracked_record['person'],
                                 hoop=tracked_record['hoop'],
                                 ball=tracked_record['ball']))
        self.last_pts = pts

    def finish(self):
        try:
            for packet in self.stream.encode():
                self.container.mux(packet)
        finally:
            self.close()

    def close(self):
        if self.container is not None:
            container, self.container = self.container, None
            container.close()


def _validate_encoded_clip(path, records, width, height):
    """Verify actual decoded clip frames; use their timestamps in the sidecar."""
    import av
    observed = []
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            if (frame.width, frame.height) != (width, height):
                raise ValueError(f'Unexpected encoded resolution: {path}')
            if frame.time is None or not math.isfinite(frame.time):
                raise ValueError(f'Invalid encoded timestamp: {path}')
            observed.append(float(frame.time))
    if len(observed) != len(records):
        raise ValueError(f'Encoded frame count mismatch: {path}')
    if not observed or abs(observed[0]) > TIMESTAMP_TOLERANCE:
        raise ValueError(f'Encoded clip does not start at time zero: {path}')
    origin = records[0]['source_timestamp']
    max_error = 0.0
    for i, (t, record) in enumerate(zip(observed, records)):
        local = t - observed[0]
        error = abs(local - (record['source_timestamp'] - origin))
        if error > TIMESTAMP_TOLERANCE or (i and t <= observed[i-1]):
            raise ValueError(f'Encoded frame timing mismatch at clip frame {i}: {path}')
        max_error = max(max_error, error)
        record['clip_timestamp'] = local
    return max_error


class ShotExtractor:
    """Extract candidates in one sequential source decode, then verify outputs.

    Default to lossless coding to preserve small changes in the net between
    frames. This uses more intermediate disk space than lossy H.264.
    Output directory must not exist. A failed run leaves no published partial
    output. Returned paths are relative to that directory.
    """
    def __init__(self, crf=0, preset='veryfast'):
        if not isinstance(crf, int) or not 0 <= crf <= 51:
            raise ValueError('CRF must be an integer in [0, 51]')
        self.crf = crf
        self.preset = preset

    def process_video(self, video_path, tracked, shot_candidates, output_dir):
        processor = VideoProcessor(video_path)
        metadata = processor.get_metadata()
        if metadata != tracked['metadata']:
            raise ValueError('Source metadata differs from the tracking cache')
        plans = plan_clips(tracked, shot_candidates)
        width, height = metadata['width'], metadata['height']
        fps = metadata.get('fps')
        # Nominal encoder rate is a hint; explicit frame PTS control cadence.
        rate = Fraction(float(fps)).limit_denominator(100_000) if fps and math.isfinite(fps) and fps > 0 else Fraction(30)
        frames = tracked['frames']
        output_dir = Path(output_dir).resolve()
        if output_dir.exists():
            raise FileExistsError(output_dir)
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        starts = sorted(plans, key=lambda p: (p['first'], p['shot_id']))
        summaries = {}
        active = {}
        cursor = 0
        decoded = 0
        actual_times = []
        with tempfile.TemporaryDirectory(prefix='.extract-', dir=output_dir.parent) as tmp:
            root = Path(tmp) / 'result'
            (root / 'shots').mkdir(parents=True)
            try:
                with closing(processor.frames(native=True)) as source_frames:
                    for source in source_frames:
                        i = source['frame_id']
                        if i != decoded or i >= len(frames):
                            raise ValueError('Source frame count/order differs from tracking cache')
                        cached = frames[i]
                        if abs(source['timestamp'] - cached['timestamp']) > TIMESTAMP_TOLERANCE:
                            raise ValueError(f'Source timestamp differs from tracking cache at frame {i}')
                        decoded += 1
                        actual_times.append(source['timestamp'])
                        while cursor < len(starts) and starts[cursor]['first'] == i:
                            p = starts[cursor]
                            folder = root / 'shots' / f"shot_{p['shot_id']:03d}"
                            folder.mkdir()
                            w = _ClipWriter(folder / 'clip.mp4', width, height, rate, self.crf, self.preset)
                            active[p['shot_id']] = (p, w, folder)
                            cursor += 1
                        for sid, (p, w, folder) in list(active.items()):
                            w.write(source, cached)
                            if i + 1 == p['stop']:
                                w.finish()
                                if len(w.records) != p['stop'] - p['first']:
                                    raise ValueError(f'Unexpected source frame count for shot {sid}')
                                error = _validate_encoded_clip(w.path, w.records, width, height)
                                save_json(folder / 'frames.json', dict(shot_id=sid, frames=w.records))
                                c = p['candidate']
                                summaries[sid] = dict(shot_id=sid, candidate_id=p['candidate_id'],
                                    source=c['source'], peak_time=c['peak_time'],
                                    clip_start_time=p['start'], clip_end_time=p['end'],
                                    clip_frame_count=len(w.records),
                                    clip_path=str(w.path.relative_to(root)),
                                    frames_path=str((folder/'frames.json').relative_to(root)),
                                    first_source_frame_id=p['first'], last_source_frame_id=p['stop']-1,
                                    first_source_timestamp=w.records[0]['source_timestamp'],
                                    last_source_timestamp=w.records[-1]['source_timestamp'],
                                    max_timestamp_error_seconds=error)
                                del active[sid]
                if decoded != len(frames) or cursor != len(starts) or active:
                    raise ValueError('Incomplete source timeline or candidate extraction')
                for p in plans:
                    if (bisect_left(actual_times, p['start']), bisect_left(actual_times, p['end'])) != (p['first'], p['stop']):
                        raise ValueError(f"Source timing changes candidate boundaries: {p['candidate_id']}")
                result = dict(metadata=metadata, configuration=dict(codec='libx264', crf=self.crf,
                    preset=self.preset, threads=ENCODER_THREADS, cpu_independent=True,
                    video_only=True, time_base=str(TIME_BASE),
                    timestamp_tolerance_seconds=TIMESTAMP_TOLERANCE),
                    summary=dict(decoded_source_frames=decoded, candidates=len(plans),
                                 exported_clips=len(summaries),
                                 exported_frames=sum(s['clip_frame_count'] for s in summaries.values()),
                                 max_timestamp_error_seconds=max((s['max_timestamp_error_seconds'] for s in summaries.values()), default=0.0)),
                    shots=[summaries[sid] for sid in sorted(summaries)])
                save_json(root / 'extraction_summary.json', result)
                if output_dir.exists():
                    raise FileExistsError(output_dir)
                root.rename(output_dir)
                return result
            finally:
                for _, w, _ in active.values():
                    w.close()
