#!/usr/bin/env python3
"""Phase 5A integration test: reuse Phase 1–4 caches; no model inference.

Run with --self-test for generated CFR/VFR footage and edge cases, or with
--video and --cache-dir for a real session. No annotation file is required.
"""
import argparse
from copy import deepcopy
from datetime import datetime
from fractions import Fraction
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from stage1.shot_extractor import ShotExtractor, load_json, save_json, plan_clips, TIMESTAMP_TOLERANCE


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def verify_mapping(tracked, candidates, result, out):
    """Independent linear reference selection and decoded-output checks."""
    from stage1.video_processor import VideoProcessor
    expected = candidates['candidates']
    require(len(result['shots']) == len(expected), 'Candidate count changed')
    require(result['summary']['decoded_source_frames'] == len(tracked['frames']), 'Source count mismatch')
    require(len(list((out/'shots').iterdir())) == len(expected), 'Unexpected shot directories')
    for sid, (c, info) in enumerate(zip(expected, result['shots']), 1):
        require(info['shot_id'] == sid and info['candidate_id'] == c['event_id'], 'Candidate identity changed')
        for k in ('clip_start_time', 'clip_end_time', 'peak_time', 'source'):
            require(info[k] == c[k], f'Candidate {sid}: changed {k}')
        selected = [f for f in tracked['frames'] if c['clip_start_time'] <= f['timestamp'] < c['clip_end_time']]
        side = load_json(out/info['frames_path'])
        require(side['shot_id'] == sid, 'Sidecar shot ID mismatch')
        records = side['frames']
        require(len(records) == info['clip_frame_count'] == len(selected), f'Shot {sid}: frame count mismatch')
        vp = VideoProcessor(out/info['clip_path'])
        m = vp.get_metadata()
        require((m['width'], m['height']) == (tracked['metadata']['width'], tracked['metadata']['height']), 'Resolution changed')
        for j, (r, s) in enumerate(zip(records, selected)):
            require(r['clip_frame_id'] == j and r['source_frame_id'] == s['frame_id'], 'Frame identity mismatch')
            require(abs(r['source_timestamp']-s['timestamp']) <= TIMESTAMP_TOLERANCE, 'Source timestamp mismatch')
            require(all(r[k] == s[k] for k in ('person', 'hoop', 'ball')), 'Observation mismatch')
            require(abs(r['clip_timestamp']-(s['timestamp']-selected[0]['timestamp'])) <= TIMESTAMP_TOLERANCE*2, 'Cadence changed')
        n = 0
        for frame in vp.frames():
            require(n < len(records), 'Extra decoded clip frame')
            require(frame['frame_id'] == n and abs(frame['timestamp']-records[n]['clip_timestamp']) <= TIMESTAMP_TOLERANCE, 'Decoded clip/sidecar mismatch')
            n += 1
        require(n == len(records), 'Missing decoded clip frame')
        print(f"  shot_{sid:03d}: {n} frames | source {selected[0]['frame_id']}–{selected[-1]['frame_id']} | {info['max_timestamp_error_seconds']:.9f}s max timing error", flush=True)


def synthetic_source(path, ticks):
    """Generate timestamped source video with a different grayscale per frame."""
    import av
    import numpy as np
    tb = Fraction(1, 1000)
    with av.open(str(path), 'w', format='mp4', options={'video_track_timescale':'1000'}) as out:
        stream = out.add_stream('libx264', rate=25)
        stream.width, stream.height = 96, 64
        stream.pix_fmt = 'yuv420p'
        stream.time_base = stream.codec_context.time_base = tb
        stream.codec_context.max_b_frames = 0
        stream.options = {'crf':'12'}
        for i, tick in enumerate(ticks):
            image = np.full((64,96,3), 24+20*i, dtype=np.uint8)
            f = av.VideoFrame.from_ndarray(image, format='bgr24')
            f.pts, f.time_base = tick, tb
            for packet in stream.encode(f):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


def synthetic_tests():
    from stage1.video_processor import VideoProcessor
    with tempfile.TemporaryDirectory(prefix='phase5a-test-') as tmp:
        root = Path(tmp)
        for mode, ticks in [('cfr',[0,40,80,120,160,200,240,280]),
                            ('vfr',[0,30,85,125,210,240,310,390])]:
            print(f'=== synthetic {mode} ===', flush=True)
            video = root/f'{mode}.mp4'
            synthetic_source(video,ticks)
            vp = VideoProcessor(video)
            decoded = list(vp.frames())
            require(len(decoded)==len(ticks), 'Synthetic source generation changed frame count')
            require(all(abs(f['timestamp']-t/1000)<1e-6 for f,t in zip(decoded,ticks)), 'Synthetic source generation changed timing')
            tracked = dict(metadata=vp.get_metadata(),start_time=0.,end_time=None,
                frames=[dict(frame_id=f['frame_id'],timestamp=f['timestamp'],person=None,
                    ball={'bbox':None,'frame_id':f['frame_id'],'timestamp':f['timestamp']},hoop={'bbox':None}) for f in decoded])
            t = [f['timestamp'] for f in decoded]
            spans = [(0,t[4]),(t[2],t[-1]+.001),(t[4],t[5]),(t[-1],t[-1]+.001)]
            candidates = dict(metadata=tracked['metadata'],candidates=[dict(event_id=i+1,source=('both' if i==0 else 'action_only'),peak_time=a,
                clip_start_time=a,clip_end_time=b) for i,(a,b) in enumerate(spans)])
            out = root/f'{mode}-output'
            result = ShotExtractor().process_video(video,tracked,candidates,out)
            verify_mapping(tracked,candidates,result,out)
            require([s['clip_frame_count'] for s in result['shots']]==[4,6,1,1], 'Half-open/overlap selection incorrect')
            for s in result['shots']:
                side = load_json(out/s['frames_path'])['frames']
                for f,r in zip(VideoProcessor(out/s['clip_path']).frames(),side):
                    # Grayscale levels are separated enough to detect wrong/duplicated frames.
                    require(abs(float(f['image'].mean())-float(decoded[r['source_frame_id']]['image'].mean()))<6, 'Pixel content/order mismatch')
            empty = dict(metadata=tracked['metadata'],candidates=[])
            empty_out = root/f'{mode}-empty'
            er = ShotExtractor().process_video(video,tracked,empty,empty_out)
            verify_mapping(tracked,empty,er,empty_out)
            wrong = deepcopy(tracked)
            wrong['frames'][2]['timestamp'] += .001
            fail_out = root/f'{mode}-failure'
            try:
                ShotExtractor().process_video(video,wrong,candidates,fail_out)
            except ValueError:
                require(not fail_out.exists(), 'Partial output published after failure')
            else:
                raise AssertionError('Incorrect tracking timestamp was accepted')
        print('PASS: synthetic CFR/VFR, half-open boundaries, overlap, single-frame clips, null observations, empty candidates, source mismatch, and frame content/order', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video', help='Filename in data/raw, or explicit video path')
    p.add_argument('--cache-dir', type=Path, help='Phase 1–4 output directory containing both JSON caches')
    p.add_argument('--output-dir', type=Path, help='New output directory (must not exist)')
    p.add_argument('--self-test', action='store_true', help='Run synthetic CFR/VFR tests instead of a session')
    p.add_argument('--crf', type=int, default=18)
    args = p.parse_args()
    if args.self_test:
        if args.video or args.cache_dir or args.output_dir:
            p.error('--self-test cannot be combined with session paths')
        synthetic_tests()
        return
    if not args.video or not args.cache_dir:
        p.error('--video and --cache-dir are required (or use --self-test)')
    video = Path(args.video)
    if video.parent == Path('.') and not video.is_file():
        video = ROOT/'data/raw'/video
    out = args.output_dir or Path(__file__).resolve().parent/'outputs'/video.stem/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out = out.resolve()
    tracked = load_json(args.cache_dir/'tracked_detections.json')
    candidates = load_json(args.cache_dir/'shot_candidates.json')
    print('Video:',video.resolve(), '\nCache:',args.cache_dir.resolve(),'\nOutput:',out,flush=True)
    start = time.perf_counter()
    result = ShotExtractor(crf=args.crf).process_video(video,tracked,candidates,out)
    extraction_seconds = time.perf_counter()-start
    verify_mapping(tracked,candidates,result,out)
    report = dict(status='passed', cache_dir=str(args.cache_dir.resolve()),
                  extraction_seconds=extraction_seconds, total_test_seconds=time.perf_counter()-start,
                  **result['summary'])
    save_json(out/'test_report.json',report)
    print('PASS:',report,flush=True)
    print('Saved:',out,flush=True)


if __name__ == '__main__':
    main()
