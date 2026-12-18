#!/usr/bin/env python3
"""Fresh Phase 1–4 input adaptation benchmark (no Phase 0 required).

Place at stage1/test/test_input_adaptation/test_input_adaptation.py.
Run from the repository root. Generated footage is temporary, not a production
preprocessor. All production defaults are retained. Annotations are used only
for evaluation. The same source footage is used across cases: this measures
sensitivity to input transformations, NOT independent viewpoint generalization.
"""
import os
os.environ['ULTRALYTICS_SAFE_LOAD'] = '1'
os.environ['TORCH_FORCE_WEIGHTS_ONLY_LOAD'] = '1'

import argparse
from collections import Counter
import csv
from datetime import datetime, time as datetime_time, timedelta
from fractions import Fraction
import gc
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np

TEST_DIR = Path(__file__).resolve().parent
ROOT = TEST_DIR.parents[2]
STAGE1 = ROOT / 'stage1'

# Spatial tests retain aspect ratio; 4:3 and portrait are padded, not cropped
# or stretched. At FHD, the 4:3 case retains all 1920x1080 source pixels.
# No temporal interpolation: fps filter drops or repeats real frames.
FIT = 'scale={w}:{h}:force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=black'
CASES = {
    'original': (None, None, 'Original input; no re-encoding'),
    'reencoded': ('null', None, 'Same dimensions and timestamps; H.264 compression control'),
    '720p': ('scale=-2:720', None, 'Scale to 720 pixels high, preserve aspect ratio'),
    '480p': ('scale=-2:480', None, 'Scale to 480 pixels high, preserve aspect ratio'),
    '1440p': ('scale=-2:1440', None, 'Upsampling only; no new image detail'),
    '2160p': ('scale=-2:2160', None, '4K-height upsampling; no new image detail'),
    '15fps': ('fps=15:start_time=0:round=near', 15, 'CFR 15; drop frames'),
    '24fps': ('fps=24:start_time=0:round=near', 24, 'CFR 24; resample frames'),
    '30fps': ('fps=30:start_time=0:round=near', 30, 'CFR 30; resample frames'),
    '60fps': ('fps=60:start_time=0:round=near', 60, 'CFR 60; duplicate source frames when needed'),
    '5fps': ('fps=5:start_time=0:round=near', 5, 'Low-FPS stress test; repeated action samples may occur'),
    '4by3': (FIT.format(w=1920,h=1440), None, '4:3 padded canvas; no crop or stretch'),
    'portrait': (FIT.format(w=1080,h=1920), None, '9:16 padded canvas; not a real portrait camera view'),
    'vfr': ("select='not(eq(mod(n,5),1))'", None, 'Drop one in five frames, retain original presentation timestamps'),
}
DEFAULT_CASES = ['original','reencoded','720p','480p','15fps','24fps','4by3','vfr']
SMOKE_CASES = ['original','720p','15fps']


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, allow_nan=False)
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def run_command(cmd):
    result = subprocess.run([str(x) for x in cmd], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f'Command failed ({result.returncode}): {cmd!r}\n{result.stderr}')
    return result.stdout


def probe(path):
    data = json.loads(run_command(['ffprobe','-v','error','-select_streams','v:0',
                                  '-show_streams','-show_format','-of','json',path]))
    if not data.get('streams'):
        raise ValueError(f'No video stream: {path}')
    return data['streams'][0]


def check_source(stream):
    # The current benchmark is for the known landscape session. Do not silently
    # let ffmpeg apply a rotation or anamorphic conversion not applied by PyAV.
    sar = stream.get('sample_aspect_ratio')
    if sar not in (None, 'N/A', '1:1', '0:1'):
        raise ValueError(f'Non-square pixel source ({sar}); not supported by this benchmark')
    rotation = float(stream.get('tags',{}).get('rotate',0))
    rotations = [rotation] + [float(d.get('rotation',0)) for d in stream.get('side_data_list',[])]
    if any(abs(r % 360)>1e-6 for r in rotations):
        raise ValueError('Rotated source; use an orientation-normalized input for this benchmark')
    if stream.get('color_transfer') in ('smpte2084','arib-std-b67'):
        raise ValueError('HDR source; this SDR benchmark does not perform tone mapping')


def encode(source, target, filt, fps, limit=None):
    filters = 'setpts=PTS-STARTPTS,' + filt + ',setsar=1'
    cmd = ['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-y','-noautorotate',
           '-i',str(source),'-map','0:v:0','-an','-sn','-dn','-vf',filters]
    if limit is not None:
        cmd += ['-t',str(limit)]
    if fps is None:
        # Preserve source timing using an explicit positive rational. The old
        # -enc_time_base -1 alias was deprecated and removed in newer FFmpeg.
        # Explicit ratios work across versions without relying on that alias.
        source_time_base = Fraction(probe(source)['time_base'])
        if source_time_base <= 0:
            raise ValueError(f'Invalid source video time base: {source_time_base}')
        cmd += ['-fps_mode','passthrough','-enc_time_base',
                f'{source_time_base.numerator}:{source_time_base.denominator}']
    else:
        cmd += ['-fps_mode','cfr','-r',str(fps)]
    cmd += ['-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p',
            '-map_metadata','-1','-movflags','+faststart',str(target)]
    start = time.perf_counter()
    run_command(cmd)
    return dict(command=cmd, seconds=time.perf_counter()-start)


def prepare_case(name, source, tempdir):
    filt, fps, desc = CASES[name]
    if name == 'original':
        path = source
        conversion = dict(command=None, seconds=0.)
    else:
        path = tempdir / f'{source.stem}__{name}.mp4'
        conversion = encode(source, path, filt, fps)
    info = probe(path)
    if name != 'original' and (info['codec_name']!='h264' or info.get('pix_fmt')!='yuv420p'):
        raise RuntimeError('Unexpected generated video codec or pixel format')
    if name in ('720p','480p','1440p','2160p') and info['height'] != int(name[:-1]):
        raise RuntimeError('Unexpected generated resolution')
    if name in ('4by3','portrait') and (info['width'],info['height']) != ((1920,1440) if name=='4by3' else (1080,1920)):
        raise RuntimeError('Unexpected padded canvas size')
    return path, dict(case=name, description=desc, conversion=conversion, video_sha256=sha256(path),
                      video_bytes=path.stat().st_size, stream=info)


# Retained Phase 4 evaluation protocol (same one-to-one matching and coverage).
def parse_annotation_time(value):
    """Convert Excel clock or duration values to elapsed seconds."""

    if isinstance(value, datetime_time):
        return (
            value.hour * 3600
            + value.minute * 60
            + value.second
            + value.microsecond / 1e6
        )

    if isinstance(value, timedelta):
        return value.total_seconds()

    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
    ):
        # Numeric annotations are expressed in seconds.
        return float(value)

    if isinstance(value, str):
        parts = value.strip().split(":")

        if len(parts) in (2, 3):
            return sum(
                float(part) * 60**i
                for i, part in enumerate(reversed(parts))
            )

    raise ValueError(
        f"Unsupported annotation time: {value!r}"
    )


def evaluate_events(events, ground_truth):
    """Evaluate candidate events using one-to-one peak matching.

    Each annotated shot can be matched at most once.
    Additional predictions within an already matched interval
    are classified as duplicate false positives.
    """

    matched = set()
    evaluated = []

    for event in sorted(
        events,
        key=lambda e: e["peak_time"]
    ):
        result = dict(event)

        overlapping = [
            shot for shot in ground_truth
            if (
                shot["start_time"]
                <= event["peak_time"]
                <= shot["end_time"]
            )
        ]

        available = [
            shot for shot in overlapping
            if shot["shot_id"] not in matched
        ]

        if available:
            shot_id = available[0]["shot_id"]

            matched.add(shot_id)

            result.update(
                status="TP",
                matched_shot_id=shot_id,
                fp_type=None
            )

        else:
            result.update(
                status="FP",
                matched_shot_id=None,
                fp_type=(
                    "duplicate"
                    if overlapping
                    else "outside_ground_truth"
                )
            )

        evaluated.append(result)

    missed = [
        shot for shot in ground_truth
        if shot["shot_id"] not in matched
    ]

    tp = len(matched)
    fp = len(events) - tp
    fn = len(missed)

    precision = (
        tp / (tp + fp)
        if tp + fp else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0.0
    )

    f1 = (
        2 * tp / (2 * tp + fp + fn)
        if 2 * tp + fp + fn else 0.0
    )

    # F2 assigns greater importance to recall than precision.
    f2 = (
        5 * tp / (5 * tp + fp + 4 * fn)
        if 5 * tp + fp + 4 * fn else 0.0
    )

    return {
        "predicted_count": len(events),

        "ground_truth_count": len(ground_truth),

        "count_error": (
            len(events) - len(ground_truth)
        ),

        "tp": tp,
        "fp": fp,
        "fn": fn,

        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f2": f2,

        "duplicate_fp": sum(
            e["fp_type"] == "duplicate"
            for e in evaluated
        ),

        "outside_fp": sum(
            e["fp_type"] == "outside_ground_truth"
            for e in evaluated
        ),

        "events": evaluated,
        "missed_shots": missed
    }


def evaluate_clip_coverage(events, ground_truth):
    """Measure how much of each annotated shot is covered.

    Use the best single candidate clip for each ground truth
    interval. This metric is independent of peak matching.
    """

    shot_results = []

    for shot in ground_truth:
        start = shot["start_time"]
        end = shot["end_time"]

        duration = end - start

        best_event_id = None
        best_coverage = 0.0

        for event in events:
            overlap = max(
                0.0,
                min(event["clip_end_time"], end)
                - max(event["clip_start_time"], start)
            )

            coverage = overlap / duration

            if coverage > best_coverage:
                best_coverage = coverage

                best_event_id = event["event_id"]

        if best_coverage >= 1.0 - 1e-9:
            status = "full"

        elif best_coverage > 0:
            status = "partial"

        else:
            status = "missing"

        shot_results.append({
            "shot_id": shot["shot_id"],

            "start_time": start,
            "end_time": end,

            "best_event_id": best_event_id,

            "coverage": float(best_coverage),

            "status": status
        })

    return {
        "total_shots": len(ground_truth),

        "full_coverage": sum(
            r["status"] == "full"
            for r in shot_results
        ),

        "partial_coverage": sum(
            r["status"] == "partial"
            for r in shot_results
        ),

        "missing": sum(
            r["status"] == "missing"
            for r in shot_results
        ),

        "mean_coverage": float(np.mean([
            r["coverage"]
            for r in shot_results
        ])),

        "shots": shot_results
    }


def load_annotations(path, last_timestamp):
    from openpyxl import load_workbook
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = list(book.active.values)
    finally:
        book.close()
    if rows[0][:3] != ("Start Time", "End Time", "Make/Miss"):
        raise ValueError("Unexpected annotation header")
    shots = []
    for row in rows[1:]:
        if all(v is None for v in row):
            continue
        start, end, outcome = row[:3]
        start, end = map(parse_annotation_time, (start, end))
        outcome = outcome.strip().lower()
        if not 0 <= start < end <= last_timestamp or outcome not in {"make", "miss"}:
            raise ValueError(f"Invalid annotation: {row}")
        shots.append(dict(shot_id=len(shots)+1, start_time=start, end_time=end, outcome=outcome))
    if not shots or any(a["end_time"] + 0.5 >= b["start_time"] - 0.5 for a,b in zip(shots,shots[1:])):
        raise ValueError("The retained evaluator requires ordered intervals that remain disjoint at ±0.5s tolerance")
    return shots



def validate_caches(raw, tracked):
    if raw['metadata'] != tracked['metadata'] or raw['configuration'] != tracked['detection_configuration']:
        raise ValueError('Detection/tracking metadata mismatch')
    frames = raw['frames']
    if not frames or len(frames) != len(tracked['frames']):
        raise ValueError('Unexpected tracking frame count')
    w,h = (raw['metadata'][k] for k in ('width','height'))
    prev = -math.inf
    for i,(r,t) in enumerate(zip(frames,tracked['frames'])):
        ts = r['timestamp']
        if r['frame_id'] != i or t['frame_id'] != i or ts != t['timestamp'] or not math.isfinite(ts) or ts < prev:
            raise ValueError(f'Invalid frame alignment at {i}')
        prev = ts
        # Validate observed boxes, not diagnostic Kalman predictions.
        boxes = [d['bbox'] for k in ('persons','primary_balls','fallback_balls','hoops','roi_balls') for d in r[k]]
        boxes += [d['bbox'] for d in (t['person'],t['ball'],t['hoop']) if d is not None and d['bbox'] is not None]
        for x1,y1,x2,y2 in boxes:
            if not all(map(math.isfinite,(x1,y1,x2,y2))) or not (-1e-4<=x1<=x2<=w+1e-4 and -1e-4<=y1<=y2<=h+1e-4):
                raise ValueError(f'Invalid observed box at {i}: {(x1,y1,x2,y2)}')


def timing_summary(tracked):
    times = np.array([f['timestamp'] for f in tracked['frames']], dtype=float)
    dt = np.diff(times)
    positive = dt[dt>0]
    return dict(decoded_frames=len(times), first_timestamp=float(times[0]), last_timestamp=float(times[-1]),
                effective_fps=float((len(times)-1)/(times[-1]-times[0])) if len(positive) else None,
                min_dt=float(dt.min()) if len(dt) else None, median_dt=float(np.median(dt)) if len(dt) else None,
                max_dt=float(dt.max()) if len(dt) else None,
                distinct_dt_microseconds=len(set(np.round(dt*1e6).astype(int).tolist())),
                duplicate_timestamps=int(np.count_nonzero(dt==0)))


def validate_variant_timing(name, actual, reference):
    """Check transformations against decoded source timing, not reported FPS."""
    if not len(actual) or not len(reference):
        raise ValueError('Empty decoded timeline')
    target_fps=CASES[name][1]
    if target_fps is not None:
        expected=np.arange(len(actual),dtype=float)/target_fps
        delta=float(np.max(np.abs(actual-expected)))
        # Source cadence conversion can change the endpoint by about one frame.
        end_delta=float(actual[-1]-reference[-1])
        if delta>1e-4 or abs(end_delta)>max(.15,2/target_fps):
            raise ValueError(f'Unexpected CFR timing: grid error={delta}, endpoint delta={end_delta}')
        return dict(mode='cfr',target_fps=target_fps,max_grid_error_seconds=delta,last_timestamp_delta_seconds=end_delta)
    expected=reference[np.arange(len(reference))%5!=1] if name=='vfr' else reference
    if len(expected)!=len(actual):
        raise ValueError(f'Timestamp-preserving variant frame count mismatch: {len(actual)} vs {len(expected)}')
    delta=float(np.max(np.abs(actual-expected)))
    # MP4 muxing may round timestamps to a slightly different time base.
    if delta>1e-3:
        raise ValueError(f'Unexpected timestamp change in {name}: {delta}s')
    return dict(mode='vfr_subset' if name=='vfr' else 'preserved',max_timestamp_error_seconds=delta,
                last_timestamp_delta_seconds=float(actual[-1]-reference[-1]))


def coverage_summary(raw,tracked):
    a,b = raw['frames'],tracked['frames']
    n = len(a)
    counts = dict(raw_person=sum(bool(f['persons']) for f in a),
                  raw_ball=sum(any(f[k] for k in ('primary_balls','fallback_balls','roi_balls')) for f in a),
                  raw_hoop=sum(bool(f['hoops']) for f in a),
                  tracked_person=sum(f['person'] is not None for f in b),
                  tracked_ball=sum(f['ball']['bbox'] is not None for f in b),
                  tracked_hoop=sum(f['hoop']['bbox'] is not None for f in b))
    return dict(counts=counts, fractions={k:v/n for k,v in counts.items()},
                ball_statuses=dict(Counter(f['ball']['status'] for f in b)),
                hoop_statuses=dict(Counter(f['hoop']['status'] for f in b)))


def evaluate(candidates, gt, duration):
    if gt[-1]['end_time'] > duration+1e-6:
        raise ValueError('Generated footage does not contain the full annotation timeline')
    expanded = [{**g,'start_time':max(0.,g['start_time']-.5),'end_time':min(duration,g['end_time']+.5)} for g in gt]
    strict = evaluate_events(candidates,gt)
    tolerant = evaluate_events(candidates,expanded)
    coverage = evaluate_clip_coverage(candidates,gt)
    def intersection(c,g):
        return max(0., min(c['clip_end_time'],g['end_time'])-max(c['clip_start_time'],g['start_time']))
    def tiou(c,g):
        overlap = intersection(c,g)
        union = (c['clip_end_time']-c['clip_start_time'])+(g['end_time']-g['start_time'])-overlap
        return overlap/union if union>0 else 0.
    return dict(strict=strict,tolerant=tolerant,coverage=coverage,
                mean_best_per_shot_tiou=float(np.mean([max((tiou(c,g) for c in candidates),default=0.) for g in gt])),
                multi_shot_clips=sum(sum(intersection(c,g)>1e-9 for g in gt)>1 for c in candidates))


def release_device(device):
    gc.collect()
    import torch
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache()
    elif str(device)=='mps' and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def run_case(path, folder, device, gt, modules):
    VideoProcessor,ObjectDetector,ObjectTracker,ActionRecognizer,ShotDetector = modules
    video = VideoProcessor(path)
    start = time.perf_counter()
    detector = ObjectDetector(model_dir=ROOT/'tracker_pipeline'/'models',device=device)
    detector_load = time.perf_counter()-start
    start = time.perf_counter()
    try:
        raw = detector.process_video(video,progress_every=250)
    finally:
        del detector
        release_device(device)
    detection_time = time.perf_counter()-start
    write_json(folder/'raw_detections.json',raw)
    start = time.perf_counter()
    tracked = ObjectTracker().process_detections(raw)
    tracking_time = time.perf_counter()-start
    validate_caches(raw,tracked)
    write_json(folder/'tracked_detections.json',tracked)
    timings = timing_summary(tracked)
    observations = coverage_summary(raw,tracked)
    del raw
    shot_detector = ShotDetector()
    recognizer = ActionRecognizer(device=device,batch_size=1)
    start = time.perf_counter()
    try:
        timeline = recognizer.process_video(video,tracked)
    finally:
        del recognizer
        release_device(device)
    action_time = time.perf_counter()-start
    write_json(folder/'action_timeline.json',timeline)
    start = time.perf_counter()
    result = shot_detector.process_detections(tracked,timeline)
    fusion_time = time.perf_counter()-start
    write_json(folder/'shot_candidates.json',result)
    report = dict(metadata=tracked['metadata'], timing=timings, observations=observations,
                  action=timeline['summary'], sampling_modes=dict(Counter(w.get('sampling_mode','unspecified') for w in timeline['windows'])),
                  shot_summary=result['summary'], detection_configuration=tracked['detection_configuration'],
                  tracking_configuration=tracked['configuration'], action_configuration=timeline['configuration'],
                  shot_configuration=result['configuration'],
                  runtime_seconds=dict(detector_load=detector_load, detection=detection_time, tracking=tracking_time,
                                       action=action_time,fusion=fusion_time,
                                       total=detector_load+detection_time+tracking_time+action_time+fusion_time))
    if gt is not None:
        report['evaluation'] = evaluate(result['candidates'],gt,shot_detector._duration(tracked))
    return report


def comparison_to_baseline(report, baseline):
    if 'evaluation' not in report or 'evaluation' not in baseline:
        return None
    e,b = report['evaluation'],baseline['evaluation']
    missed = lambda x,k: {g['shot_id'] for g in x[k]['missed_shots']}
    cov = {g['shot_id']:g['coverage'] for g in e['coverage']['shots']}
    bcov = {g['shot_id']:g['coverage'] for g in b['coverage']['shots']}
    new_strict = sorted(missed(e,'strict')-missed(b,'strict'))
    new_tolerant = sorted(missed(e,'tolerant')-missed(b,'tolerant'))
    reduced_coverage = sorted(i for i in bcov if cov[i]<bcov[i]-1e-9)
    fp_delta = e['strict']['fp']-b['strict']['fp']
    return dict(new_strict_missed_shot_ids=new_strict,new_tolerant_missed_shot_ids=new_tolerant,
                reduced_coverage_shot_ids=reduced_coverage,strict_fp_delta=fp_delta,
                no_new_misses_or_reduced_coverage_or_more_fp=not(new_strict or new_tolerant or reduced_coverage or fp_delta>0),
                last_timestamp_delta=report['timing']['last_timestamp']-baseline['timing']['last_timestamp'],
                runtime_ratio=report['runtime_seconds']['total']/baseline['runtime_seconds']['total'])


def flat_row(name, r):
    row = dict(case=name,status=r['status'])
    if r['status']!='completed':
        row['error']=r.get('error','')
        if 'stream' in r:
            row.update(width=r['stream'].get('width'), height=r['stream'].get('height'),
                       reported_fps=r['stream'].get('avg_frame_rate'),frames=r['stream'].get('nb_frames'))
        return row
    m,t,o,a,s = (r[k] for k in ('metadata','timing','observations','action','shot_summary'))
    row.update(width=m['width'],height=m['height'],reported_fps=m['fps'],actual_fps=t['effective_fps'],
               frames=t['decoded_frames'],min_dt=t['min_dt'],max_dt=t['max_dt'],last_timestamp=t['last_timestamp'],
               **{k+'_coverage':v for k,v in o['fractions'].items()},
               windows=a['total_windows'],inferred_windows=a['inferred_windows'],unavailable_windows=a['unavailable_windows'],
               repeated_sampling_windows=a['repeated_sampling_windows'],geometry_events=s['geometry_events'],
               action_events=s['action_events'],grouped_action_events=s['grouped_action_events'],candidates=s['candidates'],
               both=s['both'],geometry_only=s['geometry_only'],action_only=s['action_only'],total_clip_seconds=s['total_clip_seconds'],
               **{k+'_seconds':v for k,v in r['runtime_seconds'].items()})
    if 'evaluation' in r:
        e=r['evaluation']
        for kind in ('strict','tolerant'):
            row.update({kind+'_'+k:e[kind][k] for k in ('tp','fp','fn','precision','recall','f1','f2')})
        row.update(full_coverage=e['coverage']['full_coverage'],mean_coverage=e['coverage']['mean_coverage'],
                   mean_best_per_shot_tiou=e['mean_best_per_shot_tiou'],multi_shot_clips=e['multi_shot_clips'])
    c=r.get('comparison_to_original')
    if c:
        row.update(no_regression=c['no_new_misses_or_reduced_coverage_or_more_fp'],
                   new_strict_misses=';'.join(map(str,c['new_strict_missed_shot_ids'])),
                   new_tolerant_misses=';'.join(map(str,c['new_tolerant_missed_shot_ids'])),
                   reduced_coverage=';'.join(map(str,c['reduced_coverage_shot_ids'])))
    return row


def save_reports(folder, overall):
    write_json(folder/'comparison.json',overall)
    rows=[flat_row(name,r) for name,r in overall['cases'].items()]
    if rows:
        fields=list(dict.fromkeys(k for r in rows for k in r))
        with (folder/'comparison.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=fields)
            writer.writeheader(); writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video',default='session_01.mp4',help='Filename in data/raw or existing path')
    parser.add_argument('--annotations',type=Path,help='Excel labels; defaults to data/annotations/<video.name>_log.xlsx')
    parser.add_argument('--device',default=None,help='mps, cuda, cpu; default auto')
    parser.add_argument('--variants',nargs='+',choices=list(CASES),help='Original is always included first; default: '+', '.join(DEFAULT_CASES))
    parser.add_argument('--smoke-test',action='store_true',help='Use first 5 seconds; no shot metrics; default three cases')
    parser.add_argument('--prepare-only',action='store_true',help='Generate/probe cases only; no inference or labels; useful for FFmpeg validation')
    args=parser.parse_args()
    if args.smoke_test and args.annotations:
        parser.error('Smoke test is not a full-video evaluation; omit --annotations')
    source=Path(args.video).expanduser()
    if not source.is_file(): source=ROOT/'data/raw'/source
    source=source.resolve()
    if not source.is_file(): parser.error(f'Video not found: {source}')
    for tool in ('ffmpeg','ffprobe'):
        if not shutil.which(tool): parser.error(f'{tool} not found; install FFmpeg (macOS: brew install ffmpeg)')
    check_source(probe(source))
    cases=list(dict.fromkeys(['original']+(args.variants or (SMOKE_CASES if args.smoke_test else DEFAULT_CASES))))
    out=TEST_DIR/'outputs'/source.stem/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    overall=dict(source=str(source),source_sha256=sha256(source),mode='prepare_only' if args.prepare_only else 'smoke' if args.smoke_test else 'fresh_inference',
                 ffmpeg_version=run_command(['ffmpeg','-version']).splitlines()[0], cases={},requested_cases=cases,
                 note='Generated variants test the same footage, not independent camera views. No parameter tuning.')
    modules=None; gt=None; device=args.device
    if not args.prepare_only:
        sys.path.insert(0,str(ROOT))
        from stage1.video_processor import VideoProcessor
        from stage1.object_detector import ObjectDetector
        from stage1.object_tracker import ObjectTracker
        from stage1.action_recognizer import ActionRecognizer
        from stage1.shot_detector import ShotDetector
        import torch
        modules=(VideoProcessor,ObjectDetector,ObjectTracker,ActionRecognizer,ShotDetector)
        if device is None: device='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
        overall['device']=device
        overall['versions']={'python':sys.version,'torch':torch.__version__}
        from importlib.metadata import version, PackageNotFoundError
        for package in ('av','torchvision','ultralytics','numpy','opencv-python','opencv-python-headless','openpyxl'):
            try:
                overall['versions'][package]=version(package)
            except PackageNotFoundError:
                overall['versions'][package]=None
        overall['module_sha256']={x:sha256(STAGE1/x) for x in ('video_processor.py','object_detector.py','object_tracker.py','action_recognizer.py','shot_detector.py')}
        overall['detector_weights_sha256']={x:sha256(ROOT/'tracker_pipeline'/'models'/x) for x in ('yolo11m.pt','basketball_yolov8.pt')}
        if not args.smoke_test:
            annotations=args.annotations or ROOT/'data/annotations'/f'{source.name}_log.xlsx'
            if not annotations.is_file(): parser.error(f'Annotations not found: {annotations}')
            # Use full original annotation timeline; check again for every case.
            # Infinity here validates label syntax and ordering without assuming
            # duration metadata is reliable before decoding.
            gt=load_annotations(annotations,float('inf'))
            overall.update(annotations=str(annotations),annotations_sha256=sha256(annotations),ground_truth=gt)
    save_reports(out,overall)
    print('Output:',out,flush=True)
    baseline=None
    baseline_times=None
    with tempfile.TemporaryDirectory(prefix='shot_tracker_adaptation_') as td:
        tempdir=Path(td)
        base_source=source
        if args.smoke_test:
            base_source=tempdir/'smoke_source.mp4'
            overall['smoke_source_conversion']=encode(source,base_source,'null',None,limit=5)
        for name in cases:
            print(f'\n=== {name}: {CASES[name][2]} ===',flush=True)
            folder=out/name; folder.mkdir()
            r={}
            path=None
            try:
                path,info=prepare_case(name,base_source,tempdir)
                r.update(info)
                write_json(folder/'input.json',info)
                if args.prepare_only:
                    r['status']='prepared'
                    print(f"Prepared {info['stream']['width']}x{info['stream']['height']}",flush=True)
                else:
                    r.update(run_case(path,folder,device,gt,modules))
                    # Verify the actual decoded timeline; stream-level average FPS
                    # can be misleading for VFR and the final packet duration.
                    with (folder/'tracked_detections.json').open(encoding='utf-8') as f:
                        actual_times=np.array([x['timestamp'] for x in json.load(f)['frames']])
                    if name=='original':
                        baseline_times=actual_times
                    else:
                        r['temporal_validation']=validate_variant_timing(name,actual_times,baseline_times)
                    r['status']='completed'
                    if name=='original': baseline=r
                    elif baseline is not None: r['comparison_to_original']=comparison_to_baseline(r,baseline)
                    if 'evaluation' in r:
                        e=r['evaluation']['strict']; print('Strict TP/FP/FN:',e['tp'],e['fp'],e['fn'],flush=True)
                    print('Candidates:',r['shot_summary']['candidates'],flush=True)
            except Exception as exc:
                r.update(status='failed',error=f'{type(exc).__name__}: {exc}')
                (folder/'error.log').write_text(traceback.format_exc(),encoding='utf-8')
                print(r['error'],file=sys.stderr,flush=True)
            finally:
                # Never delete original footage or the smoke baseline.
                if path is not None and path!=base_source and path.parent==tempdir:
                    path.unlink(missing_ok=True)
            overall['cases'][name]=r
            write_json(folder/'summary.json',r)
            save_reports(out,overall)
            if name=='original' and r['status']=='failed':
                print('Original baseline failed; fix it before comparing variants.',file=sys.stderr)
                break
    failures=[n for n,r in overall['cases'].items() if r['status']=='failed']
    overall['failed_cases']=failures
    overall['unrun_cases']=[n for n in cases if n not in overall['cases']]
    overall['regression_cases']=[n for n,r in overall['cases'].items() if r.get('comparison_to_original') and not r['comparison_to_original']['no_new_misses_or_reduced_coverage_or_more_fp']]
    overall['all_cases_executed']=not(failures or overall['unrun_cases'])
    save_reports(out,overall)
    print('\nSaved:',out,flush=True)
    print('Failed:',failures,'; regression cases:',overall['regression_cases'],flush=True)
    # Metric regressions are benchmark findings, not execution errors.
    return int(not overall['all_cases_executed'])


if __name__=='__main__':
    raise SystemExit(main())
