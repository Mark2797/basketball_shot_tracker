#!/usr/bin/env python3
"""Phase 4 integration/regression test. Run from the repository root.

Consumes the existing Phase 3 tracking cache. No model tuning or annotation
input is used to generate candidates. Optional annotations evaluate outputs.
A previous full_batch_validation.json can be replayed or compared with fresh
inference. Replaying cached scores is not an inference test.
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, time as datetime_time, timedelta
from pathlib import Path

import numpy as np

TEST_DIR = Path(__file__).resolve().parent
ROOT = TEST_DIR.parents[2]
sys.path.insert(0, str(ROOT))
from stage1.action_recognizer import ActionRecognizer, create_windows, load_cache, save_cache
from stage1.shot_detector import ShotDetector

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


def compare_reference(timeline, result, reference):
    """Check threshold decisions and complete candidate provenance, not just counts."""
    actual = np.asarray([w['MViTv2-S']['shooting_score'] if w['MViTv2-S'] is not None else np.nan for w in timeline['windows']])
    expected = np.asarray(reference['scores'], dtype=float)
    if actual.shape != expected.shape:
        raise ValueError('Reference score count mismatch')
    differences = np.abs(actual-expected)
    parity = bool(np.allclose(actual, expected, atol=1e-4, rtol=1e-4))
    flips = int(np.count_nonzero((actual >= .67) != (expected >= .67)))
    candidates = result['candidates']
    ref = reference['normal']['candidates']
    ignore = {'verification', 'action_peak_score'}
    # All other fields must be identical, including raw and grouped action IDs.
    structural_match = [{k:v for k,v in c.items() if k not in ignore} for c in candidates] == [{k:v for k,v in c.items() if k not in ignore} for c in ref]
    peak_match = len(candidates)==len(ref) and all(
        a['action_peak_score'] is None and b['action_peak_score'] is None or
        a['action_peak_score'] is not None and b['action_peak_score'] is not None and
        np.isclose(a['action_peak_score'], b['action_peak_score'], atol=1e-4, rtol=1e-4)
        for a,b in zip(candidates,ref))
    return dict(score_parity=parity, max_score_difference=float(differences.max()) if np.isfinite(differences).all() else None,
                threshold_flips=flips, candidate_structure_match=structural_match,
                candidate_peak_score_match=bool(peak_match), passed=bool(parity and not flips and structural_match and peak_match))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', required=True, help='Filename in data/raw, or absolute path')
    parser.add_argument('--tracking', required=True, type=Path, help='Existing full-video tracked_detections.json')
    parser.add_argument('--device', default=None, help='mps, cuda, cpu; default auto')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--selective', action='store_true', help='Opt in; default exhaustive')
    parser.add_argument('--action-cache', type=Path, help='Reuse a previously generated module action_timeline.json')
    parser.add_argument('--reference', type=Path, help='Optional prior full_batch_validation.json for regression')
    parser.add_argument('--replay-reference', action='store_true', help='Use reference scores instead of model inference')
    parser.add_argument('--annotations', type=Path, help='Optional Excel ground truth; never used in detection')
    args = parser.parse_args()
    if args.replay_reference and not args.reference:
        parser.error('--replay-reference requires --reference')
    if args.replay_reference and args.action_cache:
        parser.error('Choose only one source of cached scores')
    if args.selective and (args.reference or args.action_cache):
        parser.error('Use fresh exhaustive inference for reference comparison; selective replay is not supported here')
    tracked = load_cache(args.tracking)
    if tracked['metadata']['source_video'] != Path(args.video).name:
        raise ValueError('Tracking source video mismatch')
    windows = create_windows(tracked)
    detector = ShotDetector(selective_inference=args.selective)
    reference = load_cache(args.reference) if args.reference else None
    if reference:
        digest = hashlib.sha256(args.tracking.read_bytes()).hexdigest()
        if reference['provenance']['tracking_sha256'] != digest:
            raise ValueError('Reference was generated using a different tracking cache')
        if reference['threshold'] != .67 or reference['provenance']['mode'] != 'full-rect-160x288':
            raise ValueError('Reference configuration mismatch')
    out = TEST_DIR/'outputs'/Path(args.video).stem/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    if args.replay_reference:
        scores = reference['scores']
        if len(scores) != len(windows):
            raise ValueError('Reference score count mismatch')
        timeline = dict(metadata=tracked['metadata'], configuration=dict(model='MViTv2-S', input_mode='full-rect-160x288', replay=True),
                        windows=[{**w, 'status':'available', 'MViTv2-S':{'shooting_score':s}} for w,s in zip(windows,scores)])
        mode = 'reference_replay'
    elif args.action_cache:
        timeline = load_cache(args.action_cache)
        mode = 'action_cache'
    else:
        from stage1.video_processor import VideoProcessor
        video = VideoProcessor(ROOT/'data/raw'/args.video)
        recognizer = ActionRecognizer(device=args.device, batch_size=args.batch_size)
        timeline = recognizer.process_video(video, tracked, skip_window_ids=detector.skip_window_ids(tracked))
        mode = 'fresh_inference'
    result = detector.process_detections(tracked, timeline)
    save_cache(timeline, out/'action_timeline.json')
    save_cache(result, out/'shot_candidates.json')
    report = dict(mode=mode, tracking=str(args.tracking.resolve()), summary=result['summary'])
    if reference:
        report['regression'] = compare_reference(timeline,result,reference)
    if args.annotations:
        duration = detector._duration(tracked)
        gt = load_annotations(args.annotations,duration)
        candidates = result['candidates']
        expanded = [{**g,'start_time':max(0.,g['start_time']-.5),'end_time':min(duration,g['end_time']+.5)} for g in gt]
        report['strict'] = evaluate_events(candidates,gt)
        report['tolerant'] = evaluate_events(candidates,expanded)
        report['coverage'] = evaluate_clip_coverage(candidates,gt)
    save_cache(report,out/'summary.json')
    print(json.dumps(result['summary'],indent=2))
    if reference:
        print('Reference regression:',report['regression'])
    if args.annotations:
        print('Strict TP/FP/FN:',*[report['strict'][k] for k in ('tp','fp','fn')])
        print('Full coverage:',report['coverage']['full_coverage'],'/',len(gt))
    print('Saved:',out)
    return 1 if reference and not report['regression']['passed'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
