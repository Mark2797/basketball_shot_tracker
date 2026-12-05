#!/usr/bin/env python3
"""Replay the archived refinement implementation against the saved experiment, without inference."""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from test_candidate_refinement import CASES, scenarios, metrics
import experimental_shot_detector as sd

MODES = {'none': 'split_dedup', 'strict': 'strict_filter', 'relaxed': 'relaxed_filter'}


def read(path):
    return json.loads(path.read_text())


def latest(parent, predicate):
    runs = sorted(p for p in parent.glob('*') if p.is_dir() and predicate(p))
    if not runs:
        raise ValueError(f'No complete run in {parent}')
    return runs[-1]


def equal(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and bool(np.isclose(a, b, rtol=0, atol=1e-9))
    return a == b


def require(ok, msg):
    if not ok:
        raise AssertionError(msg)


def compare_candidates(actual, expected):
    if len(actual) != len(expected):
        return False
    for a, e in zip(actual, expected):
        # Keep grouped IDs backwards-compatible, and expose partitions separately.
        for k, v in e.items():
            if k in ('verification', 'parent_group_ids', 'action_event_ids'):
                continue
            if k not in a or not equal(a[k], v):
                return False
        if a['action_event_ids'] != e['parent_group_ids'] or a['action_partition_ids'] != e['action_event_ids']:
            return False
        if not equal(a['verification']['person_geometry'], e['verification']['person_geometry']):
            return False
    return True


def run_case(folder, ref, seeds):
    paths = [folder / n for n in ('tracked_detections.json', 'action_timeline.json', 'shot_candidates.json')]
    require({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths} == ref['source_sha256'], f'{folder.name}: source hashes differ')
    tracked, timeline, old = map(read, paths)
    cfg = dict(old['configuration'])
    detectors = {mode: sd.ShotDetector(**{**cfg, 'refine_candidates': True, 'evidence_filter': mode}) for mode in MODES}
    baseline = sd.ShotDetector(**{**cfg, 'refine_candidates': False, 'evidence_filter': 'none'})
    replay = baseline.process_detections(tracked, timeline)
    require(equal(replay['candidates'], old['candidates']), f'{folder.name}: historical baseline changed')
    geometry, actions = replay['geometry_events'], replay['action_events']
    windows = timeline['windows']
    times, starts, ends = (np.asarray([w[k] for w in windows]) for k in ('center_time', 'start_time', 'end_time'))
    scores = np.array([w['MViTv2-S']['shooting_score'] if w['MViTv2-S'] is not None else np.nan for w in windows])
    ids, ft, hoop, person = sd._geometry_arrays(tracked)
    duration = baseline._duration(tracked)
    gt = ref['ground_truth']
    normal = {}
    for mode, method in MODES.items():
        actual = detectors[mode].process_detections(tracked, timeline)
        expected = ref['normal'][method]
        require(compare_candidates(actual['candidates'], expected['candidates']), f'{folder.name}: {mode} normal candidates')
        require(compare_candidates(actual['rejected_candidates'], expected['rejected']), f'{folder.name}: {mode} normal rejected')
        require(equal([{k:v for k,v in p.items() if k != 'window_ids'} for p in actual['action_partitions']], expected['partitions']), f'{folder.name}: normal partitions')
        require(equal(actual['deduplication'], expected['dedup']), f'{folder.name}: normal dedup')
        normal[mode] = actual
    expected_trials = {(r['scenario'], r['method']): r for r in ref['trials']}
    positive = np.flatnonzero(np.isfinite(scores) & (scores >= baseline.shooting_threshold)).tolist()
    rows = []
    for scenario, removed, joint in scenarios(geometry, seeds):
        g = [x for x in geometry if x['event_id'] not in removed]
        h, p = hoop.copy(), person.copy()
        for x in geometry:
            if x['event_id'] in removed:
                h[(ft >= x['first_near_hoop_time']) & (ft <= x['last_near_hoop_time'])] = np.nan
                if joint:
                    p[(ft >= x['closest_timestamp'] - baseline.geometry_pre_seconds) & (ft <= x['closest_timestamp'] + baseline.geometry_post_seconds)] = np.nan
        if scenario == 'no_geometry_no_person':
            h[:], p[:] = np.nan, np.nan
        grouped = sd.merge_action_fragments(actions, g, scores, times, baseline.max_action_gap_seconds,
                                            baseline.association_margin, baseline.max_merged_support_seconds)
        for mode, method in MODES.items():
            c, parts, dedup, rejected = detectors[mode].refine_events(grouped, actions, g, duration, times, scores,
                                                                      starts, ends, ids, ft, h, p)
            require(sorted(i for part in parts for i in part['window_indices']) == positive, 'Window conservation')
            require(sorted(i for x in c+rejected for i in x['action_partition_ids']) == sorted(part['event_id'] for part in parts), 'Partition conservation')
            require(sorted(x['geometry_event_id'] for x in c+rejected if x['geometry_event_id'] is not None) == sorted(x['event_id'] for x in g), 'Anchor conservation')
            require(all(x['verification']['keep'] for x in c) and all(not x['verification']['keep'] and x['geometry_event_id'] is None for x in rejected), 'Keep/reject flags')
            m = metrics(c, gt, duration)
            expected = expected_trials[(scenario, method)]
            require(equal(m, {k: expected[k] for k in m}), f'{folder.name}: {scenario} {mode} metrics differ')
            require(len(rejected) == expected['rejected'], f'{folder.name}: {scenario} {mode} rejected count')
            rows.append(dict(scenario=scenario, mode=mode, **m, rejected=len(rejected)))
    return dict(case=folder.name, passed=True, normal=normal, trials=rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input-run', type=Path)
    ap.add_argument('--reference-run', type=Path)
    ap.add_argument('--output', type=Path)
    args = ap.parse_args()
    source = args.input_run or latest(HERE.parent / 'test_input_adaptation/outputs/session_01',
                                     lambda p: all((p / v / 'shot_candidates.json').is_file() for v in CASES))
    ref = args.reference_run or latest(HERE / 'outputs', lambda p: all((p / f'{v}.json').is_file() for v in CASES))
    seeds = read(ref / 'comparison.json')['seeds']
    out = args.output or HERE / 'module_regression_outputs' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    reports = []
    for v in CASES:
        print(f'Checking {v}...', flush=True)
        r = run_case(source / v, read(ref / f'{v}.json'), seeds)
        (out / f'{v}.json').write_text(json.dumps(r, indent=2, allow_nan=False) + '\n')
        reports.append(dict(case=v, passed=True, scenario_mode_checks=len(r['trials']),
                            normal={m: {k: val for k,val in next(t for t in r['trials'] if t['scenario']=='normal' and t['mode']==m).items() if k not in ('coverage',)} for m in MODES}))
        print(f'{v}: PASS ({len(r["trials"])} scenario/mode checks)', flush=True)
    report = dict(passed=True, input_run=str(source), reference_run=str(ref),
                  scenario_mode_checks=sum(r['scenario_mode_checks'] for r in reports), cases=reports)
    (out / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(f'PASS: {report["scenario_mode_checks"]} scenario/mode checks; {out}')


if __name__ == '__main__':
    main()
