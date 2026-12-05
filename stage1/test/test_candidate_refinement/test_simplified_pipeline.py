#!/usr/bin/env python3
"""Verify the single-path production detector against the archived default.

Replay real caches and mask geometry/person evidence without rerunning models.
The archived module is used only in this test, never by production.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from stage1 import shot_detector as current
import experimental_shot_detector as previous
from test_candidate_refinement import CASES, scenarios, metrics, load_annotations


def read(path):
    return json.loads(path.read_text())


def structural(records):
    return [{k: v for k, v in r.items() if k not in ('verification', 'refinement_evidence')} for r in records]


def check_outputs(new, old):
    assert structural(new) == structural(old), 'Candidate structures changed'
    for c, ref in zip(new, old):
        v, ev = c['verification'], ref['refinement_evidence']
        for key, original in (('time_coverage', 'time_coverage'), ('longest_observation_gap', 'longest_observation_gap'),
                              ('max_separation', 'max_separation'), ('longest_separation_seconds', 'longest_far_seconds'),
                              ('observed_near_to_far', 'observed_near_to_far'), ('minimum_hoop_distance', 'hoop_minimum')):
            assert v[key] == ev[original], (key, v[key], ev[original])
        assert v['status'] == ('supported' if c['geometry_event_id'] is not None or ev['longest_far_seconds'] >= .20 else 'uncertain')
    json.dumps(new, allow_nan=False)


def run_case(folder, annotation, seeds, fresh=False):
    tracked = read(folder/'tracked_detections.json')
    timeline = read(folder/'action_timeline.json')
    reference = read(folder/'shot_candidates.json')
    new, old = current.ShotDetector(), previous.ShotDetector()
    actual, prior = new.process_detections(tracked, timeline), old.process_detections(tracked, timeline)
    check_outputs(actual['candidates'], prior['candidates'])
    if fresh:
        check_outputs(actual['candidates'], reference['candidates'])
    assert actual['action_partitions'] == prior['action_partitions']
    assert actual['deduplication'] == prior['deduplication']
    ids, ft, hoop, person = current._geometry_arrays(tracked)
    geometry, actions = actual['geometry_events'], actual['action_events']
    times, starts, ends = (np.asarray([w[k] for w in timeline['windows']]) for k in ('center_time', 'start_time', 'end_time'))
    scores = np.asarray([w['MViTv2-S']['shooting_score'] if w['MViTv2-S'] else np.nan for w in timeline['windows']])
    duration = new._duration(tracked)
    gt = load_annotations(annotation, ft[-1])
    trials = []
    for scenario, removed, joint in scenarios(geometry, seeds):
        if fresh and scenario != 'normal':
            continue
        g = [x for x in geometry if x['event_id'] not in removed]
        h, p = hoop.copy(), person.copy()
        for x in geometry:
            if x['event_id'] in removed:
                h[(ft >= x['first_near_hoop_time']) & (ft <= x['last_near_hoop_time'])] = np.nan
                if joint:
                    p[(ft >= x['closest_timestamp'] - new.geometry_pre_seconds) & (ft <= x['closest_timestamp'] + new.geometry_post_seconds)] = np.nan
        if scenario == 'no_geometry_no_person':
            h[:], p[:] = np.nan, np.nan
        grouped = current.merge_action_fragments(actions, g, scores, times, new.max_action_gap_seconds, new.association_margin, new.max_merged_support_seconds)
        args = (grouped, actions, g, duration, times, scores, starts, ends, ids, ft, h, p)
        c, parts, dedup = new.refine_events(*args)
        ref, ref_parts, ref_dedup, rejected = old.refine_events(*args)
        assert not rejected
        check_outputs(c, ref)
        assert parts == ref_parts and dedup == ref_dedup
        assert sorted(i for q in parts for i in q['window_indices']) == np.flatnonzero(np.isfinite(scores) & (scores >= new.shooting_threshold)).tolist()
        result = metrics(c, gt, duration)
        assert result == metrics(ref, gt, duration)
        trials.append(dict(scenario=scenario, **result))
    return dict(case=folder.name, normal=metrics(actual['candidates'], gt, duration), scenarios=len(trials), trials=trials)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-run', type=Path)
    p.add_argument('--fresh-run', type=Path, help='Optional original-only rerun folder')
    p.add_argument('--annotations', type=Path, default=ROOT/'data/annotations/session_01.mp4_log.xlsx')
    p.add_argument('--output', type=Path)
    p.add_argument('--seeds', type=int, default=20)
    args = p.parse_args()
    parent = HERE.parent/'test_input_adaptation/outputs/session_01'
    complete = sorted(r for r in parent.glob('*') if all((r/v/'shot_candidates.json').is_file() for v in CASES))
    source = args.input_run or (complete[-1] if complete else None)
    if source is None:
        p.error('No complete eight-variant run; specify --input-run')
    results = []
    for case in CASES:
        print('Checking', case, flush=True)
        results.append(run_case(source/case, args.annotations, args.seeds))
    fresh = run_case(args.fresh_run/'original', args.annotations, args.seeds, True) if args.fresh_run else None
    result = dict(passed=True, comparisons=sum(x['scenarios'] for x in results), fresh_original=fresh, cases=results)
    out = args.output or HERE/'outputs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')/'simplification_regression.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False))
    print('PASS:', result['comparisons'], 'scenario comparisons; output:', out)

if __name__ == '__main__':
    main()
