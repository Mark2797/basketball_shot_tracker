#!/usr/bin/env python3
"""Phase 5B regression and real-video integration test (development only).

Default: cached regression over the original 658 scenarios, then fresh
full-clip pose inference and exact PNG verification. --cache-only skips live
inference and image export. Requires the existing four BIC experiment scripts
only for testing, not for the production estimator.
"""
import argparse
import csv
from datetime import datetime
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from stage1 import shot_frame_estimator as prod
import test_shot_keyframe_models as base
import test_bic_generalization as gen


def regression(data, poses):
    """Compare complete predictions and fit diagnostics to frozen Hard–Hard."""
    cal = base.calibrate(data)
    if abs(cal['anchor_to_release']-prod.ANCHOR_TO_RELEASE_FALLBACK)>1e-10:
        raise AssertionError('Frozen fallback calibration changed')
    rows = []
    predictions = {}
    for shot in data['shots']:
        sid = shot['info']['shot_id']
        label = data['labels'][sid]
        for family, scenario, seed, s, p, override in gen.scenarios(shot, poses[sid], label, data['metadata']):
            expected, expected_diag = gen.estimate(s, p, data['metadata'], cal, override)
            # Only synthetic weak/standing signals need injection; production
            # always computes its own features from actual observations.
            if override is None:
                actual, diag = prod.estimate_frames(s, p, data['metadata'])
            else:
                with patch.object(prod, 'foot_signals', return_value=override):
                    actual, diag = prod.estimate_frames(s, p, data['metadata'])
            if actual != expected['hard_hard'] or diag != expected_diag['hard_hard']:
                raise AssertionError(f'Hard–Hard parity failure: shot {sid}, {family}, {scenario}, {seed}')
            for k in ('release','keyframe'):
                assert actual[k] == prod.frame_ref(s['records'][actual[k]['clip_frame_id']])
            assert actual['keyframe']['clip_frame_id'] <= actual['release']['clip_frame_id']
            if actual['ground_contact_point'] is not None:
                assert all(0 <= x < bound for x,bound in zip(actual['ground_contact_point'], (data['metadata']['width'],data['metadata']['height'])))
            rows.append(gen.row_for(sid, family, scenario, seed, 'hard_hard', actual, diag, label))
            if family == 'normal':
                predictions[sid] = actual
    return rows, predictions


def verify_images(shots, output, result):
    """Independently decode actual clip and compare PNG pixel arrays exactly."""
    import av
    import cv2
    by_id = {s['info']['shot_id']:s for s in shots}
    assert len(result['shots']) == len(by_id)
    assert {r['shot_id'] for r in result['shots']} == set(by_id)
    checked = 0
    for r in result['shots']:
        s = by_id[r['shot_id']]
        targets = [('release', 'release_frame_path'), ('keyframe', 'shot_frame_path')]
        wanted = {}
        for ref, path in targets:
            ix = r[ref]['clip_frame_id']
            assert r[ref] == prod.frame_ref(s['records'][ix])
            image = cv2.imread(str(output/r[path]), cv2.IMREAD_COLOR)
            assert image is not None
            wanted.setdefault(ix, []).append(image)
        assert base.read(output/r['keyframes_path']) == r
        with av.open(str(s['clip'])) as container:
            for i,f in enumerate(container.decode(video=0)):
                if i in wanted:
                    decoded = f.to_ndarray(format='bgr24')
                    for image in wanted.pop(i):
                        assert np.array_equal(image, decoded), f'PNG differs: shot {r["shot_id"]}, frame {i}'
                        checked += 1
        assert not wanted
    return checked


def write_csv(path, rows):
    if rows:
        with path.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--development-run', type=Path, required=True)
    p.add_argument('--development-cache', type=Path, required=True)
    p.add_argument('--pose-cache', type=Path, required=True)
    p.add_argument('--annotation', type=Path)
    p.add_argument('--model-dir', type=Path, default=ROOT/'tracker_pipeline'/'models')
    p.add_argument('--device', default=None)
    p.add_argument('--cache-only', action='store_true')
    p.add_argument('--output-dir', type=Path)
    args=p.parse_args()
    extraction=args.development_run
    cache=args.development_cache
    data=base.load_inputs(extraction,cache,args.annotation)
    if data['metadata']['source_video'] != 'session_01.mp4':
        raise ValueError('Development regression is restricted to session_01.mp4')
    poses=base.load_pose_cache(args.pose_cache,data)
    tracked,candidates,actions=[base.read(cache/name) for name in ('tracked_detections.json','shot_candidates.json','action_timeline.json')]
    meta,shots,provenance=prod.load_session(extraction,tracked,candidates,actions)
    assert meta==data['metadata'] and provenance==data['provenance'] and shots==data['shots']
    output=args.output_dir or Path(__file__).resolve().parent/'outputs'/'shot_frame_estimator'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    rows, cached=regression(data,poses)
    write_csv(output/'regression_per_shot.csv',rows)
    base.write(output/'regression_summary.json',gen.summary(rows))
    base.write(output/'cached_predictions.json',cached)
    report=dict(metadata=meta,provenance=provenance,regression_cases=len(rows),regression_passed=len(rows),
                cached_seconds=perf_counter()-start,live_status='skipped' if args.cache_only else 'not_completed')
    base.write(output/'test_report.json',report)
    print(f'Hard–Hard regression: {len(rows)}/{len(rows)} exact predictions and diagnostics',flush=True)
    if not args.cache_only:
        estimator=prod.ShotFrameEstimator(args.model_dir,args.device)
        live=estimator.process_session(extraction,tracked,candidates,actions,output/'keyframes')
        checked=verify_images(shots,output/'keyframes',live)
        live_rows=[]
        for r in live['shots']:
            sid=r['shot_id']; prior=cached[sid]
            live_rows.append(dict(shot_id=sid,method='fresh_hard_hard',**base.error(r,data['labels'][sid]),
                release_matches_cached=r['release']==prior['release'],keyframe_matches_cached=r['keyframe']==prior['keyframe'],
                ground_matches_cached=r['ground_contact_point']==prior['ground_contact_point'],
                localization_status=r['localization_status']))
        write_csv(output/'live_per_shot.csv',live_rows)
        report.update(live_status='passed',verified_pngs=checked,live_summary=base.summarize(live_rows),
                      live_release_agreement=sum(r['release_matches_cached'] for r in live_rows),
                      live_keyframe_agreement=sum(r['keyframe_matches_cached'] for r in live_rows),
                      live_ground_agreement=sum(r['ground_matches_cached'] for r in live_rows))
        print(f'PNG pixel verification: {checked}/{2*len(shots)}',flush=True)
    base.write(output/'test_report.json',report)
    print(f'Output: {output}',flush=True)


if __name__=='__main__':
    main()
