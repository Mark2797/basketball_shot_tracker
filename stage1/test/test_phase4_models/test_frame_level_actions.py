#!/usr/bin/env python3
"""Cache-only native frame-level shooting detection benchmark.

Place beside test_action_models.py. Uses the original benchmark run and
its exact tracking/annotation caches. No video, model loading or inference.
"""
import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
import test_action_models as bench

MODELS = ('ncku-v1', 'ncku-v2', 'nbaction')
GAPS = (0.25, 0.50, 0.75)
MAX_EVENT_SPAN = 3.0
# Actual detection times, not 2-second max-pooled windows. Context is
# intentionally asymmetric because shooting poses often precede hoop arrival.
PRE_CONTEXT = 1.0
POST_CONTEXT = 2.0


def prepare_run(args):
    """Resolve input paths and reject mismatched source caches."""
    args.root = args.root.resolve()
    if Path(args.video).name != args.video:
        raise ValueError('--video must be a filename')
    args.timeline = args.timeline or (args.root / 'stage1/outputs/action_recognition' / Path(args.video).stem / 'action_timeline.json')
    args.annotations = args.annotations or (args.root / 'data/annotations' / f'{args.video}_log.xlsx')
    bench.prepare(args)
    if args.run_dir is None:
        parent = Path(__file__).resolve().parent / 'outputs' / Path(args.video).stem
        runs = sorted(p for p in parent.glob('*') if (p/'comparison.json').is_file() and (p/'score_timelines.json').is_file() and all((p/f'{m}_inference.json').is_file() for m in MODELS))
        if not runs:
            raise FileNotFoundError('No complete original benchmark run; specify --run-dir')
        args.run_dir = runs[-1]
    args.run_dir = args.run_dir.resolve()
    report = bench.read_json(args.run_dir/'comparison.json')
    timeline = bench.read_json(args.run_dir/'score_timelines.json')
    if report['metadata'] != bench.metadata or timeline['windows'] != bench.windows:
        raise ValueError('Benchmark metadata or sampled windows mismatch')
    if report['ground_truth'] != bench.ground_truth or report['geometry_events'] != bench.geometry_events:
        raise ValueError('Benchmark annotations or geometry mismatch')
    for key in ('timeline', 'tracking', 'annotations'):
        if bench.sha256(getattr(args, key)) != report['provenance'][key+'_sha256']:
            raise ValueError(f'Original benchmark {key} SHA-256 mismatch')
    print('Using original benchmark:', args.run_dir, flush=True)
    return report, timeline


def read_frames(path, name, timeline):
    """Check raw frame IDs, timestamps, and reproduce saved window pooling."""
    payload = bench.read_json(path)
    if payload['model'] != name:
        raise ValueError('Wrong model cache')
    records = payload['frames']
    ids = np.array([r['frame_id'] for r in records], dtype=int)
    ts = np.array([r['timestamp'] for r in records], dtype=float)
    scores = np.array([r['shooting_score'] for r in records], dtype=float)
    expected_ids = sorted({i for w in bench.windows for i in w['frame_ids']})
    if ids.tolist() != expected_ids or len(ids) != payload['num_inferred_frames']:
        raise ValueError('Unexpected sampled frame IDs')
    if not np.allclose(ts, bench.frame_times[ids], atol=1e-6, rtol=0):
        raise ValueError('Frame timestamps differ from tracking cache')
    if not np.all(np.isfinite(scores) & (scores >= 0) & (scores <= 1)):
        raise ValueError('Invalid shooting scores')
    by_id = dict(zip(ids, scores))
    pooled = [max(by_id[i] for i in w['frame_ids']) for w in bench.windows]
    if not np.allclose(pooled, timeline['scores'][name], atol=1e-7, rtol=0):
        raise ValueError('Raw scores do not reproduce original max-pooling')
    return ids, ts, scores


def native_events(ids, ts, scores, threshold, max_gap):
    """Group positive sampled frames by elapsed time; preserve each positive.

    There is no interpolation, person restriction or hoop-based rejection.
    A maximum span prevents an arbitrarily long chain of positive detections.
    Peak time is the actual highest-confidence frame timestamp.
    """
    positive = np.flatnonzero(scores >= threshold)
    groups = []
    for i in positive:
        if not groups or ts[i]-ts[groups[-1][-1]] > max_gap+1e-9 or ts[i]-ts[groups[-1][0]] > MAX_EVENT_SPAN+1e-9:
            groups.append([int(i)])
        else:
            groups[-1].append(int(i))
    events = []
    for j, group in enumerate(groups, 1):
        peak = group[int(np.argmax(scores[group]))]
        first, last = float(ts[group[0]]), float(ts[group[-1]])
        events.append(dict(event_id=j, first_positive_time=first, last_positive_time=last,
                           peak_time=float(ts[peak]), peak_score=float(scores[peak]),
                           peak_frame_id=int(ids[peak]), positive_frame_ids=ids[group].tolist(),
                           num_windows=len(group),
                           support_start_time=max(0., first-PRE_CONTEXT),
                           support_end_time=min(bench.last_timestamp,last+POST_CONTEXT)))
    assert [i for e in events for i in e['positive_frame_ids']] == ids[positive].tolist()
    return events


def evaluate(actions, geometry, details=False):
    """Keep the existing fusion and event/clip evaluation protocol."""
    candidates = bench.fuse_candidates(actions, geometry, bench.last_timestamp,
        association_margin=bench.ASSOCIATION_MARGIN, geometry_pre=bench.GEOMETRY_PRE_SECONDS,
        geometry_post=bench.GEOMETRY_POST_SECONDS, action_padding=bench.ACTION_PADDING_SECONDS)
    strict = bench.evaluate_with_tolerance(candidates, bench.ground_truth, 0.0)
    tolerant = bench.evaluate_with_tolerance(candidates, bench.ground_truth, 0.5)
    cov = bench.evaluate_clip_coverage(candidates, bench.ground_truth)
    best_ious = []
    for shot in bench.ground_truth:
        vals=[]
        for e in candidates:
            a,b=shot['start_time'],shot['end_time']; c,d=e['clip_start_time'],e['clip_end_time']
            overlap=max(0.,min(b,d)-max(a,c))
            vals.append(overlap/(max(b,d)-min(a,c)))
        best_ious.append(max(vals,default=0.))
    multi = [e['event_id'] for e in candidates if sum(min(e['clip_end_time'],s['end_time'])>max(e['clip_start_time'],s['start_time']) for s in bench.ground_truth)>1]
    result=dict(candidate_count=len(candidates),strict_recall=strict['recall'],tolerant_recall=tolerant['recall'],
                tp=tolerant['tp'],fp=tolerant['fp'],fn=tolerant['fn'],precision=tolerant['precision'],f1=tolerant['f1'],f2=tolerant['f2'],
                full_coverage=cov['full_coverage'],mean_coverage=cov['mean_coverage'],missing=cov['missing'],
                missed_shot_ids=[s['shot_id'] for s in tolerant['missed_shots']],
                total_clip_seconds=sum(e['clip_duration'] for e in candidates),
                mean_best_per_shot_tiou=float(np.mean(best_ious)),multi_shot_overlap_count=len(multi))
    if details:
        result.update(candidates=candidates, strict_evaluation=strict,tolerant_evaluation=tolerant,clip_coverage=cov,multi_shot_candidate_ids=multi)
    return result


def selection_key(r):
    # Identical ordering to the original benchmark, evaluated without geometry.
    return (r['tolerant_recall'], r['full_coverage'],r['precision'],r['mean_coverage'],-r['total_clip_seconds'])


def compare(ids, ts, scores, geometries):
    sweep=[]
    for gap in GAPS:
        for threshold in bench.MODEL_THRESHOLDS:
            actions=native_events(ids,ts,scores,float(threshold),gap)
            sweep.append(dict(threshold=float(threshold),max_gap_seconds=gap,**evaluate(actions,[])))
    selected=max(sweep,key=selection_key)
    actions=native_events(ids,ts,scores,selected['threshold'],selected['max_gap_seconds'])
    def trials(items):
        rows=[dict(case=key,**evaluate(actions,geometry)) for key,geometry in items]
        return dict(worst_strict_recall=min(r['strict_recall'] for r in rows),
                    worst_tolerant_recall=min(r['tolerant_recall'] for r in rows),
                    worst_full_coverage=min(r['full_coverage'] for r in rows),
                    max_missing_clips=max(r['missing'] for r in rows),trials=rows)
    return dict(selected_threshold=selected['threshold'],selected_gap_seconds=selected['max_gap_seconds'],
                action_only=evaluate(actions,[],True),hybrid=evaluate(actions,bench.geometry_events,True),
                geometry_loss_75_percent=trials(geometries['random']),targeted_failure=trials(geometries['targeted']),
                native_events=actions,threshold_sweep=sweep)


def row(name,result):
    a,h=result['action_only'],result['hybrid']
    return dict(model=name,threshold=result['selected_threshold'],gap=result.get('selected_gap_seconds'),
        action_count=a['candidate_count'],action_strict=a['strict_recall'],action_recall=a['tolerant_recall'],action_full=a['full_coverage'],
        hybrid_count=h['candidate_count'],hybrid_fp=h['fp'],hybrid_recall=h['tolerant_recall'],hybrid_strict=h['strict_recall'],
        hybrid_full=h['full_coverage'],hybrid_tiou=h['mean_best_per_shot_tiou'],hybrid_seconds=h['total_clip_seconds'],
        multi_shot_overlap_count=h.get('multi_shot_overlap_count'),
        random_worst_recall=result['geometry_loss_75_percent']['worst_tolerant_recall'],
        random_worst_full=result['geometry_loss_75_percent']['worst_full_coverage'],
        targeted_worst_recall=result['targeted_failure']['worst_tolerant_recall'],
        targeted_worst_full=result['targeted_failure']['worst_full_coverage'])


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[3]);p.add_argument('--video',default='session_01.mp4')
    for name in ('run-dir','timeline','tracking','annotations','output-dir'):p.add_argument('--'+name,type=Path)
    return p


def main():
    args=cli().parse_args(); original,timeline=prepare_run(args)
    out=args.output_dir or Path(__file__).resolve().parent/'frame_level_outputs'/Path(args.video).stem/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    geometry_cases={'random':[], 'targeted':[]}
    for seed in bench.RANDOM_SEEDS:
        geometry_cases['random'].append((seed,bench.generate_geometry_events_from_distances(bench.randomly_remove_observations(bench.original_distances,.75,seed))))
    for shot in bench.ground_truth:
        d=bench.original_distances.copy();d[(bench.frame_times>=shot['start_time'])&(bench.frame_times<=shot['end_time'])]=np.nan
        geometry_cases['targeted'].append((shot['shot_id'],bench.generate_geometry_events_from_distances(d)))
    results={n:original['models'][n] for n in ('Geometry-only','mvit-v2-s',*MODELS)}
    # Same multi-shot diagnostic for cached baselines.
    for r in results.values():
        for key in ('action_only','hybrid'):
            r[key]['multi_shot_overlap_count']=sum(sum(min(e['clip_end_time'],s['end_time'])>max(e['clip_start_time'],s['start_time']) for s in bench.ground_truth)>1 for e in r[key]['candidates'])
    frames={}
    for name in MODELS:
        ids,ts,scores=read_frames(args.run_dir/f'{name}_inference.json',name,timeline)
        frames[name]=(ts,scores)
        results[name+' [native]']=compare(ids,ts,scores,geometry_cases)
        print(name, row(name+' [native]',results[name+' [native]']),flush=True)
    bench.save_json(out/'comparison.json',dict(metadata=bench.metadata,source_run=str(args.run_dir),provenance=original['provenance'],
        configuration=dict(scope='development_only',sampled_frames_only=True,gaps=GAPS,max_event_span=MAX_EVENT_SPAN,pre_context=PRE_CONTEXT,post_context=POST_CONTEXT,additional_fusion_padding=bench.ACTION_PADDING_SECONDS,thresholds=bench.MODEL_THRESHOLDS.tolist()),models=results))
    rows=[row(n,r) for n,r in results.items()]
    with (out/'comparison.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(len(results),1,figsize=(18,2.8*len(results)),sharex=True,constrained_layout=True)
    for ax,(name,r) in zip(axes,results.items()):
        for s in bench.ground_truth:ax.axvspan(s['start_time'],s['end_time'],color='tab:green',alpha=.12)
        for i,e in enumerate(r['hybrid']['candidates']):
            ax.barh(i,e['clip_duration'],left=e['clip_start_time'],color={'both':'tab:green','geometry_only':'tab:purple','action_only':'tab:orange'}[e['source']]);ax.scatter(e['peak_time'],i,c='black',s=8)
        ax.set_title(f"{name} | {r['hybrid']['candidate_count']} candidates");ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
    axes[-1].set(xlabel='Time (seconds)',xlim=(0,bench.last_timestamp));fig.savefig(out/'candidate_comparison.png',dpi=120);plt.close(fig)
    fig,axes=plt.subplots(len(MODELS),1,figsize=(18,8),sharex=True,constrained_layout=True)
    for ax,(name,(ts,scores)) in zip(axes,frames.items()):
        for s in bench.ground_truth:ax.axvspan(s['start_time'],s['end_time'],color='tab:green',alpha=.12)
        ax.scatter(ts,scores,s=5);ax.axhline(results[name+' [native]']['selected_threshold'],ls='--',color='tab:orange');ax.set(title=name,ylabel='Confidence',ylim=(-.02,1.02))
    axes[-1].set(xlabel='Time (seconds)',xlim=(0,bench.last_timestamp));fig.savefig(out/'native_scores.png',dpi=120);plt.close(fig)
    print('Saved:',out)


if __name__=='__main__':main()
