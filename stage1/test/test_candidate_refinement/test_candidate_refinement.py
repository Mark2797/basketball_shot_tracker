#!/usr/bin/env python3
"""Cache-only candidate refinement experiment. No production changes.
Place in stage1/test/test_candidate_refinement/; uses the existing
input-adaptation evaluator and the current production shot detector.
All thresholds are experimental; annotations are only used for evaluation.
"""
import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent / 'test_input_adaptation'))
import experimental_shot_detector as sd
from test_input_adaptation import evaluate, load_annotations

CASES = ('original','reencoded','720p','480p','15fps','24fps','4by3','vfr')
METHODS = ('baseline','split','split_dedup','strict_filter','relaxed_filter')


def read(p):
    return json.loads(p.read_text())


def write(p, obj):
    p.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def matches(e, geometry, cfg):
    return [g for g in geometry if e['support_start_time']-cfg.association_margin
            <= g['closest_timestamp'] <= e['support_end_time']+cfg.association_margin]


def split_events(grouped, geometry, times, scores, starts, ends, cfg):
    """Partition positive windows using geometry clips; preserve residual runs."""
    parts, expected = [], []
    for e in grouped:
        ix = np.flatnonzero((times >= e['first_positive_time']-1e-9)
                            & (times <= e['last_positive_time']+1e-9)
                            & np.isfinite(scores) & (scores >= cfg.shooting_threshold))
        expected.extend(ix.tolist())
        gs = matches(e, geometry, cfg)
        if len(gs) <= 1:
            parts.append(dict(e, parent_group_id=e['event_id'], forced_anchor=None, window_indices=ix.tolist()))
            continue
        anchors = np.array([g['closest_timestamp'] for g in gs])
        assignments = []
        for i in ix:
            eligible = np.flatnonzero((times[i] >= anchors-cfg.geometry_pre_seconds)
                                      & (times[i] <= anchors+cfg.geometry_post_seconds))
            assignments.append(int(eligible[np.argmin(abs(anchors[eligible]-times[i]))]) if len(eligible) else -1)
        for run in np.split(np.arange(len(ix)), np.flatnonzero(np.diff(assignments)!=0)+1):
            inds = ix[run]; j = assignments[run[0]]; peak = inds[np.argmax(scores[inds])]
            parts.append(dict(e, parent_group_id=e['event_id'], forced_anchor=gs[j]['event_id'] if j>=0 else -1,
                              first_positive_time=float(times[inds[0]]),last_positive_time=float(times[inds[-1]]),
                              peak_time=float(times[peak]),peak_score=float(scores[peak]),
                              support_start_time=float(starts[inds[0]]),support_end_time=float(ends[inds[-1]]),
                              num_windows=len(inds),window_indices=inds.tolist()))
    assert sorted(expected)==sorted(i for p in parts for i in p['window_indices'])
    for i,p in enumerate(parts,1):p['event_id']=i
    return parts


def fuse(parts, geometry, duration, cfg, times, scores, dedup):
    """Keep every geometry anchor and every action partition exactly once."""
    def original_fuse(a,g):
        return sd.fuse_candidates(a,g,duration,cfg.association_margin,cfg.geometry_pre_seconds,
                                  cfg.geometry_post_seconds,cfg.action_padding_seconds)
    out=original_fuse([],geometry)
    by_id={c['geometry_event_id']:c for c in out}; attached={k:[] for k in by_id}; pending=[]; log=[]
    def attach(key,p):
        c=by_id[key]; c['source']='both'; c['action_event_ids'].append(p['event_id'])
        c['action_peak_times'].append(p['peak_time']);c['action_peak_score']=max(p['peak_score'],c['action_peak_score'] or 0.)
        c['clip_start_time']=min(c['clip_start_time'],max(0.,p['support_start_time']-cfg.action_padding_seconds))
        c['clip_end_time']=max(c['clip_end_time'],min(duration,p['support_end_time']+cfg.action_padding_seconds))
        attached[key].append(p)
    for p in parts:
        gs=matches(p,geometry,cfg); forced=p['forced_anchor']
        key=forced if forced is not None else (gs[0]['event_id'] if len(gs)==1 else None)
        if key in by_id:attach(key,p)
        else:pending.append((p,gs))
    for p,gs in pending:
        eligible=[]
        if dedup and p['forced_anchor'] is None and not gs:
            for key,group in attached.items():
                anchor=by_id[key]['closest_timestamp']
                if not anchor-cfg.geometry_pre_seconds<=p['first_positive_time']<=p['last_positive_time']<=anchor+cfg.geometry_post_seconds:continue
                for q in group:
                    left,right=sorted((p,q),key=lambda x:x['first_positive_time'])
                    gap=right['first_positive_time']-left['last_positive_time']
                    between=(times>left['last_positive_time'])&(times<right['first_positive_time'])
                    lo=min(p['support_start_time'],q['support_start_time']);hi=max(p['support_end_time'],q['support_end_time'])
                    near=matches(dict(support_start_time=lo,support_end_time=hi),geometry,cfg)
                    # Allow one additional stride only when already anchored.
                    if (0<=gap<=cfg.max_action_gap_seconds+1e-9 and np.all(np.isfinite(scores[between]))
                        and hi-lo<=cfg.max_merged_support_seconds+.25+1e-9 and len(near)==1 and near[0]['event_id']==key):
                        eligible.append(key);break
        if len(set(eligible))==1:
            attach(eligible[0],p);log.append(dict(partition_id=p['event_id'],geometry_event_id=eligible[0]))
        else:
            c=original_fuse([p],[])[0];c['association_options']=[g['event_id'] for g in gs];out.append(c)
    assert sorted(i for c in out for i in c['action_event_ids'])==sorted(p['event_id'] for p in parts)
    assert sorted(c['geometry_event_id'] for c in out if c['geometry_event_id'] is not None)==sorted(by_id)
    lookup={p['event_id']:p for p in parts}
    out.sort(key=lambda c:c['peak_time'])
    for i,c in enumerate(out,1):
        c['event_id']=i;c['clip_duration']=c['clip_end_time']-c['clip_start_time']
        c['parent_group_ids']=sorted(set(lookup[j]['parent_group_id'] for j in c['action_event_ids']))
        c['original_action_event_ids']=sorted(set(k for j in c['action_event_ids'] for k in lookup[j]['original_action_ids']))
    return out,log


def evidence(c,times,person,hoop):
    """Only count intervals whose endpoints are observed; never bridge gaps."""
    start,end=c['clip_start_time'],c['clip_end_time']
    ix=np.flatnonzero((times>=start)&(times<=end));valid=ix[np.isfinite(person[ix])]
    dt=np.diff(times[ix]); observed=np.isfinite(person[ix[:-1]])&np.isfinite(person[ix[1:]])&(dt<=.15+1e-9)
    near=observed&(person[ix[:-1]]<=.10)&(person[ix[1:]]<=.10)
    far=observed&(person[ix[:-1]]>=.15)&(person[ix[1:]]>=.15)
    def runs(mask):
        ii=np.flatnonzero(mask);return np.split(ii,np.flatnonzero(np.diff(ii)>1)+1)
    transition=False
    for r in runs(far):
        if len(r) and dt[r].sum()>=.20:
            prior=np.flatnonzero(near&(times[ix[:-1]]<times[ix[r[0]]])&(times[ix[:-1]]>=times[ix[r[0]]]-1.0))
            if len(prior) and np.all(observed[prior[-1]:r[0]+1]):transition=True
    return dict(time_coverage=float(dt[observed].sum()/(end-start)),
                longest_observation_gap=float(np.max(np.diff(np.r_[start,times[valid],end]))),
                max_separation=float(np.max(person[valid])) if len(valid) else None,
                near_seconds=float(dt[near].sum()),far_seconds=float(dt[far].sum()),
                longest_near_seconds=max(float(dt[r].sum()) for r in runs(near)),
                longest_far_seconds=max(float(dt[r].sum()) for r in runs(far)),observed_near_to_far=transition,
                hoop_minimum=float(np.nanmin(hoop[ix])) if np.isfinite(hoop[ix]).any() else None)


def filter_candidates(cs,parts,mode,times,person,hoop):
    lookup={p['event_id']:p for p in parts};keep=[];reject=[]
    for c in cs:
        c=dict(c);ev=evidence(c,times,person,hoop);c['refinement_evidence']=ev
        n=sum(lookup[j]['num_windows'] for j in c['action_event_ids'])
        weak=(c['geometry_event_id'] is None and not c['association_options'] and n==1
              and c['action_peak_score'] is not None and c['action_peak_score']<=.70
              and ev['max_separation'] is not None and ev['max_separation']<=.10
              and not c['verification']['shared_geometry_events'])
        strict=weak and ev['time_coverage']>=.90 and ev['longest_observation_gap']<=.15+1e-9
        # Deliberately weaker rule for risk ablation, not a safe rejection rule.
        relaxed=weak and c['verification']['person_geometry']['observation_coverage']>=.60 and ev['longest_observation_gap']<=.55
        (reject if (mode=='strict_filter' and strict) or (mode=='relaxed_filter' and relaxed) else keep).append(c)
    return keep,reject


def metrics(cs,gt,duration):
    e=evaluate(cs,gt,duration)
    return dict(tp=e['strict']['tp'],fp=e['strict']['fp'],fn=e['strict']['fn'],tolerant_tp=e['tolerant']['tp'],
                strict_missed=[g['shot_id'] for g in e['strict']['missed_shots']],
                tolerant_missed=[g['shot_id'] for g in e['tolerant']['missed_shots']],full=e['coverage']['full_coverage'],
                coverage={str(g['shot_id']):g['coverage'] for g in e['coverage']['shots']},
                multi_shot=e['multi_shot_clips'],tiou=e['mean_best_per_shot_tiou'],clip_seconds=sum(c['clip_duration'] for c in cs))


def scenarios(geometry,seeds):
    ids=[g['event_id'] for g in geometry]
    yield 'normal',[],False
    yield 'no_geometry',ids,False
    yield 'no_geometry_no_person',ids,True
    for frac in (.25,.50,.75):
        for seed in range(seeds):
            yield f'random_{frac}_{seed}',np.random.default_rng(seed).choice(ids,size=int(np.ceil(len(ids)*frac)),replace=False).tolist(),False
    for key in ids:
        yield f'targeted_{key}',[key],False
        yield f'joint_targeted_{key}',[key],True


def run_case(folder,annotation,seeds):
    paths=[folder/n for n in ('tracked_detections.json','action_timeline.json','shot_candidates.json')]
    tracked,timeline,reference=map(read,paths);cfg=sd.ShotDetector(**{**reference['configuration'], 'refine_candidates':False, 'evidence_filter':'none'})
    replay=cfg.process_detections(tracked,timeline)
    # Tolerate insignificant cross-platform floating point diagnostic differences.
    keys=('source','geometry_event_id','action_event_ids','original_action_event_ids','peak_time','clip_start_time','clip_end_time')
    assert [{k:c[k] for k in keys} for c in replay['candidates']]==[{k:c[k] for k in keys} for c in reference['candidates']],folder
    geometry=replay['geometry_events'];actions=replay['action_events'];windows=timeline['windows']
    times=np.array([w['center_time'] for w in windows]);starts=np.array([w['start_time'] for w in windows]);ends=np.array([w['end_time'] for w in windows]);scores=np.array([w['MViTv2-S']['shooting_score'] if w['MViTv2-S'] is not None else np.nan for w in windows])
    ids,ft,hoop,person=sd._geometry_arrays(tracked);duration=cfg._duration(tracked);gt=load_annotations(annotation,ft[-1])
    rows=[];normal={};regressions=[]
    for scenario,removed,joint in scenarios(geometry,seeds):
        g=[x for x in geometry if x['event_id'] not in removed];h=hoop.copy();p=person.copy()
        for x in geometry:
            if x['event_id'] in removed:
                h[(ft>=x['first_near_hoop_time'])&(ft<=x['last_near_hoop_time'])]=np.nan
                if joint:p[(ft>=x['closest_timestamp']-cfg.geometry_pre_seconds)&(ft<=x['closest_timestamp']+cfg.geometry_post_seconds)]=np.nan
        if scenario=='no_geometry_no_person':p[:]=np.nan;h[:]=np.nan
        grouped=sd.merge_action_fragments(actions,g,scores,times,cfg.max_action_gap_seconds,cfg.association_margin,cfg.max_merged_support_seconds)
        base=sd.fuse_candidates(grouped,g,duration,cfg.association_margin,cfg.geometry_pre_seconds,cfg.geometry_post_seconds,cfg.action_padding_seconds)
        parts=split_events(grouped,g,times,scores,starts,ends,cfg)
        def verify(cs):return [sd._verify(c,g,ids,ft,h,p,cfg.geometry_distance_threshold) for c in cs]
        base=verify(base);sa,la=fuse(parts,g,duration,cfg,times,scores,False);sb,lb=fuse(parts,g,duration,cfg,times,scores,True)
        sa=verify(sa);sb=verify(sb);sc,rc=filter_candidates(sb,parts,'strict_filter',ft,p,h);se,re=filter_candidates(sb,parts,'relaxed_filter',ft,p,h)
        baseline=metrics(base,gt,duration)
        for method,cs,rejected in zip(METHODS,[base,sa,sb,sc,se],[[],[],[],rc,re]):
            m=metrics(cs,gt,duration)
            m.update(method=method,scenario=scenario,removed_geometry=removed,rejected=len(rejected),
                     new_strict_missed=sorted(set(m['strict_missed'])-set(baseline['strict_missed'])),
                     new_tolerant_missed=sorted(set(m['tolerant_missed'])-set(baseline['tolerant_missed'])),
                     coverage_regression=[int(k) for k,v in m['coverage'].items() if v<baseline['coverage'][k]-1e-9],fp_delta=m['fp']-baseline['fp'])
            rows.append(m)
            if scenario=='normal':normal[method]=dict(metrics=m,candidates=cs,rejected=rejected,partitions=parts,dedup=lb if method in METHODS[2:] else la)
            if m['new_strict_missed'] or m['new_tolerant_missed'] or m['coverage_regression']:regressions.append(m)
    return dict(case=folder.name,source_sha256={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in paths},ground_truth=gt,normal=normal,trials=rows,regressions=regressions)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--input-run',type=Path);ap.add_argument('--annotations',type=Path,default=ROOT/'data/annotations/session_01.mp4_log.xlsx');ap.add_argument('--output',type=Path);ap.add_argument('--seeds',type=int,default=20);args=ap.parse_args()
    if args.seeds<1:ap.error('--seeds must be positive')
    source=args.input_run
    if source is None:
        parent=HERE.parent/'test_input_adaptation/outputs/session_01';valid=sorted(p for p in parent.glob('*') if all((p/v/'shot_candidates.json').exists() for v in CASES))
        if not valid:ap.error('No complete input-adaptation run; specify --input-run')
        source=valid[-1]
    output=args.output or HERE/'outputs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');output.mkdir(parents=True,exist_ok=False)
    cases=[]
    for v in CASES:
        print('Evaluating',v,flush=True);r=run_case(source/v,args.annotations,args.seeds);cases.append(r);write(output/f'{v}.json',r)
    rows=[]
    for method in METHODS:
        normal=[c['normal'][method]['metrics'] for c in cases];trials=[r for c in cases for r in c['trials'] if r['method']==method]
        rows.append(dict(method=method,normal_tp=sum(r['tp'] for r in normal),normal_fp=sum(r['fp'] for r in normal),normal_fn=sum(r['fn'] for r in normal),normal_full=sum(r['full'] for r in normal),normal_multi_shot=sum(r['multi_shot'] for r in normal),scenarios=len(trials),strict_regression_cases=sum(bool(r['new_strict_missed']) for r in trials),tolerant_regression_cases=sum(bool(r['new_tolerant_missed']) for r in trials),coverage_regression_cases=sum(bool(r['coverage_regression']) for r in trials),fp_increase_cases=sum(r['fp_delta']>0 for r in trials),worst_tolerant_tp=min(r['tolerant_tp'] for r in trials),rejected_total=sum(r['rejected'] for r in trials)))
    with (output/'comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write(output/'comparison.json',dict(input_run=str(source),seeds=args.seeds,summary=rows,cases={c['case']:{m:c['normal'][m]['metrics'] for m in METHODS} for c in cases}));print(json.dumps(rows,indent=2))


if __name__=='__main__':main()
