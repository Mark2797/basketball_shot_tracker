"""Simplified Phase 4 benchmark: 2 spatial scales x 3 temporal settings, plus a geometry-anchor-gap control. No model inference or production mutations.
Run from project root. Requires numpy, openpyxl and the existing stage1 package.
The fourth development session is opt-in. The two final holdouts are never read.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass, asdict, replace
from datetime import datetime, time as clock_time, timedelta
from pathlib import Path
import numpy as np

DEV = ('session_01', 'session_01-2', 'session_02')
OPTIONAL = 'session_02-2'

def require(ok, message):
    if not ok: raise ValueError(message)

def load(path):
    return json.loads(path.read_text(encoding='utf-8'))

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')

def csv_out(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

def allowed(sessions, opt_in):
    require(bool(sessions) and len(set(sessions)) == len(sessions), 'Invalid session list')
    require(set(sessions) <= set(DEV + ((OPTIONAL,) if opt_in else ())),
            'Holdout access blocked; session_02-2 requires explicit --include-session-02-2')

@dataclass(frozen=True)
class Spec:
    name: str
    normalization: str = 'diagonal'
    radius: float = .030
    gap: float = .75
    association: float = .50
    action_gap: float = .75
    action_threshold: float = .67
    anchor_merge_seconds: float | None = None

BASE = Spec('baseline')
# The main experiment is a 2 x 3 factorial design. All other settings are fixed.
SPECS = [BASE,
    replace(BASE, name='fixed_midpoint', gap=.875, association=.625),
    replace(BASE, name='fixed_moderate', gap=1., association=.75),
    replace(BASE, name='hoop_original', normalization='hoop', radius=1.5),
    replace(BASE, name='hoop_midpoint', normalization='hoop', radius=1.5, gap=.875, association=.625),
    replace(BASE, name='hoop_moderate', normalization='hoop', radius=1.5, gap=1., association=.75),
    # Matched to fixed_moderate's association margin. Keep original observation
    # grouping, then merge geometry events whose representative times are close.
    replace(BASE, name='geometry_anchor_gap', association=.75, anchor_merge_seconds=1.),
]
ROBUST_NAMES = {s.name for s in SPECS}

@dataclass
class Obs:
    ids: np.ndarray
    t: np.ndarray
    ball: np.ndarray
    hoop: np.ndarray
    person: np.ndarray
    diagonal: float
    hoop_observed: np.ndarray
    at: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    scores: np.ndarray
    duration: float


def array_boxes(frames, kind):
    a = np.full((len(frames),4), np.nan)
    for i,f in enumerate(frames):
        p = f[kind]
        if p is None or p.get('bbox') is None: continue
        if kind == 'ball' and p.get('status') not in ('initialized','tracked'): continue
        a[i] = p['bbox']
    return a

def observations(sd, tracked, action):
    ids,t = sd.frame_timing(tracked)
    frames = tracked['frames']; m=tracked['metadata']; windows=action['windows']
    return Obs(ids,t,array_boxes(frames,'ball'),array_boxes(frames,'hoop'),array_boxes(frames,'person'),
               math.hypot(m['width'],m['height']),np.array([f['hoop'].get('status')=='smoothed' for f in frames]),
               np.array([w['center_time'] for w in windows]), np.array([w['start_time'] for w in windows]),
               np.array([w['end_time'] for w in windows]),np.array([w['MViTv2-S']['shooting_score'] if w['MViTv2-S'] else np.nan for w in windows]),
               sd.ShotDetector._duration(tracked))


def center(a): return (a[:,:2]+a[:,2:])/2

def distances(o):
    b=center(o.ball); h=center(o.hoop); p=o.person
    # Same arithmetic as the original detector for baseline replay.
    hoop=np.hypot(*(b-h).T)/o.diagonal
    delta=np.maximum(np.maximum(p[:,:2]-b,b-p[:,2:]),0)
    height=p[:,3]-p[:,1]
    person=np.divide(np.hypot(*delta.T),height,out=np.full(len(height),np.nan),where=height>0)
    widths=o.hoop[:,2]-o.hoop[:,0]
    good=widths[o.hoop_observed & np.isfinite(widths) & (widths>0)]
    scale=float(np.median(good)) if len(good)>=10 else None
    # Robust scale guard: reject grossly unstable apparent sizes.
    if scale is not None and (np.quantile(good,.9)-np.quantile(good,.1))/scale > .75: scale=None
    return hoop,person,scale


def merge_geometry_anchors(events, interval):
    """Experimental geometry-only greedy merge, NOT Phase 5 release NMS.

    First form ordinary near-hoop fragments. Rank by minimum hoop distance;
    merge a lower-ranked fragment only into a retained representative within
    the strict time radius. Suppressed fragments cannot suppress another event.
    Keep fragment provenance and observed support; downstream clips are built
    by the ordinary detector around the representative, not by unioning clips.
    """
    require(math.isfinite(interval) and interval > 0, 'Invalid anchor interval')
    ranked=sorted(events,key=lambda g:(g['minimum_distance'],g['closest_timestamp'],g['event_id']))
    kept=[]; members={}
    for event in ranked:
        matches=[g for g in kept if abs(g['closest_timestamp']-event['closest_timestamp']) < interval]
        if matches:
            winner=min(matches,key=lambda g:(abs(g['closest_timestamp']-event['closest_timestamp']),g['minimum_distance'],g['event_id']))
            members[winner['event_id']].append(event)
        else:
            kept.append(event); members[event['event_id']]=[event]
    merged=[]; log=[]
    for new_id,winner in enumerate(sorted(kept,key=lambda g:g['closest_timestamp']),1):
        group=members[winner['event_id']]
        merged.append(dict(winner,event_id=new_id,
            first_near_hoop_time=min(g['first_near_hoop_time'] for g in group),
            last_near_hoop_time=max(g['last_near_hoop_time'] for g in group),
            num_observations=sum(g['num_observations'] for g in group),
            original_geometry_event_ids=sorted(g['event_id'] for g in group)))
        for g in group:
            if g['event_id'] != winner['event_id']:
                log.append(dict(original_geometry_event_id=g['event_id'],keeper_original_geometry_event_id=winner['event_id'],
                    merged_geometry_event_id=new_id,anchor_gap_seconds=abs(g['closest_timestamp']-winner['closest_timestamp'])))
    require(sorted(k for g in merged for k in g['original_geometry_event_ids'])==sorted(g['event_id'] for g in events),'Geometry merge provenance mismatch')
    return merged,log


def replay(sd,o,s):
    cfg=sd.ShotDetector(shooting_threshold=s.action_threshold,geometry_max_gap_seconds=s.gap,
                         association_margin=s.association,max_action_gap_seconds=s.action_gap)
    hoop,p,scale=distances(o)
    # Work in diagonal-normalized units even for the adaptive threshold.
    # This preserves the original diagnostic distance units and anchor order.
    norm='hoop' if s.normalization=='hoop' and scale is not None else 'diagonal'
    threshold=s.radius*scale/o.diagonal if norm=='hoop' else (s.radius if s.normalization=='diagonal' else .030)
    gs=sd.geometry_events_from_distances(o.ids,o.t,hoop,threshold,s.gap)
    initial_count=len(gs); merge_log=[]
    if s.anchor_merge_seconds is not None:
        gs,merge_log=merge_geometry_anchors(gs,s.anchor_merge_seconds)
    actions=sd.generate_action_events(o.at,o.scores,cfg.shooting_threshold,o.starts,o.ends)
    grouped=sd.merge_action_fragments(actions,gs,o.scores,o.at,cfg.max_action_gap_seconds,cfg.association_margin,cfg.max_merged_support_seconds)
    candidates,parts,dedup=cfg.refine_events(grouped,actions,gs,o.duration,o.at,o.scores,o.starts,o.ends,o.ids,o.t,hoop,p)
    return dict(configuration=asdict(s),normalization_used=norm,hoop_scale_px=scale,
                effective_diagonal_threshold=threshold,initial_geometry_count=initial_count,
                geometry_anchor_merges=merge_log,geometry_events=gs,
                action_events=actions,grouped_action_events=grouped,action_partitions=parts,deduplication=dedup,candidates=candidates)


def seconds(v):
    if isinstance(v,clock_time): return v.hour*3600+v.minute*60+v.second+v.microsecond/1e6
    if isinstance(v,timedelta): return v.total_seconds()
    if isinstance(v,(int,float)): return float(v)
    if isinstance(v,str): return sum(float(x)*60**i for i,x in enumerate(reversed(v.split(':'))))
    raise ValueError(f'Invalid annotation time {v!r}')

def gt_read(path,duration):
    from openpyxl import load_workbook
    w=load_workbook(path,read_only=True,data_only=True)
    try: rows=list(w.active.values)
    finally: w.close()
    require(rows[0][:3]==('Start Time','End Time','Make/Miss'),'Invalid log header')
    gt=[]
    for row in rows[1:]:
        if all(x is None for x in row): continue
        a,b=map(seconds,row[:2]); require(0<=a<b<=duration+1e-6 and str(row[2]).strip().lower() in ('make','miss'),'Invalid annotation row')
        gt.append((a,b))
    require(bool(gt),'Empty annotations are not verified zero-shot ground truth')
    return gt


def matching(cs,gt,tol,coverage=False):
    adj={i:[j for j,(a,b) in enumerate(gt) if c['clip_start_time']<=a and c['clip_end_time']>=b] if coverage else
         [j for j,(a,b) in enumerate(gt) if a-tol<=c['peak_time']<=b+tol] for i,c in enumerate(cs)}
    owner={}
    def augment(i,seen):
        for j in adj[i]:
            if j in seen: continue
            seen.add(j)
            if j not in owner or augment(owner[j],seen): owner[j]=i; return True
        return False
    for i in range(len(cs)): augment(i,set())
    tp=len(owner); fp=len(cs)-tp; fn=len(gt)-tp
    return dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else None,recall=tp/len(gt),f1=2*tp/(2*tp+fp+fn),
                missed_ids=[j+1 for j in range(len(gt)) if j not in owner],fp_candidate_ids=[cs[i]['event_id'] for i in range(len(cs)) if i not in owner.values()],
                pairs=[{'annotation_id':j+1,'candidate_id':cs[i]['event_id']} for j,i in sorted(owner.items())])

def evaluate(result,gt,manual):
    cs=result['candidates']; row=dict(candidates=len(cs),geometry=len(result['geometry_events']),both=sum(c['source']=='both' for c in cs),
        geometry_only=sum(c['source']=='geometry_only' for c in cs),action_only=sum(c['source']=='action_only' for c in cs),
        clip_seconds=sum(c['clip_duration'] for c in cs),initial_geometry=result['initial_geometry_count'],geometry_anchor_merges=len(result['geometry_anchor_merges']))
    for name,tol in [('strict',0.),('tolerant',.5)]:
        m=matching(cs,gt,tol); row.update({name+'_'+k:v for k,v in m.items() if k not in ('pairs',)})
    row['full_coverage']=sum(any(c['clip_start_time']<=a and c['clip_end_time']>=b for c in cs) for a,b in gt)
    row['distinct_full_coverage']=matching(cs,gt,0,True)['tp']
    row['full_coverage_ids']=[j+1 for j,(a,b) in enumerate(gt) if any(c['clip_start_time']<=a and c['clip_end_time']>=b for c in cs)]
    # Independent timestamp check, not a rerun of Phase 5B. Only geometry-backed candidates.
    # Count manually annotated releases for which at least one candidate contains the frame
    # and its geometry anchor permits the existing Phase 5B search interval.
    row['manual_releases']=len(manual); row['release_search_compatible']=sum(any(c['geometry_event_id'] is not None and c['clip_start_time']<=t<c['clip_end_time'] and c['peak_time']-2.5<=t<=c['peak_time']-.2 for c in cs) for t in manual)
    return row


def perturb(o,kind,seed):
    rng=np.random.default_rng(seed); b=o.ball.copy(); h=o.hoop.copy(); p=o.person.copy(); scores=o.scores.copy(); n=len(b); obs=o.hoop_observed.copy()
    if kind.startswith('ball_mask_'):
        rate=int(kind.split('_')[-1])/100; valid=np.flatnonzero(np.isfinite(b).all(axis=1)); b[rng.choice(valid,int(rate*len(valid)),replace=False)]=np.nan
    elif kind=='ball_blocks':
        # Independent .4-second blocks, roughly 35% of total source time.
        bins=np.floor(o.t/.4).astype(int); unique=np.unique(bins); selected=rng.choice(unique,int(.35*len(unique)),replace=False); b[np.isin(bins,selected)]=np.nan
    elif kind=='box_noise':
        for a in (b,h,p):
            wh=a[:,2:]-a[:,:2]; shift=rng.normal(0,.10,(n,2))*wh; a[:,:2]+=shift; a[:,2:]+=shift
    elif kind=='person_mask_50': p[rng.random(n)<.5]=np.nan
    elif kind=='hoop_mask_50':
        mask=rng.random(n)<.5; h[mask]=np.nan; obs[mask]=False
    elif kind=='subsample_3':
        mask=(np.arange(n)%3)!=seed%3; b[mask]=np.nan; h[mask]=np.nan; p[mask]=np.nan; obs[mask]=False
    elif kind.startswith('zoom_'):
        # Coordinates-only scale around origin; fixed image diagonal. Not a real crop or camera view.
        factor=float(kind.split('_')[-1]); b*=factor; h*=factor; p*=factor
    elif kind=='action_noise': scores=np.clip(scores+rng.normal(0,.05,len(scores)),0,1)
    elif kind=='action_only': b[:]=np.nan
    elif kind=='geometry_only': scores[:]=np.nan
    else: raise ValueError(kind)
    return replace(o,ball=b,hoop=h,person=p,scores=scores,hoop_observed=obs)

KINDS=('ball_mask_25','ball_mask_50','ball_mask_75','ball_blocks','box_noise','person_mask_50','hoop_mask_50','subsample_3','zoom_0.7','zoom_1.4','action_noise','action_only','geometry_only')


def signature(cs):
    return [(c['event_id'],c['source'],c['geometry_event_id'],c['peak_time'],c['clip_start_time'],c['clip_end_time'],c['action_partition_ids']) for c in cs]

def run(args):
    sessions=tuple(args.sessions or (DEV+((OPTIONAL,) if args.include_session_02_2 else ())))
    allowed(sessions,args.include_session_02_2)  # before file access/import
    root=args.project_root.resolve(); sys.path.insert(0,str(root))
    from stage1 import shot_detector as sd
    out=(args.report_dir or root/'stage1/test/test_phase4/outputs/phase4_simplified'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve()
    source=(root/args.output_root).resolve(); ann=(root/args.annotations_dir).resolve(); raw=(root/args.raw_dir).resolve()
    require(not out.exists() and not any(out.is_relative_to(p) for p in (source,ann,raw)), 'Report must be new and outside source paths')
    specs=[s for s in SPECS if not args.configs or s.name in args.configs or s.name=='baseline']; require(not args.configs or set(args.configs)<={s.name for s in SPECS},'Unknown config')
    normal=[]; stress=[]; identities=[]; out.mkdir(parents=True)
    for session in sessions:
        mid=source/session/'stage1_intermediate'; paths={k:mid/(k+'.json') for k in ('tracked_detections','action_timeline','shot_candidates')}
        manifest=load(source/session/'stage1_output/stage1_manifest.json'); tracked,action,old=[load(p) for p in paths.values()]
        md=tracked['metadata']; require(md['source_video']==session+'.mp4' and md==action['metadata']==old['metadata']==manifest['metadata'],'Source identity mismatch: '+session)
        if not args.skip_source_hash: require(digest(raw/md['source_video'])==manifest['source_sha256'],'Raw source hash mismatch: '+session)
        gt_path=ann/(md['source_video']+'_log.xlsx'); gt=gt_read(gt_path,float(md['duration_seconds']))
        manual_path=ann/(md['source_video']+'_keyframes.json'); manual=[]; manual_status='missing'
        if manual_path.is_file():
            doc=load(manual_path); require(doc['metadata']==md,'Manual keyframe metadata mismatch')
            # Verify the original annotation source-frame timestamps against the current tracking timeline.
            for a in doc['annotations']:
                r=a.get('release')
                if a.get('status')=='selected' and r:
                    f=int(r['source_frame_id']); t=float(r['source_timestamp']); require(0<=f<len(tracked['frames']) and abs(tracked['frames'][f]['timestamp']-t)<1e-6,'Manual release timestamp mismatch')
                    manual.append(t)
            manual_status='source timeline checked; extraction provenance not revalidated'
        official=sd.ShotDetector().process_detections(tracked,action)
        require(signature(official['candidates'])==signature(old['candidates']),'Baseline differs from saved Phase 4 output; check code version')
        o=observations(sd,tracked,action); base=replay(sd,o,BASE)
        require(signature(base['candidates'])==signature(official['candidates']),'Experimental baseline differs from production')
        identities.append(dict(session=session,metadata=md,source_sha256=manifest['source_sha256'],source_hash_verified=not args.skip_source_hash,
              inputs={k:digest(p) for k,p in paths.items()},annotation_sha256=digest(gt_path),manual_annotation_sha256=digest(manual_path) if manual_path.is_file() else None,manual_status=manual_status,annotations=len(gt)))
        reference=evaluate(base,gt,manual)
        def record(spec,scenario,seed,obs,reference_row):
            start=time.perf_counter(); result=replay(sd,obs,spec); row=evaluate(result,gt,manual)
            row.update(session=session,configuration=spec.name,scenario=scenario,seed=seed,normalization_used=result['normalization_used'],hoop_scale_px=result['hoop_scale_px'],seconds=time.perf_counter()-start)
            row['new_missed_ids']=sorted(set(row['tolerant_missed_ids'])-set(reference_row['tolerant_missed_ids'])); row['lost_coverage_ids']=sorted(set(reference_row['full_coverage_ids'])-set(row['full_coverage_ids']))
            return result,row
        for spec in specs:
            result,row=record(spec,'normal',0,o,reference); normal.append(row); dump(out/'normal_candidates'/session/(spec.name+'.json'),result)
        print(f'{session}: {len(gt)} labels, baseline {len(base["candidates"])} candidates; {len(specs)} normal configurations',flush=True)
        if not args.normal_only:
            rs=[s for s in specs if s.name in ROBUST_NAMES or args.robust_all]
            for kind in KINDS:
                for seed in range(args.seeds if kind not in ('zoom_0.7','zoom_1.4','action_only','geometry_only') else 1):
                    obs=perturb(o,kind,seed); ref=evaluate(replay(sd,obs,BASE),gt,manual)
                    for spec in rs:
                        _,row=record(spec,kind,seed,obs,ref); stress.append(row)
                print(f'  {kind}: complete',flush=True)
        csv_out(out/'normal.csv',normal)
        if stress: csv_out(out/'robustness.csv',stress)
    aggregate=[]
    for s in specs:
        rows=[r for r in normal if r['configuration']==s.name]; tp=sum(r['tolerant_tp'] for r in rows); fp=sum(r['tolerant_fp'] for r in rows); fn=sum(r['tolerant_fn'] for r in rows)
        rr=[r for r in stress if r['configuration']==s.name]
        aggregate.append(dict(configuration=s.name,TP=tp,FP=fp,FN=fn,precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn),
            full_coverage=sum(r['full_coverage'] for r in rows),distinct_full_coverage=sum(r['distinct_full_coverage'] for r in rows),manual_releases=sum(r['manual_releases'] for r in rows),release_search_compatible=sum(r['release_search_compatible'] for r in rows),
            robustness_runs=len(rr),worst_perturbed_recall=min((r['tolerant_recall'] for r in rr),default=None),mean_perturbed_recall=float(np.mean([r['tolerant_recall'] for r in rr])) if rr else None,
            perturbations_with_new_misses=sum(bool(r['new_missed_ids']) for r in rr),perturbations_with_lost_coverage=sum(bool(r['lost_coverage_ids']) for r in rr)))
        if rr:
            stp=sum(r['tolerant_tp'] for r in rr); sfp=sum(r['tolerant_fp'] for r in rr); sfn=sum(r['tolerant_fn'] for r in rr)
            aggregate[-1].update(robust_TP=stp,robust_FP=sfp,robust_FN=sfn,
                robust_precision=stp/(stp+sfp) if stp+sfp else None,
                robust_recall=stp/(stp+sfn),robust_f1=2*stp/(2*stp+sfp+sfn),
                robust_full_coverage=sum(r['full_coverage'] for r in rr),
                robust_distinct_full_coverage=sum(r['distinct_full_coverage'] for r in rr))
    csv_out(out/'aggregate.csv',aggregate)
    if stress:
        breakdown=[]
        for spec in specs:
            for kind in KINDS:
                rr=[r for r in stress if r['configuration']==spec.name and r['scenario']==kind]
                if not rr: continue
                tp=sum(r['tolerant_tp'] for r in rr); fp=sum(r['tolerant_fp'] for r in rr); fn=sum(r['tolerant_fn'] for r in rr)
                breakdown.append(dict(configuration=spec.name,scenario=kind,runs=len(rr),precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn),worst_session_trial_recall=min(r['tolerant_recall'] for r in rr),new_miss_runs=sum(bool(r['new_missed_ids']) for r in rr),lost_coverage_runs=sum(bool(r['lost_coverage_ids']) for r in rr)))
        csv_out(out/'robustness_summary.csv',breakdown)
    dump(out/'experiment.json',dict(sessions=sessions,identities=identities,configs=[asdict(s) for s in specs],robustness_kinds=KINDS if not args.normal_only else [],seeds=args.seeds,script_sha256=digest(Path(__file__)),detector_sha256=digest(Path(sd.__file__)),phase5_evaluated=False,limitations=['synthetic cache perturbations only','no new Phase 5 extraction/pose/NMS','no hard rejection of action-only candidates','geometry anchor control is experimental and may merge distinct shots','optional session becomes development once used']))
    print(f'Reports: {out}',flush=True)


def self_test():
    for s in ('session_03','session_03-2',OPTIONAL):
        try: allowed((s,),False)
        except ValueError: pass
        else: raise AssertionError('Holdout allowed')
    allowed(DEV,False); allowed(DEV+(OPTIONAL,),True)
    for s in ('session_03','session_03-2'):
        try: allowed((s,),True)
        except ValueError: pass
        else: raise AssertionError('Final holdout allowed')
    cs=[dict(event_id=1,peak_time=1.,clip_start_time=0.,clip_end_time=3.),dict(event_id=2,peak_time=1.1,clip_start_time=0.,clip_end_time=3.)]
    assert matching(cs,[(0.,2.)],0)['fp']==1
    assert matching(cs[:1],[(0.,1.),(1.,2.)],0,True)['tp']==1
    t=np.arange(0,2,.033); n=len(t); b=np.tile([0.,0.,10.,10.],(n,1)); p=b.copy(); h=b.copy()+20.; o=Obs(np.arange(n),t,b,h,p,100.,np.ones(n,bool),np.array([1.]),np.array([0.]),np.array([2.]),np.array([.8]),2.)
    dh,dp,scale=distances(o); z=perturb(o,'zoom_1.4',0); zh,zp,zscale=distances(z); assert np.allclose(dh*100/scale,zh*100/zscale) and np.allclose(dp,zp)
    assert np.isnan(perturb(o,'action_only',0).ball).all() and np.isfinite(o.ball).all()
    def event(i,t,d):
        return dict(event_id=i,closest_timestamp=t,closest_frame_id=i,peak_time=t,minimum_distance=d,
                    first_near_hoop_time=t-.05,last_near_hoop_time=t+.05,num_observations=3,source='geometry')
    # A-B-C chain: B is absorbed by A, but cannot absorb C.
    g,log=merge_geometry_anchors([event(1,1.,.01),event(2,1.8,.02),event(3,2.6,.03)],1.)
    assert [x['closest_timestamp'] for x in g]==[1.,2.6] and g[0]['original_geometry_event_ids']==[1,2]
    assert g[0]['num_observations']==6 and len(log)==1
    # Strict 1-second boundary and deterministic nearest-distance representative.
    g,log=merge_geometry_anchors([event(1,1.,.02),event(2,2.,.01)],1.)
    assert len(g)==2 and not log
    g,log=merge_geometry_anchors([event(1,1.,.02),event(2,1.5,.01)],1.)
    assert len(g)==1 and g[0]['closest_timestamp']==1.5 and len(log)==1
    assert merge_geometry_anchors([],1.)==([],[])
    assert len(SPECS)==7 and len(ROBUST_NAMES)==7
    print('Self-tests passed: holdout guards, matching, scale, masking, anchor merge provenance, no chaining, strict boundary')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--project-root',type=Path,default=Path.cwd()); p.add_argument('--output-root',type=Path,default=Path('outputs')); p.add_argument('--raw-dir',type=Path,default=Path('data/raw')); p.add_argument('--annotations-dir',type=Path,default=Path('data/annotations')); p.add_argument('--report-dir',type=Path); p.add_argument('--sessions',nargs='+'); p.add_argument('--include-session-02-2',action='store_true'); p.add_argument('--normal-only',action='store_true'); p.add_argument('--configs',nargs='+'); p.add_argument('--robust-all',action='store_true'); p.add_argument('--seeds',type=int,default=10); p.add_argument('--skip-source-hash',action='store_true',help='Fixture-only; never use for actual development results'); p.add_argument('--self-test',action='store_true'); args=p.parse_args()
    require(args.seeds>0,'Seeds must be positive')
    if args.self_test: self_test()
    else: run(args)
