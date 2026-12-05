"""Phase 4 development benchmark. No model inference or production mutations.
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
from contextlib import contextmanager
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
    anchor: str = 'minimum'
    gap: float = .75
    adaptive_group: bool = False
    association: float = .50
    release_fusion: bool = False
    action_gap: float = .75
    action_threshold: float = .67

BASE = Spec('baseline')
# Predeclared one-factor variations and a few transparent combinations; no automatic tuning.
SPECS = [BASE,
    *[replace(BASE, name=f'hoop_{v:g}', normalization='hoop', radius=v) for v in (.75, 1., 1.5)],
    *[replace(BASE, name=f'diagonal_{v:g}', radius=v) for v in (.025,.035)],
    *[replace(BASE, name=f'gap_{v:g}', gap=v) for v in (1.,1.25,1.5)],
    *[replace(BASE, name=f'association_{v:g}', association=v) for v in (.75,1.,1.25)],
    *[replace(BASE, name=f'action_gap_{v:g}', action_gap=v) for v in (.5,1.)],
    *[replace(BASE, name=f'action_score_{v:g}', action_threshold=v) for v in (.60,.75,.80)],
    replace(BASE, name='release_rank', anchor='release_rank'),
    replace(BASE, name='hybrid_rank', anchor='hybrid_rank'),
    replace(BASE, name='hybrid_score', anchor='hybrid_score'),
    replace(BASE, name='adaptive_group', adaptive_group=True),
    replace(BASE, name='release_fusion', release_fusion=True),
    replace(BASE, name='fixed_moderate', gap=1., association=.75),
    replace(BASE, name='hybrid_group', anchor='hybrid_rank', adaptive_group=True),
    replace(BASE, name='hybrid_fusion', anchor='hybrid_rank', release_fusion=True),
    replace(BASE, name='hybrid_full', anchor='hybrid_rank', adaptive_group=True, release_fusion=True),
    replace(BASE, name='hybrid_score_full', anchor='hybrid_score', adaptive_group=True, release_fusion=True),
    replace(BASE, name='hoop_hybrid_full', normalization='hoop', radius=1., anchor='hybrid_rank', adaptive_group=True, release_fusion=True)]
ROBUST_NAMES = {'baseline','fixed_moderate','hoop_1','hybrid_rank','hybrid_score','adaptive_group','release_fusion','hybrid_full','hybrid_score_full','hoop_hybrid_full'}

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


def release_events(o, p, cfg):
    """Observed near -> sustained far episodes; no bridge over long missing gaps.
    A coarse interval is evidence, NOT a precise Phase 5 release estimate.
    """
    t=o.t; valid=np.flatnonzero(np.isfinite(p)); events=[]
    if len(valid)<2: return events
    cadence=float(np.median(np.diff(t)[np.diff(t)>0])) if np.any(np.diff(t)>0) else .033
    # Adapt to sampling cadence, but never bridge beyond the broad gap cap.
    max_gap=min(.25,max(cfg.evidence_max_gap_seconds,2.5*cadence))
    near=None; far_start=None; last=None; emitted=False
    for i in valid:
        now=t[i]; v=p[i]
        if last is not None and now-t[last]>max_gap:
            near=far_start=None; emitted=False
        if v<=cfg.near_person_threshold:
            near=i; far_start=None; emitted=False
        elif v>=cfg.separation_threshold:
            if far_start is None: far_start=i
            if (not emitted and near is not None and t[far_start]-t[near]<=cfg.transition_lookback_seconds
                and now-t[far_start]>=cfg.min_separation_seconds):
                events.append(dict(id=len(events)+1,start=float(t[near]),end=float(t[far_start]),confirmed=float(now)))
                emitted=True
        else: far_start=None
        last=i
    return events


def motion(o, hoop, i):
    """Robust slope of pre-anchor hoop distance using observed short pairs.
    Returns normalized approach evidence and reliability; missing is None.
    """
    t=o.t; lo=np.searchsorted(t,t[i]-.5); ix=np.flatnonzero(np.isfinite(hoop[lo:i+1]))+lo
    if len(ix)<4 or t[ix[-1]]-t[ix[0]]<.10: return None,0.
    dt=np.diff(t[ix]); good=(dt>0)&(dt<=.15)
    if good.sum()<3: return None,0.
    slopes=np.diff(hoop[ix])[good]/dt[good]
    # Fraction of observed time with approaching radial motion. Near-zero
    # displacements relative to the observed ball size are treated as ambiguous.
    ball_width=np.nanmedian(o.ball[ix,2]-o.ball[ix,0])/o.diagonal
    eps=max(float(ball_width)*.05,1e-7)
    change=np.diff(hoop[ix])[good]
    informative=np.abs(change)>eps
    if informative.sum()<2: return None,0.
    weights=dt[good][informative]; approach=float(np.sum(weights[slopes[informative]<0])/weights.sum())
    reliability=min(1.,float(weights.sum()/.25))
    return approach,reliability


def geometry(sd,o,s,cfg,hoop,p,scale,releases):
    if s.normalization=='hoop' and scale is not None:
        d=hoop*o.diagonal/scale; threshold=s.radius; actual='hoop'
    else:
        d=hoop; threshold=s.radius if s.normalization=='diagonal' else .030; actual='diagonal'
    ix=np.flatnonzero(np.isfinite(d)&(d<=threshold)); events=[]; feature={}
    def ev(i):
        if i not in feature:
            t=float(o.t[i]); eligible=[r for r in releases if t-2.5<=r['end']<=t-.2 and r['confirmed']<=t]
            r=eligible[-1] if eligible else None
            m,rel=motion(o,hoop,i) if s.anchor.startswith('hybrid') else (None,0.)
            separation=None if not np.isfinite(p[i]) else float(p[i])
            # A coarse transition followed by observed possession contradicts the old release.
            if r is not None and separation is not None and separation<=cfg.near_person_threshold: r=None
            feature[i]=(r,m,rel,separation)
        return feature[i]
    groups=[]
    for i in ix:
        if not groups: groups.append([i]); continue
        prev=groups[-1][-1]; gap=float(o.t[i]-o.t[prev]); merge=gap<=s.gap
        if s.adaptive_group:
            left=ev(prev)[0]; right=ev(i)[0]
            new=any(o.t[prev]<r['end']<=o.t[i] and r['confirmed']<=o.t[i] for r in releases)
            if new: merge=False
            elif gap>s.gap:
                # Extend only with affirmative shared-release evidence, not mere missing data.
                merge=gap<=1.5 and left is not None and right is not None and left['id']==right['id']
        if merge: groups[-1].append(i)
        else: groups.append([i])
    for g in groups:
        closest=min(g,key=lambda i:d[i]); best=closest
        if s.anchor!='minimum':
            def rank(i):
                r,m,rel,pv=ev(i); proximity=max(0.,1.-d[i]/threshold)
                sep=None if pv is None else min(1.,pv/cfg.separation_threshold)
                # Compare supported transition first; no unsupported motion can outweigh it.
                # Unknown motion is neutral, and sparse evidence has limited influence.
                approach=.5 if m is None else .5+(m-.5)*rel
                if s.anchor=='release_rank': return (r is not None,-d[i])
                if s.anchor=='hybrid_rank': return (r is not None, pv is None or pv>cfg.near_person_threshold, approach,-d[i])
                # Equal bounded evidence terms; no scene-specific weight fitting.
                values=[(proximity,1.)]
                if sep is not None: values.append((sep,1.))
                if m is not None: values.append((m,rel))
                score=sum(v*w for v,w in values)/sum(w for v,w in values)
                return (r is not None,score,-d[i])
            # With no positive release or motion support, preserve nearest-distance fallback.
            if any(ev(i)[0] is not None or (ev(i)[1] is not None and ev(i)[1]>.5 and ev(i)[2]>=.4) for i in g):
                best=max(g,key=rank)
        r,m,rel,pv=ev(best)
        events.append(dict(event_id=len(events)+1,source='geometry', first_near_hoop_time=float(o.t[g[0]]),last_near_hoop_time=float(o.t[g[-1]]),
            closest_frame_id=int(o.ids[best]),closest_timestamp=float(o.t[best]),minimum_distance=float(hoop[closest]),peak_time=float(o.t[best]),num_observations=len(g),
            anchor_distance=float(hoop[best]),minimum_distance_frame_id=int(o.ids[closest]),normalization=actual,coarse_release=r,
            approach_score=m,motion_reliability=rel,player_separation=pv))
    return events,actual

@contextmanager
def association_override(sd, enabled):
    original=sd._matching_geometry
    def match(e, gs, cfg):
        normal=original(e,gs,cfg)
        if normal: return normal  # do not override existing unambiguous/multi-anchor matches
        possible=[]
        for g in gs:
            r=g.get('coarse_release'); a=g['closest_timestamp']
            if r and e['support_start_time']<=r['end'] and e['support_end_time']>=r['start'] and e['support_end_time']<=a+cfg.geometry_post_seconds:
                possible.append(g)
        return possible if len(possible)==1 else normal
    if enabled: sd._matching_geometry=match
    try: yield
    finally: sd._matching_geometry=original


def replay(sd,o,s):
    cfg=sd.ShotDetector(shooting_threshold=s.action_threshold,geometry_max_gap_seconds=s.gap,
                         association_margin=s.association,max_action_gap_seconds=s.action_gap)
    hoop,p,scale=distances(o); releases=release_events(o,p,cfg)
    if s.anchor=='minimum' and not s.adaptive_group and s.normalization=='diagonal' and not s.release_fusion:
        gs=sd.geometry_events_from_distances(o.ids,o.t,hoop,s.radius,s.gap); norm='diagonal'
    else: gs,norm=geometry(sd,o,s,cfg,hoop,p,scale,releases)
    actions=sd.generate_action_events(o.at,o.scores,cfg.shooting_threshold,o.starts,o.ends)
    grouped=sd.merge_action_fragments(actions,gs,o.scores,o.at,cfg.max_action_gap_seconds,cfg.association_margin,cfg.max_merged_support_seconds)
    with association_override(sd,s.release_fusion):
        candidates,parts,dedup=cfg.refine_events(grouped,actions,gs,o.duration,o.at,o.scores,o.starts,o.ends,o.ids,o.t,hoop,p)
    return dict(configuration=asdict(s),normalization_used=norm,hoop_scale_px=scale,geometry_events=gs,coarse_releases=releases,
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
        clip_seconds=sum(c['clip_duration'] for c in cs))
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
    out=(args.report_dir or root/'stage1/test/test_phase4/outputs/phase4_refinement'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve()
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
    dump(out/'experiment.json',dict(sessions=sessions,identities=identities,configs=[asdict(s) for s in specs],robustness_kinds=KINDS if not args.normal_only else [],seeds=args.seeds,script_sha256=digest(Path(__file__)),detector_sha256=digest(Path(sd.__file__)),phase5_evaluated=False,limitations=['synthetic cache perturbations only','no new Phase 5 extraction/pose/NMS','no hard rejection of action-only candidates','optional session becomes development once used']))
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
    from types import SimpleNamespace
    cfg=SimpleNamespace(evidence_max_gap_seconds=.15,near_person_threshold=.10,separation_threshold=.15,transition_lookback_seconds=1.,min_separation_seconds=.20)
    signal=np.where(t<.4,0.,.4); r=release_events(o,signal,cfg)
    assert len(r)==1 and r[0]['start']<.4<=r[0]['end']<.45
    missing=signal.copy(); missing[(t>=.3)&(t<.8)]=np.nan
    assert release_events(o,missing,cfg)==[]
    assert motion(o,np.full(n,np.nan),n-1)==(None,0.)
    print('Self-tests passed: holdout guards, one-to-one matching, scale and masking invariants')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--project-root',type=Path,default=Path.cwd()); p.add_argument('--output-root',type=Path,default=Path('outputs')); p.add_argument('--raw-dir',type=Path,default=Path('data/raw')); p.add_argument('--annotations-dir',type=Path,default=Path('data/annotations')); p.add_argument('--report-dir',type=Path); p.add_argument('--sessions',nargs='+'); p.add_argument('--include-session-02-2',action='store_true'); p.add_argument('--normal-only',action='store_true'); p.add_argument('--configs',nargs='+'); p.add_argument('--robust-all',action='store_true'); p.add_argument('--seeds',type=int,default=3); p.add_argument('--skip-source-hash',action='store_true',help='Fixture-only; never use for actual development results'); p.add_argument('--self-test',action='store_true'); args=p.parse_args()
    require(args.seeds>0,'Seeds must be positive')
    if args.self_test: self_test()
    else: run(args)
