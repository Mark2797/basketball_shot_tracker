#!/usr/bin/env python3
"""Development-only Phase 5B ablation and best-effort frame selection.
Replace the previous test_keyframe_refinement.py; retain the development-only
 test_shot_keyframe_models.py beside it. No inference; reuse the pose cache.
Run with --development-run, --development-cache and --pose-cache (see --help).
Only session_01.mp4 is accepted. Fixed offsets are reference baselines and
last-resort timing proxies, never the preferred change-point estimates.
Frame outputs here are references, not exported PNGs. A valid nonempty clip
always gets two references; missing spatial evidence stays null.
"""
import argparse
import csv
import hashlib
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import test_shot_keyframe_models as base
from annotate_shot_keyframes import frame_ref

# Historical configuration, retained as a comparison control. The simplified
# models share its local windows for controlled ablation; the broad variant
# removes the window and maximum-gap rejection. No new tuned thresholds.
CFG = dict(release_before=0.40, release_after=0.20, release_search_after=0.05,
           takeoff_before=0.65, takeoff_after=0.12, max_gap=0.12,
           min_samples=3, min_span=0.06, fit_gain=0.20,
           min_release_slope=0.20, min_release_rise=0.035,
           min_takeoff_slope=0.10, min_takeoff_rise=0.018,
           action_search_radius=1.5, transition_delay_baseline=0.1001,
           pose_keypoint_conf=0.30)


def timestamps(shot):
    return np.array([r['source_timestamp'] for r in shot['records']], dtype=float)


def contiguous(t, y, center, lower, upper):
    """Observed run nearest the coarse event, never bridge a long gap."""
    ix = np.flatnonzero(np.isfinite(y) & (t >= lower-1e-9) & (t <= upper+1e-9))
    if not len(ix): return np.array([], dtype=int)
    chunks = np.split(ix, np.flatnonzero(np.diff(t[ix]) > CFG['max_gap']+1e-9)+1)
    run = min(chunks, key=lambda g: np.min(abs(t[g]-center)))
    if np.min(abs(t[run]-center)) > CFG['max_gap']: return np.array([], dtype=int)
    return run


def hinge(t, y, ix, candidates, min_slope, min_rise):
    """Continuous two-line fit: y = a + b*(t-tau) + c*max(t-tau,0).

    Require support on both sides, positive slope change and rising post-fit,
    and a minimum improvement over a single straight line. No extrapolation.
    Return the best observed breakpoint, or None if evidence is insufficient.
    """
    if len(ix) < 2*CFG['min_samples']+1: return None
    x=t[ix]; v=y[ix]; origin=x[0]; X=np.column_stack((np.ones(len(x)),x-origin))
    beta=np.linalg.lstsq(X,v,rcond=None)[0]; sse0=float(np.sum((v-X@beta)**2))
    if sse0<=1e-12: return None
    best=None
    for j in candidates:
        if j not in ix: continue
        tau=t[j]; pre=x<tau-1e-9; post=x>tau+1e-9
        if pre.sum()<CFG['min_samples'] or post.sum()<CFG['min_samples']: continue
        if tau-x[0]<CFG['min_span'] or x[-1]-tau<CFG['min_span']: continue
        A=np.column_stack((np.ones(len(x)),x-tau,np.maximum(x-tau,0)))
        a,b,c=np.linalg.lstsq(A,v,rcond=None)[0]; slope=b+c
        sse=float(np.sum((v-A@np.array([a,b,c]))**2)); gain=1-sse/sse0
        if c<min_slope or slope<min_slope or slope*(x[-1]-tau)<min_rise or gain<CFG['fit_gain']: continue
        if best is None or sse<best['sse']:
            best=dict(index=int(j),sse=sse,gain=float(gain),pre_slope=float(b),post_slope=float(slope),support=[int(ix[0]),int(ix[-1])],observations=len(ix))
    return best


def coarse(shot, y, near, far):
    scores=base.transition_scores(shot,y,near,far); t=timestamps(shot)
    if shot['candidate'].get('closest_timestamp') is None:
        # Do not interpret an action peak as a hoop arrival time. Use it only
        # as a broad search region; do not guess if there is no action evidence.
        peaks=shot['candidate'].get('action_peak_times',[])
        if not peaks: return None
        allowed=np.any([abs(t-p)<=CFG['action_search_radius'] for p in peaks],axis=0)
        scores[~allowed]=np.nan
    return int(np.nanargmax(scores)) if np.isfinite(scores).any() else None


def release_fit(t,y,i):
    if i is None:return None
    ix=contiguous(t,y,t[i],t[i]-CFG['release_before'],t[i]+CFG['release_after'])
    cand=ix[t[ix]<=t[i]+CFG['release_search_after']+1e-9]
    return hinge(t,y,ix,cand,CFG['min_release_slope'],CFG['min_release_rise'])


def foot_signals(shot,pose,meta):
    """Positive signal = upward image motion; use one clip-level height scale.

    BBox bottom and ankle y are centered independently before combining.
    Neither is a direct measurement of physical foot-floor contact.
    """
    boxes=[base.visible_person(r,meta) for r in shot['records']]
    h=[p[3]-p[1] for p in boxes if p is not None]
    scale=float(np.median(h)) if h else 1.0
    b=np.full(len(boxes),np.nan); a=b.copy()
    for i,p in enumerate(boxes):
        if p is None: continue
        b[i]=-p[3]/scale
        if pose[i] is not None:
            k=np.asarray(pose[i]); ankles=k[[15,16]]
            if np.isfinite(ankles).all() and np.all(ankles[:,2]>=CFG['pose_keypoint_conf']) and np.all((ankles[:,0]>=0)&(ankles[:,0]<meta['width'])&(ankles[:,1]>=0)&(ankles[:,1]<meta['height'])):
                a[i]=-float(np.mean(ankles[:,1]))/scale
    # Center on paired observations so changing visibility does not introduce jumps.
    paired=np.isfinite(a)&np.isfinite(b); both=np.full(len(b),np.nan)
    if paired.any(): both[paired]=(b[paired]+a[paired]-np.median(a[paired]-b[paired]))/2
    return b,a,both


def takeoff_fit(t,y,ri):
    if ri is None:return None
    ix=contiguous(t,y,t[ri],t[ri]-CFG['takeoff_before'],t[ri]+CFG['takeoff_after'])
    cand=ix[t[ix]<=t[ri]+1e-9]
    return hinge(t,y,ix,cand,CFG['min_takeoff_slope'],CFG['min_takeoff_rise'])


def offset_index(t,target):
    return base.closest(t,target) if target is not None and t[0]<=target<=t[-1] else None


# All simplified variants use the same 3 observed samples on each side and
# a full-rank design. No numerical slope/rise/gain/span thresholds.
MODES = ('least_squares', 'physical_ls', 'bic', 'historical', 'physical_broad', 'bic_broad')


def fit_simple(t, y, ix, candidates, physical):
    """Fit a continuous hinge to observed samples; return best admissible fit.

    BIC compares the single-line and searched-breakpoint model on the SAME
    observations (2 vs 4 mean parameters, common variance parameter cancels).
    BIC is a descriptive criterion, not a calibrated probability or p-value.
    """
    if len(ix)<7: return None
    x=t[ix]; v=y[ix]; X=np.column_stack((np.ones(len(x)),x-x[0]))
    beta,_,rank,_=np.linalg.lstsq(X,v,rcond=None)
    if rank<2: return None
    rss0=float(np.sum((v-X@beta)**2)); n=len(x)
    # Numerical floor, not a fitted threshold. Flat and perfectly linear
    # signals should not manufacture evidence by floating-point roundoff.
    floor=np.finfo(float).eps*max(float(np.sum((v-v.mean())**2)),1.)
    best=None
    for j in candidates:
        tau=t[j]
        if np.count_nonzero(x<tau)<3 or np.count_nonzero(x>tau)<3: continue
        A=np.column_stack((np.ones(n),x-tau,np.maximum(x-tau,0)))
        coeff,_,rank,_=np.linalg.lstsq(A,v,rcond=None)
        if rank<3: continue
        a,b,c=coeff; slope=b+c
        # Direction only, with numerical tolerance at zero.
        tol=np.finfo(float).eps*max(1.,abs(b),abs(slope))*32
        if physical and (c<=tol or slope<=tol): continue
        rss=float(np.sum((v-A@coeff)**2))
        if best is None or rss<best['sse']:
            delta=float(n*np.log(max(rss0,floor)/max(rss,floor))-2*np.log(n))
            best=dict(index=int(j),sse=rss,sse_linear=rss0,delta_bic=delta,
                      bic_prefers_hinge=bool(delta>0),pre_slope=float(b),post_slope=float(slope),
                      observations=n,support=[int(ix[0]),int(ix[-1])],
                      max_observed_gap_s=float(np.max(np.diff(x))),
                      breakpoint_bracket_s=[float(x[x<tau][-1]),float(x[x>tau][0])],
                      coefficients=[float(z) for z in coeff])
    return best


def fit_event(t,y,center,kind,mode):
    if center is None:return None
    if mode=='historical':
        return release_fit(t,y,center) if kind=='release' else takeoff_fit(t,y,center)
    before=CFG['release_before'] if kind=='release' else CFG['takeoff_before']
    after=CFG['release_after'] if kind=='release' else CFG['takeoff_after']
    cutoff=t[center]+(CFG['release_search_after'] if kind=='release' else 0.)
    if mode.endswith('_broad'):
        # Same end support, but include all earlier observed clip frames.
        # Do not reject sparse observations; expose gaps in diagnostics.
        ix=np.flatnonzero(np.isfinite(y)&(t<=t[center]+after+1e-9))
    else:
        # Controlled ablation uses identical support as historical fit.
        ix=contiguous(t,y,t[center],t[center]-before,t[center]+after)
    cand=ix[t[ix]<=cutoff+1e-9]
    return fit_simple(t,y,ix,cand,physical=mode!='least_squares')


def select_fit(f,mode):
    return f is not None and (not mode.startswith('bic') or f['bic_prefers_hinge'])


def reliability(f,mode):
    if f is None:return 'uncertain'
    if mode=='historical':return 'supported'
    # Report model support separately from evidence for physical events.
    return 'supported' if f['bic_prefers_hinge'] and f['post_slope']>0 and f['post_slope']>f['pre_slope'] and f['max_observed_gap_s']<=CFG['max_gap'] else 'uncertain'


def evaluate_shot(shot,pose,meta,cal,oracle=None):
    t=timestamps(shot); rec=shot['records']; n=len(t)
    if not n: raise ValueError('Empty clip')
    d,w,bp,pp=base.extract_features(shot,pose,meta)
    b,a,combined=foot_signals(shot,pose,meta)
    bi=coarse(shot,d,base.CONFIG['bbox_near'],base.CONFIG['bbox_far'])
    wi=coarse(shot,w,base.CONFIG['wrist_near'],base.CONFIG['wrist_far'])
    anchor=shot['candidate'].get('closest_timestamp'); action=base.action_peak(shot)
    diag={'bbox_coarse':bi,'wrist_coarse':wi,'fits':{},'signals':{k:[float(z) if np.isfinite(z) else None for z in y] for k,y in [('bbox_distance',d),('wrist_distance',w),('bbox_up',b),('ankle_up',a),('combined_up',combined)]}}
    out={}
    def record(name,ri,ki,rm,km,rr,kr,raw_r=None,raw_k=None,best_effort=True):
        # Strict fit availability is reported separately from file availability.
        if best_effort:
            if ri is None:
                if bi is not None: ri=bi;rm='bbox_transition_peak'
                elif wi is not None:ri=wi;rm='wrist_transition_peak'
                elif anchor is not None:ri=base.closest(t,anchor-cal['anchor_to_release']);rm='geometry_anchor_offset_fallback'
                elif action is not None:ri=base.closest(t,action);rm='action_peak_proxy'
                else:ri=base.closest(t,(t[0]+t[-1])/2);rm='clip_midpoint_proxy'
                rr='uncertain'
            if ki is None or ki>ri or bp[ki] is None:
                # If a motion fit exists, stay at or before its time; do not
                # silently use a later airborne frame. Otherwise prefer the
                # latest observed complete person box before release.
                limit=ri if ki is None or ki>ri else ki
                earlier=[j for j in range(limit+1) if bp[j] is not None]
                if earlier:ki=earlier[-1];km='earlier_visible_person_proxy';kr='uncertain'
                else:ki=ri;km='release_frame_proxy';kr='unavailable'
        if ki is not None and (ri is None or ki>ri):ki=None
        pt=None;pm=None
        if ki is not None and bp[ki] is not None:
            if pp[ki] is not None and all(0<=v<m for v,m in zip(pp[ki],(meta['width'],meta['height']))):pt=pp[ki];pm='ankle_x_bbox_y'
            else:pt=bp[ki];pm='bbox_bottom_center'
        out[name]=dict(release=None if ri is None else frame_ref(rec[ri]),
                       nominal_keyframe=None if ki is None else frame_ref(rec[ki]),
                       keyframe=None if ki is None else frame_ref(rec[ki]),
                       ground_contact_point=pt,release_method=rm,keyframe_method=km,point_method=pm,
                       release_reliability=rr,keyframe_reliability=kr,
                       localization_status='unavailable' if pt is None else 'estimated' if kr=='supported' else 'uncertain',
                       raw_release_fit=raw_r,raw_takeoff_fit=raw_k,
                       person_observation_gap_s=None if ki is None or ri is None or pt is None else float(t[ri]-t[ki]))
    # Legacy offsets as comparisons only.
    for name,ri,rm in [('bbox_peak_fixed_offset',bi,'bbox_peak'),('bbox_corrected_fixed_offset',offset_index(t,t[bi]-CFG['transition_delay_baseline']) if bi is not None else None,'fixed_correction_baseline')]:
        ki=offset_index(t,t[ri]-cal['release_to_keyframe']) if ri is not None else None
        record(name,ri,ki,rm,'fixed_offset_baseline','uncertain','uncertain',best_effort=False)
    # Hold input support, scoring, localization and fallback policy constant.
    for mode in MODES:
        bf=fit_event(t,d,bi,'release',mode);wf=fit_event(t,w,bi if bi is not None else wi,'release',mode)
        chosen=bf if select_fit(bf,mode) else wf if select_fit(wf,mode) else None
        rm='bbox_change_point' if chosen is bf and chosen is not None else 'wrist_change_point' if chosen is not None else 'unavailable'
        ri=chosen['index'] if chosen else None
        rr=reliability(chosen,mode)
        # Resolve release proxy before takeoff fit, but keep the raw result.
        raw_r=ri is not None
        if ri is None:
            if bi is not None:ri=bi;rm='bbox_transition_peak'
            elif wi is not None:ri=wi;rm='wrist_transition_peak'
            elif anchor is not None:ri=base.closest(t,anchor-cal['anchor_to_release']);rm='geometry_anchor_offset_fallback'
            elif action is not None:ri=base.closest(t,action);rm='action_peak_proxy'
            else:ri=base.closest(t,(t[0]+t[-1])/2);rm='clip_midpoint_proxy'
        fits={name:fit_event(t,y,ri,'takeoff',mode) for name,y in [('combined',combined),('bbox',b),('ankle',a)]}
        method=next((name for name,f in fits.items() if select_fit(f,mode)),None)
        tf=fits[method] if method else None;ki=tf['index'] if tf else None
        kr=reliability(tf,mode)
        if rr!='supported':kr='uncertain'
        diag['fits'][mode]=dict(bbox_release=bf,wrist_release=wf,takeoff=fits)
        record(mode,ri,ki,rm,(method+'_change_point') if method else 'unavailable',rr,kr,raw_r,tf is not None)
        # Strict-fit comparison exposes the cost of abstention without fallback.
        record(mode+'_strict',chosen['index'] if chosen else None,ki if raw_r else None,rm if raw_r else 'unavailable',(method+'_change_point') if method and raw_r else 'unavailable',rr,kr,raw_r,tf is not None and raw_r,best_effort=False)
    return out,diag


def csv_write(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def row(sid,name,p,label):
    signed={k+'_signed_error_s':None if p[k] is None or label[k] is None else p[k]['source_timestamp']-label[k]['source_timestamp'] for k in ('release','keyframe')}
    return dict(shot_id=sid,method=name,localization_status=p['localization_status'],release_method=p['release_method'],keyframe_method=p['keyframe_method'],point_method=p['point_method'],release_reliability=p['release_reliability'],keyframe_reliability=p['keyframe_reliability'],raw_release_fit=p['raw_release_fit'],raw_takeoff_fit=p['raw_takeoff_fit'],**base.error(p,label),**signed)


def summarize(rows):
    result=base.summarize(rows)
    for s in result:
        rr=[r for r in rows if r['method']==s['method']]
        for field in ('raw_release_fit','raw_takeoff_fit'):
            s[field+'_count']=sum(r[field] is True for r in rr)
        for k in ('release','keyframe'):
            s[k+'_supported_count']=sum(r[k+'_reliability']=='supported' and r[k+'_error_s'] is not None for r in rr)
        s['ground_max_error_px']=max((r['ground_error_px'] for r in rr if r['ground_error_px'] is not None),default=None)
    return result


def stress(data,poses,cal):
    rows=[]; count=0;meta=data['metadata']
    for shot in data['shots']:
        sid=shot['info']['shot_id'];t=timestamps(shot);n=len(t);label=data['labels'][sid];p=poses[sid]
        r=label['release']['source_timestamp'];k=label['keyframe']['source_timestamp'];all_=np.ones(n,bool);none=np.zeros(n,bool)
        cases=[('all_person_missing',all_,none,all_,False,False),('all_ball_missing',none,all_,none,False,False),('all_pose_missing',none,none,all_,False,False),('anchor_missing',none,none,none,True,False),('anchor_and_person_missing',all_,none,all_,True,False),('person_gap',abs(t-k)<=.20,none,abs(t-k)<=.20,False,False),('ball_release_gap',none,abs(t-r)<=.15,none,False,False),('pose_release_gap',none,none,abs(t-r)<=.20,False,False),('person_first_half',t<=(t[0]+t[-1])/2,none,t<=(t[0]+t[-1])/2,False,False),('person_last_half',t>=(t[0]+t[-1])/2,none,t>=(t[0]+t[-1])/2,False,False),('all_evidence_missing',all_,all_,all_,True,True)]
        for name,pm,bm,km,am,ac in cases:
            rs=[dict(v,person=None if pm[i] else v['person'],ball=None if bm[i] else v['ball']) for i,v in enumerate(shot['records'])]
            c=dict(shot['candidate'])
            if am:
                for key in ('closest_timestamp','closest_frame_id','geometry_event_id'):c[key]=None
            if ac:c['action_peak_times']=[]
            altered=dict(shot,records=rs,candidate=c,action_windows=[] if ac else shot['action_windows']);ps=[None if pm[i] or km[i] else v for i,v in enumerate(p)]
            preds,_=evaluate_shot(altered,ps,meta,cal);count+=1
            for method,v in preds.items():
                loc=v['keyframe'];point=v['ground_contact_point'];release=v['release']
                if method in MODES:assert loc is not None and release is not None
                for ref in (loc,release):
                    if ref is not None:assert ref==frame_ref(rs[ref['clip_frame_id']])
                if loc is not None and release is not None:assert loc['source_timestamp']<=release['source_timestamp']
                if point is not None:
                    j=loc['clip_frame_id'];assert not pm[j] and base.visible_person(rs[j],meta) is not None
                    assert 0<=point[0]<meta['width'] and 0<=point[1]<meta['height']
                    if v['point_method']=='ankle_x_bbox_y':assert ps[j] is not None
                if pm.all():assert point is None
                if method in MODES and ac:assert v['release_method']=='clip_midpoint_proxy' and point is None
                rows.append(dict(scenario=name,**row(sid,method,v,label)))
    return count,rows


def self_check():
    t=np.array([0.,.034,.08,.11,.15,.19,.23,.28,.31,.35,.40,.46]);ix=np.arange(len(t));y=.015+.6*np.maximum(t-.19,0)
    f=fit_simple(t,y,ix,ix,True);assert f['index']==5 and f['bic_prefers_hinge']
    assert not fit_simple(t,np.zeros(len(t)),ix,ix,False)['bic_prefers_hinge']
    assert not fit_simple(t,.6*t,ix,ix,False)['bic_prefers_hinge']
    assert fit_simple(t,y,ix[:5],ix[:5],True) is None


def run(data,poses,output):
    if data['metadata']['source_video']!='session_01.mp4':raise ValueError('Development only')
    self_check();output.mkdir(parents=True,exist_ok=False);cal=base.calibrate(data);rows=[];predictions=[];start=perf_counter()
    for s in data['shots']:
        sid=s['info']['shot_id'];label=data['labels'][sid]
        preds,diag=evaluate_shot(s,poses[sid],data['metadata'],cal)
        rows.extend(row(sid,k,v,label) for k,v in preds.items());predictions.append(dict(shot_id=sid,predictions=preds,diagnostics=diag))
    elapsed=perf_counter()-start;summary=summarize(rows)
    for s in summary:
        print(f'{s["method"]:32} release {s["release_available"]}/{s["shots"]} MAE {s["release_mae_s"]} | key {s["keyframe_available"]}/{s["shots"]} MAE {s["keyframe_mae_s"]} | ground {s["ground_mae_px"]} ({s["ground_available"]}/{s["shots"]})')
    count,sr=stress(data,poses,cal)
    base.write(output/'comparison.json',dict(metadata=data['metadata'],provenance=data['provenance'],annotation_sha256=data['annotation_sha256'],historical_config=CFG,calibration=cal,methods=summary,scoring_seconds=elapsed,scope='development only; local ablation versus broad support; cached poses; strict versus best-effort frame selection; BIC descriptive only'))
    base.write(output/'predictions.json',predictions);csv_write(output/'comparison.csv',summary);csv_write(output/'per_shot.csv',rows)
    base.write(output/'robustness.json',dict(status='passed',scenario_count=count,scope='cached masking; frame references always available for best-effort methods; no PNG export',methods={name:summarize([r for r in sr if r['scenario']==name]) for name in sorted({r['scenario'] for r in sr})}));csv_write(output/'robustness_per_shot.csv',sr)
    print(f'PASS: {count} missing-evidence cases; saved {output}')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--development-run',type=Path,required=True);p.add_argument('--development-cache',type=Path,required=True);p.add_argument('--development-annotations',type=Path);p.add_argument('--pose-cache',type=Path,required=True);p.add_argument('--output',type=Path);args=p.parse_args()
    if base.read(args.development_run/'extraction_summary.json')['metadata']['source_video']!='session_01.mp4':p.error('Development only: session_01.mp4 required')
    data=base.load_inputs(args.development_run,args.development_cache,args.development_annotations);poses=base.load_pose_cache(args.pose_cache,data)
    output=args.output or Path(__file__).parent/'outputs'/'keyframe_refinement_simplified'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    run(data,poses,output)
    base.write(output/'experiment.json',dict(pose_cache=str(args.pose_cache),pose_cache_sha256=hashlib.sha256(args.pose_cache.read_bytes()).hexdigest(),source_video=data['metadata']['source_video'],inference='none; cached observations only'))


if __name__=='__main__':main()
