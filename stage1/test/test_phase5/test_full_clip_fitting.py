#!/usr/bin/env python3
"""Development-only fitting range and multiple-change-point experiment.
Requires the latest test_shot_keyframe_models.py, test_keyframe_refinement.py,
test_bic_selection.py and test_bic_generalization.py beside this file.
Complete cached poses, no inference, no PNG export. Uses the existing SH
(soft release, hard takeoff BIC) pipeline and replaces only its fitting helper.
"""
import argparse
import hashlib
from datetime import datetime
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import numpy as np
import test_shot_keyframe_models as base
import test_keyframe_refinement as ref
import test_bic_selection as prior
import test_bic_generalization as gen

METHODS=('current_local','expanded_local','full_single','local_multiple','full_multiple')
SHIFTS=(-1.,-.5,-.25,.25,.5,1.)
EXPANDED=1.0
MIN_SEGMENT=ref.CFG['min_samples']+1
EPS=1e-9


def segment_dp(t,y,ix):
    """Exact optimal independent-line segmentation for each feasible count.
    BIC chooses count; k=3*s-1 counts slopes, intercepts and searched breaks.
    Independent lines can have jumps, unlike the original continuous hinge.
    """
    n=len(ix)
    if n<MIN_SEGMENT:return None
    x=t[ix]-t[ix[0]];v=y[ix]-np.mean(y[ix])
    p=np.vstack([np.r_[0.,np.cumsum(z)] for z in (x,v,x*x,x*v,v*v)])
    cost=np.full((n+1,n+1),np.inf);slopes=np.zeros_like(cost)
    for i in range(n-MIN_SEGMENT+1):
        j=np.arange(i+MIN_SEGMENT,n+1);m=j-i
        sx,sy,sxx,sxy,syy=p[:,j]-p[:,i,None]
        xx=sxx-sx*sx/m;xy=sxy-sx*sy/m;yy=syy-sy*sy/m
        ok=xx>np.finfo(float).eps
        cost[i,j[ok]]=np.maximum(0.,yy[ok]-xy[ok]**2/xx[ok]);slopes[i,j[ok]]=xy[ok]/xx[ok]
    max_s=n//MIN_SEGMENT;dp=np.full((max_s+1,n+1),np.inf);prev=np.full(dp.shape,-1,int);dp[0,0]=0
    for s in range(1,max_s+1):
        vals=dp[s-1,:,None]+cost
        prev[s]=np.argmin(vals,axis=0);dp[s]=np.min(vals,axis=0)
    floor=32*n*np.finfo(float).eps*max(float(v@v),1.)  # prefix-sum roundoff floor
    bics=[float(n*np.log(max(dp[s,n],floor)/n)+(3*s-1)*np.log(n)) for s in range(1,max_s+1)]
    s=int(np.argmin(bics))+1
    if not np.isfinite(bics[s-1]):return None
    pieces=[];end=n
    for count in range(s,0,-1):
        start=int(prev[count,end]);assert start<end
        pieces.append(dict(start=start,end=end,slope=float(slopes[start,end])));end=start
    pieces.reverse();assert end==0
    return dict(segments=pieces,segment_count=s,bic=bics[s-1],single_bic=bics[0],observations=n,breaks=[int(ix[q['start']]) for q in pieces[1:]])


def transition(shot,y,name):
    scores=base.transition_scores(shot,y,base.CONFIG[name+'_near'],base.CONFIG[name+'_far'])
    if shot['candidate'].get('closest_timestamp') is None:
        peaks=shot['candidate'].get('action_peak_times',[]);t=ref.timestamps(shot)
        if not peaks:scores[:]=np.nan
        else:scores[~np.any([abs(t-p)<=ref.CFG['action_search_radius'] for p in peaks],axis=0)]=np.nan
    return scores


def fit(t,y,center,kind,method,cutoff,release_time,score):
    if method.startswith('full_'):ix=np.flatnonzero(np.isfinite(y))
    elif center is None:ix=np.array([],int)
    else:
        before=EXPANDED if method=='expanded_local' else ref.CFG[kind+'_before']
        after=EXPANDED if method=='expanded_local' else ref.CFG[kind+'_after']
        ix=ref.contiguous(t,y,t[center],t[center]-before,t[center]+after)
    if not method.endswith('_multiple'):
        f=ref.fit_simple(t,y,ix,ix[t[ix]<=cutoff+EPS],True)
        return f,dict(support_count=len(ix),fit=f)
    # Refine every DP boundary with a continuous physical hinge on its two
    # adjacent segments. DP alone cannot identify a basketball event.
    seg=segment_dp(t,y,ix);raw=[];ranked=[]
    if seg:
        for l,r in zip(seg['segments'],seg['segments'][1:]):
            local=ix[l['start']:r['end']]
            f=ref.fit_simple(t,y,local,local,True)
            if f is None:continue
            f=dict(f,segmentation_boundary=int(ix[r['start']]),outgoing_end=int(ix[r['end']-1]));raw.append(f)
            tau=t[f['index']]
            if tau>cutoff+EPS:continue
            if kind=='release':
                # Match the outgoing segment with existing near-to-far upward
                # ball evidence. Never use manual labels to rank candidates.
                valid=np.flatnonzero(np.isfinite(score)&(t>=tau-EPS)&(t<=t[f['outgoing_end']]+EPS))
                if not len(valid):continue
                rank=(float(np.max(score[valid])),f['delta_bic'],tau)
            else:
                if not f['bic_prefers_hinge']:continue
                # Prefer upward motion reaching release, then latest onset.
                rank=(-max(0.,release_time-t[f['outgoing_end']]),tau,f['delta_bic'])
            ranked.append((rank,f))
    chosen=max(ranked,key=lambda r:r[0])[1] if ranked else None
    return chosen,dict(segmentation=seg,candidates=raw,eligible_count=len(ranked))


def estimate(shot,pose,meta,cal,method,rs=0.,ks=0.):
    # Reuse the exact production candidate's signal priorities, fallback and
    # localization. Patch only during this synchronous experiment; restored
    # even if an exception occurs. The original helper is not modified on disk.
    d,w,_,_=base.extract_features(shot,pose,meta);ds=transition(shot,d,'bbox');ws=transition(shot,w,'wrist')
    anchor=shot['candidate'].get('closest_timestamp');diagnostics=[];memo={};release_calls=0
    def replacement(t,y,center,kind,mode):
        nonlocal release_calls
        # gen.estimate calls bbox then wrist release exactly once each, then
        # three takeoff signals for each release policy. Preserve this contract.
        if kind=='release':
            score=(ds,ws)[release_calls];release_calls+=1
        else:score=None
        original=center;delta=rs if kind=='release' else ks
        if center is not None and delta:center=base.closest(t,t[center]+delta)
        if kind=='release':
            cutoff=(anchor if anchor is not None else t[-1]) if method.startswith('full_') else (t[center]+ref.CFG['release_search_after'] if center is not None else -np.inf)
            release_time=None
        else:
            release_time=t[original] if original is not None else -np.inf;cutoff=release_time
        key=(kind,id(y),None if method.startswith('full_') else center,cutoff)
        if key not in memo:memo[key]=fit(t,y,center,kind,method,cutoff,release_time,score)
        f,diag=memo[key];diagnostics.append(dict(kind=kind,original_center=original,fitting_center=center,**diag))
        return f
    with patch.object(ref,'fit_event',replacement):
        predictions,_=gen.estimate(shot,pose,meta,cal)
    assert release_calls==2
    return predictions['soft_hard'],diagnostics


def self_check():
    t=np.arange(60,dtype=float)/30;ix=np.arange(len(t));y=np.maximum(t-.5,0)-2*np.maximum(t-1.3,0)
    assert segment_dp(t,np.ones(len(t)),ix)['segment_count']==1
    assert segment_dp(t,2*t+1,ix)['segment_count']==1
    s=segment_dp(t,y,ix);assert s['segment_count']>=3 and any(abs(t[j]-.5)<.10 for j in s['breaks'])
    assert segment_dp(t,y,ix[:3]) is None


def summarize(rows):
    out=[]
    groups=[('family',f,[r for r in rows if r['family']==f]) for f in dict.fromkeys(r['family'] for r in rows)]
    groups += [('scenario',f+'/'+s,[r for r in rows if r['family']==f and r['scenario']==s]) for f,s in dict.fromkeys((r['family'],r['scenario']) for r in rows)]
    for typ,name,rr in groups:
        for s in ref.summarize(rr):
            q=[r for r in rr if r['method']==s['method']]
            out.append(dict(group_type=typ,group=name,**s,seconds=sum(r['seconds'] for r in q),point_outputs=sum(r['point_output'] for r in q)))
    return out


def run(data,poses,out):
    if data['metadata']['source_video']!='session_01.mp4':raise ValueError('Development only')
    self_check();out.mkdir(parents=True,exist_ok=False);cal=base.calibrate(data);meta=data['metadata'];rows=[];predictions=[];start=perf_counter()
    for shot in data['shots']:
        sid=shot['info']['shot_id'];label=data['labels'][sid];pose=poses[sid];count=0
        if label['status']!='selected' or label['release'] is None or label['keyframe'] is None:raise ValueError('Manual labels required')
        for scenario,s,p in prior.cases(shot,pose,label):
            normal=scenario=='normal';original=None
            specs=[('normal' if normal else 'masking',scenario,0.,0.)]
            if normal:
                specs += [('release_reference_shift',f'{x:+.2f}s',x,0.) for x in SHIFTS]
                specs += [('takeoff_reference_shift',f'{x:+.2f}s',0.,x) for x in SHIFTS]
            for family,name,rs,ks in specs:
                ps={};ds={}
                for method in METHODS:
                    tic=perf_counter();pr,diag=estimate(s,p,meta,cal,method,rs,ks);elapsed=perf_counter()-tic
                    prior.validate(dict.fromkeys(prior.MODES,pr),s,p,meta);ps[method]=pr;ds[method]=diag
                    rows.append(dict(family=family,scenario=name,release_shift_s=rs,takeoff_shift_s=ks,**ref.row(sid,method,pr,label),release_frame_id=pr['release']['source_frame_id'],keyframe_id=pr['keyframe']['source_frame_id'],point_output=pr['ground_contact_point'] is not None,seconds=elapsed))
                if rs==ks==0:
                    old,_=gen.estimate(s,p,meta,cal);assert ps['current_local']==old['soft_hard'],(sid,name,'baseline parity')
                    if normal:original=ps
                elif original is not None:
                    for m in ('full_single','full_multiple'):assert ps[m]==original[m],(sid,name,m,'reference invariance')
                predictions.append(dict(shot_id=sid,family=family,scenario=name,predictions=ps,diagnostics=ds));count+=1
        print(f'Shot {sid:03d}: {count} cases passed (baseline parity, reference invariance, safety)',flush=True)
    summaries=summarize(rows);ref.csv_write(out/'comparison.csv',summaries);ref.csv_write(out/'per_shot.csv',rows)
    base.write(out/'predictions.json',predictions);base.write(out/'comparison.json',dict(metadata=meta,provenance=data['provenance'],annotation_sha256=data['annotation_sha256'],calibration=cal,methods=summaries,cases=len(predictions),prediction_count=len(rows),elapsed_seconds=perf_counter()-start))
    for q in summaries:
        if q['group_type']=='family':print(q['group'],q['method'],q['release_mae_s'],q['keyframe_mae_s'],q['ground_mae_px'],q['ground_available'])
    print(f'PASS: {len(predictions)} cases x {len(METHODS)} methods. {out}')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--development-run',type=Path,required=True);p.add_argument('--development-cache',type=Path,required=True);p.add_argument('--development-annotations',type=Path);p.add_argument('--pose-cache',type=Path,required=True);p.add_argument('--output',type=Path);args=p.parse_args()
    if base.read(args.development_run/'extraction_summary.json')['metadata']['source_video']!='session_01.mp4':p.error('Development only: session_01.mp4 required')
    data=base.load_inputs(args.development_run,args.development_cache,args.development_annotations);poses=base.load_pose_cache(args.pose_cache,data)
    out=args.output or Path(__file__).parent/'outputs'/'full_clip_fitting'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');run(data,poses,out)
    base.write(out/'experiment.json',dict(source_video=data['metadata']['source_video'],pose_cache=str(args.pose_cache),pose_cache_sha256=hashlib.sha256(args.pose_cache.read_bytes()).hexdigest(),script_hashes={Path(m.__file__).name:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in (base,ref,prior,gen)},methods=METHODS,base_config=base.CONFIG,refinement_config=ref.CFG,expanded_window_seconds=EXPANDED,min_independent_segment_observations=MIN_SEGMENT,reference_shifts_seconds=SHIFTS,scope='Complete cached poses for all methods. Full fitting uses all finite observations, may bridge gaps. Multiple model is independent-line DP with BIC k=3s-1 then adjacent continuous hinge refinement and event ranking, not globally continuous multi-hinge regression. Reference shifts affect fitting centers only, not original transition scores, geometry anchors, fallback evidence or physical takeoff cutoff. Invariance to those shifts does not prove immunity to bad detections or wrong release events. Timing is cached compute, not live benchmark.'))

if __name__=='__main__':main()
