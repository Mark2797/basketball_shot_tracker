#!/usr/bin/env python3
"""Direct pre-takeoff experiment; requires latest test_bic_generalization and its dependencies."""
import argparse
import hashlib
from pathlib import Path
from datetime import datetime
from time import perf_counter
import numpy as np
import test_bic_generalization as gen
from test_bic_generalization import base, ref, prior

METHODS=('current_local','direct_soft_bic','direct_hard_bic')
WINDOW=ref.CFG['takeoff_before']+ref.CFG['takeoff_after']
HALF=WINDOW/2
EPS=1e-9


def scan(t,y):
    """Test each source frame as a hinge, using finite observations only.
    Reuse physical LS and searched-breakpoint BIC (2 vs 4 parameters).
    No release reference, gap splitting or interpolation.
    """
    valid=np.flatnonzero(np.isfinite(y)); x=t[valid]; fits=[]
    for j,tau in enumerate(t):
        lo=np.searchsorted(x,tau-HALF-EPS,'left')
        hi=np.searchsorted(x,tau+HALF+EPS,'right')
        f=ref.fit_simple(t,y,valid[lo:hi],[j],physical=True)
        if f is None:continue
        left,right=f['breakpoint_bracket_s']
        f['boundary_observed']=bool(np.isfinite(y[j]))
        f['boundary_gap_s']=float(max(tau-left,right-tau) if f['boundary_observed'] else right-left)
        fits.append(f)
    return fits


def select(candidates,hard):
    # First eligible signal in the existing priority; max delta BIC; earliest tie.
    for signal,fits in candidates.items():
        eligible=[f for f in fits if not hard or f['delta_bic']>0]
        if eligible:return signal,max(eligible,key=lambda f:(f['delta_bic'],-f['index']))
    return None,None


def direct(shot,pose,meta,foot=None):
    t=ref.timestamps(shot); rec=shot['records']
    b,a,c=ref.foot_signals(shot,pose,meta) if foot is None else foot
    candidates={s:scan(t,y) for s,y in [('combined',c),('bbox',b),('ankle',a)]}
    # Only point arrays used; unused ball features cannot influence results.
    _,_,bp,pp=base.extract_features(shot,pose,meta)
    visible=[j for j,p in enumerate(bp) if p is not None]
    out={}; selected={}
    for name,hard in [('direct_soft_bic',False),('direct_hard_bic',True)]:
        signal,f=select(candidates,hard)
        nominal=f['index'] if f is not None else base.closest(t,(t[0]+t[-1])/2)
        if f is not None:
            earlier=[j for j in visible if j<=nominal]
            ki=earlier[-1] if earlier else nominal
            km=signal+'_sliding_hinge' if ki==nominal and bp[ki] is not None else 'earlier_visible_person_proxy' if earlier else 'boundary_frame_proxy'
        else:
            ki=min(visible,key=lambda j:(abs(t[j]-t[nominal]),j)) if visible else nominal
            km='clip_midpoint_visible_proxy' if visible else 'clip_midpoint_proxy'
        pt=pm=None
        if bp[ki] is not None:
            if pp[ki] is not None and all(0<=v<m for v,m in zip(pp[ki],(meta['width'],meta['height']))):pt=pp[ki];pm='ankle_x_bbox_y'
            else:pt=bp[ki];pm='bbox_bottom_center'
        # Diagnostic only, not a second acceptance or selection step.
        supported=f is not None and f['bic_prefers_hinge'] and f['boundary_observed'] and f['boundary_gap_s']<=ref.CFG['max_gap']+EPS and ki==nominal and pt is not None
        kr='supported' if supported else 'uncertain' if pt is not None else 'unavailable'
        out[name]=dict(keyframe=base.frame_ref(rec[ki]),nominal_keyframe=base.frame_ref(rec[nominal]),ground_contact_point=pt,keyframe_method=km,point_method=pm,keyframe_reliability=kr,localization_status='estimated' if supported else 'uncertain' if pt is not None else 'unavailable',raw_takeoff_fit=f is not None)
        selected[name]=dict(signal=signal,fit=f)
        assert out[name]['keyframe']==base.frame_ref(rec[ki])
        if pt is not None:assert base.visible_person(rec[ki],meta) is not None and 0<=pt[0]<meta['width'] and 0<=pt[1]<meta['height']
        if hard and f is not None:assert f['delta_bic']>0
    return out,selected,candidates


def self_check():
    t=np.arange(91)/30.; y=np.maximum(0,t-1.5)
    _,f=select({'combined':scan(t,y)},True)
    assert f is not None and f['index']==45 and f['delta_bic']>0
    assert not scan(t,np.zeros(len(t)))
    assert not scan(t,np.full(len(t),np.nan))
    y[43:48]=np.nan; assert any(not f['boundary_observed'] for f in scan(t,y))
    _,f=select({'combined':[dict(index=1,delta_bic=-1)]},True);assert f is None
    _,f=select({'combined':[dict(index=1,delta_bic=-1)]},False);assert f is not None


def row(sid,family,scenario,seed,m,p,fit,label,elapsed,counts):
    target=label['keyframe']; k=p['keyframe']; pt=p['ground_contact_point']; gp=label['ground_contact_point']
    signed=None if family=='standing_proxy' else k['source_timestamp']-target['source_timestamp']
    err=None if gp is None or pt is None or family in ('standing_proxy','weak_foot_signal') else float(np.linalg.norm(np.array(pt)-gp))
    return dict(shot_id=sid,family=family,scenario=scenario,replicate=seed,method=m,keyframe_id=k['source_frame_id'],keyframe_error_s=None if signed is None else abs(signed),keyframe_signed_error_s=signed,keyframe_error_frames=None if signed is None else abs(k['source_frame_id']-target['source_frame_id']),ground_error_px=err,point_output=pt is not None,point_x=None if pt is None else pt[0],point_y=None if pt is None else pt[1],keyframe_method=p['keyframe_method'],point_method=p['point_method'],keyframe_reliability=p['keyframe_reliability'],raw_takeoff_fit=p['raw_takeoff_fit'],takeoff_delta_bic=None if fit is None else fit['delta_bic'],boundary_gap_s=None if fit is None else fit.get('boundary_gap_s'),candidate_count=counts,seconds=elapsed)


def summarize(rows):
    out=[]
    for group_type in ('family','scenario'):
        for group in dict.fromkeys(r[group_type] for r in rows):
            for method in METHODS:
                rr=[r for r in rows if r[group_type]==group and r['method']==method]
                if not rr:continue
                q=dict(group_type=group_type,group=group,method=method,cases=len(rr),distinct_shots=len({r['shot_id'] for r in rr}),raw_takeoff_fit_count=sum(r['raw_takeoff_fit'] for r in rr),keyframe_supported_count=sum(r['keyframe_reliability']=='supported' for r in rr),ground_point_outputs=sum(r['point_output'] for r in rr),seconds=sum(r['seconds'] for r in rr))
                for key in ('keyframe_error_s','keyframe_error_frames','ground_error_px'):
                    v=[r[key] for r in rr if r[key] is not None]
                    q.update({key+'_count':len(v),key+'_mean':float(np.mean(v)) if v else None,key+'_median':float(np.median(v)) if v else None,key+'_max':float(np.max(v)) if v else None})
                out.append(q)
    return out


def run(data,poses,out):
    if data['metadata']['source_video']!='session_01.mp4':raise ValueError('Development only')
    self_check();out.mkdir(parents=True,exist_ok=False)
    cal=base.calibrate(data);meta=data['metadata'];rows=[];details=[];start=perf_counter()
    for shot in data['shots']:
        sid=shot['info']['shot_id'];label=data['labels'][sid];pose=poses[sid];count=0;normal=None
        assert label['status']=='selected' and label['keyframe'] is not None and label['release'] is not None
        for family,scenario,seed,s,p,foot in gen.scenarios(shot,pose,label,meta):
            tic=perf_counter();old,diag=gen.estimate(s,p,meta,cal,foot);baseline=old['soft_hard'];bt=perf_counter()-tic
            prior.validate(dict.fromkeys(prior.MODES,baseline),s,p,meta)
            tic=perf_counter();preds,selected,candidates=direct(s,p,meta,foot);dt=perf_counter()-tic
            if family=='normal':normal=preds
            if scenario in ('all_ball_missing','anchor_missing','ball_release_gap'):
                assert preds==normal,(sid,scenario,'Direct prediction depends on ball/anchor')
            rows.append(row(sid,family,scenario,seed,'current_local',baseline,diag['soft_hard']['takeoff'].get(baseline['keyframe_method'].split('_change_point')[0]),label,bt,None))
            for m,pr in preds.items():rows.append(row(sid,family,scenario,seed,m,pr,selected[m]['fit'],label,dt,sum(map(len,candidates.values()))))
            ranked={k:sorted(v,key=lambda f:(-f['delta_bic'],f['index'])) for k,v in candidates.items()}
            details.append(dict(shot_id=sid,family=family,scenario=scenario,replicate=seed,predictions=dict(current_local=baseline,**preds),selected=selected,candidate_counts={k:len(v) for k,v in ranked.items()},candidates=ranked if family=='normal' else {k:v[:10] for k,v in ranked.items()},direct_shared_seconds=dt))
            count+=1
        print(f'Shot {sid:03d}: {count} scenarios passed',flush=True)
    summaries=summarize(rows)
    ref.csv_write(out/'comparison.csv',summaries);ref.csv_write(out/'per_shot.csv',rows)
    base.write(out/'predictions.json',details)
    base.write(out/'comparison.json',dict(metadata=meta,provenance=data['provenance'],annotation_sha256=data['annotation_sha256'],calibration_for_baseline_only=cal,methods=summaries,cases=len(details),prediction_count=len(rows),elapsed_seconds=perf_counter()-start))
    for q in summaries:
        if q['group_type']=='family':print(q['group'],q['method'],'key MAE',q['keyframe_error_s_mean'],'point MAE',q['ground_error_px_mean'],'fits',q['raw_takeoff_fit_count'],flush=True)
    print(f'PASS: {len(details)} cases x {len(METHODS)} methods. {out}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--development-run',type=Path,required=True);p.add_argument('--development-cache',type=Path,required=True);p.add_argument('--development-annotations',type=Path);p.add_argument('--pose-cache',type=Path,required=True);p.add_argument('--output',type=Path)
    args=p.parse_args()
    if base.read(args.development_run/'extraction_summary.json')['metadata']['source_video']!='session_01.mp4':p.error('Development only: session_01.mp4 required')
    data=base.load_inputs(args.development_run,args.development_cache,args.development_annotations);poses=base.load_pose_cache(args.pose_cache,data)
    out=args.output or Path(__file__).parent/'outputs'/'direct_pretakeoff'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');run(data,poses,out)
    base.write(out/'experiment.json',dict(source_video=data['metadata']['source_video'],pose_cache=str(args.pose_cache),pose_cache_sha256=hashlib.sha256(args.pose_cache.read_bytes()).hexdigest(),script_hashes={Path(m.__file__).name:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in (base,ref,prior,gen)},experiment_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),methods=METHODS,window_seconds=WINDOW,half_window_seconds=HALF,min_observations_each_side=3,feature_priority=['combined','bbox','ankle'],ranking='maximum delta BIC within first eligible signal; earliest on tie',gap_diagnostic_seconds=ref.CFG['max_gap'],fallback='nearest visible person frame to clip midpoint if no accepted hinge; no release reference',scope='Development cache only. Direct methods use neither release nor ball/anchor/action evidence. Baseline uses prior release-first calibration; no release output for direct methods. Weak/standing signals synthetic. Direct timing shared, baseline timing includes four prior policies; not a fair speed benchmark. No inference or PNG export.'))

if __name__=='__main__':main()
