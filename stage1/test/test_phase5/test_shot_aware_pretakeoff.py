#!/usr/bin/env python3
"""Development-only final pre-takeoff comparison. Existing caches, no inference.
Place beside the existing Phase 5 experiment scripts. D/E do not estimate release.
"""
import argparse
import hashlib
from datetime import datetime
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import numpy as np
import test_bic_generalization as gen
from test_bic_generalization import base, ref, prior
import test_full_clip_fitting as full
import test_gap_aware_fitting as gap
import test_direct_pretakeoff as direct
import test_jump_cycle as jump

METHODS=('current_local','full_multiple','mixed_full_release_local_takeoff','shot_aware_sliding','shot_aware_jump_cycle')
EPS=1e-9

def mixed(shot,pose,meta,cal,foot):
    """Only change release fitting; preserve original local takeoff."""
    d,w,_,_=base.extract_features(shot,pose,meta)
    scores=[full.transition(shot,d,'bbox'),full.transition(shot,w,'wrist')]
    anchor=shot['candidate'].get('closest_timestamp'); original=ref.fit_event; calls=0
    def replacement(t,y,center,kind,mode):
        nonlocal calls
        if kind=='takeoff':return original(t,y,center,kind,mode)
        f,_=full.fit(t,y,center,kind,'full_multiple',anchor if anchor is not None else t[-1],None,scores[calls]);calls+=1
        return f
    with patch.object(ref,'fit_event',replacement):pred,diag=gen.estimate(shot,pose,meta,cal,foot)
    assert calls==2
    return pred['soft_hard'],diag['soft_hard']

def evidence(shot,d,threshold):
    t=ref.timestamps(shot);anchor=shot['candidate'].get('closest_timestamp')
    geo=np.ones(len(t),bool) if anchor is None else ((t>=anchor-base.CONFIG['lookback']-EPS)&(t<=anchor-base.CONFIG['before_anchor']+EPS))
    action=np.zeros(len(t),bool);score=np.full(len(t),np.nan)
    for win in shot['action_windows']:
        q=win.get('MViTv2-S',{}).get('shooting_score')
        if q is None or not np.isfinite(q):continue
        covered=(t>=win['start_time']-EPS)&(t<=win['end_time']+EPS)
        score[covered]=np.fmax(score[covered],float(q))
        if q>=threshold:action|=covered
    ball=np.where(np.isfinite(d),np.where(d<=base.CONFIG['bbox_near'],2,0),1)
    return dict(t=t,anchor=anchor,geometry=geo,action=action,score=score,ball=ball)

def tier(ev,j):return (int(ev['geometry'][j]),int(ev['ball'][j]),int(ev['action'][j]))

def select(candidates,ev):
    """Hard BIC; geometry, ball state, action coverage, signal priority, BIC.
    No context-based rejection: lower tiers are retained as fallbacks.
    For cycles, best BIC per start suffices (context depends only on start).
    """
    best=None;count=0
    for priority,(signal,fs) in enumerate(candidates.items()):
        for f in fs:
            if not f['delta_bic']>0:continue
            j=f['index'];count+=1;rank=(*tier(ev,j),-priority,f['delta_bic'],-j)
            if best is None or rank>best[0]:best=(rank,signal,f)
    return (None,None,count) if best is None else (best[1],best[2],count)

def output(shot,meta,bp,pp,ev,signal,f,model):
    t=ev['t'];rec=shot['records'];visible=[j for j,p in enumerate(bp) if p is not None]
    if f is not None:
        nominal=f['index'];earlier=[j for j in visible if j<=nominal];ki=earlier[-1] if earlier else nominal
        km=signal+'_'+model if ki==nominal and bp[ki] is not None else 'earlier_visible_person_proxy' if earlier else 'boundary_frame_proxy'
    else:
        ap=base.action_peak(shot);target=ap if ap is not None else (t[0]+t[-1])/2
        nominal=max(visible or list(range(len(t))),key=lambda j:(*tier(ev,j),-abs(t[j]-target),-j));ki=nominal
        km='shot_context_visible_proxy' if visible else 'shot_context_frame_proxy'
    pt=pm=None
    if bp[ki] is not None:
        if pp[ki] is not None and all(0<=v<m for v,m in zip(pp[ki],(meta['width'],meta['height']))):pt=pp[ki];pm='ankle_x_bbox_y'
        else:pt=bp[ki];pm='bbox_bottom_center'
    supported=bool(f and f['boundary_observed'] and f['boundary_gap_s'] is not None and f['boundary_gap_s']<=ref.CFG['max_gap']+EPS and ki==nominal and pt is not None and ev['geometry'][nominal])
    return dict(keyframe=base.frame_ref(rec[ki]),nominal_keyframe=base.frame_ref(rec[nominal]),ground_contact_point=pt,keyframe_method=km,point_method=pm,keyframe_reliability='supported' if supported else 'uncertain' if pt is not None else 'unavailable',localization_status='estimated' if supported else 'uncertain' if pt is not None else 'unavailable',raw_takeoff_fit=f is not None)

def shot_aware(shot,pose,meta,foot,threshold):
    b,a,c=ref.foot_signals(shot,pose,meta) if foot is None else foot
    d,_,bp,pp=base.extract_features(shot,pose,meta);ev=evidence(shot,d,threshold);t=ev['t'];signals={'combined':c,'bbox':b,'ankle':a}
    preds={};diags={};times={}
    for m in METHODS[3:]:
        tic=perf_counter()
        candidates={s:direct.scan(t,y) for s,y in signals.items()} if m=='shot_aware_sliding' else {s:jump.scan(t,y)[3]['complete_linear'] for s,y in signals.items()}
        signal,f,count=select(candidates,ev);p=output(shot,meta,bp,pp,ev,signal,f,m);preds[m]=p
        j=p['nominal_keyframe']['clip_frame_id'];score=ev['score'][j]
        diags[m]=dict(signal=signal,fit=f,positive_start_count=count,geometry_anchor=ev['anchor'],geometry_in_range=bool(ev['geometry'][j]),ball_state=['far','unknown','near'][ev['ball'][j]],action_supported=bool(ev['action'][j]),action_score=None if not np.isfinite(score) else float(score),landing_frame=None if not f or f.get('landing_index') is None else base.frame_ref(shot['records'][f['landing_index']]),top_candidates={s:sorted((v for v in fs if v['delta_bic']>0),key=lambda v:(*tier(ev,v['index']),v['delta_bic'],-v['index']),reverse=True)[:5] for s,fs in candidates.items()})
        times[m]=perf_counter()-tic
    return preds,diags,times

def validate(p,shot,pose,meta):
    for k in ('keyframe','nominal_keyframe','release'):
        if k in p:
            f=p[k];assert f==base.frame_ref(shot['records'][f['clip_frame_id']])
    pt=p['ground_contact_point'];j=p['keyframe']['clip_frame_id']
    if pt is not None:
        assert base.visible_person(shot['records'][j],meta) is not None and 0<=pt[0]<meta['width'] and 0<=pt[1]<meta['height']
        if p['point_method']=='ankle_x_bbox_y':assert pose[j] is not None
    if all(base.visible_person(r,meta) is None for r in shot['records']):assert pt is None
    if 'release' in p:assert p['keyframe']['source_timestamp']<=p['release']['source_timestamp']

def cases(shot,pose,label,meta,normal_only):
    for item in gen.scenarios(shot,pose,label,meta):
        if not normal_only or item[0]=='normal':yield item
    if not normal_only:
        for name,drop_anchor in [('action_missing',False),('action_and_anchor_missing',True)]:
            c=dict(shot['candidate'],action_peak_times=[],action_event_ids=[])
            if drop_anchor:c.update(closest_timestamp=None,closest_frame_id=None,geometry_event_id=None)
            yield 'shot_evidence_masking',name,0,dict(shot,candidate=c,action_windows=[]),pose,None

def self_check():
    ev=dict(geometry=np.array([0,1,1,1,1]),ball=np.array([2,0,2,2,2]),action=np.array([1,1,0,1,1]))
    cs={'combined':[dict(index=0,delta_bic=100),dict(index=1,delta_bic=80),dict(index=2,delta_bic=70),dict(index=3,delta_bic=1),dict(index=4,delta_bic=-1)],'bbox':[dict(index=3,delta_bic=100)]}
    s,f,n=select(cs,ev);assert (s,f['index'],n)==('combined',3,5)
    assert select({'combined':[dict(index=1,delta_bic=0)]},ev)==(None,None,0)
    assert select({},ev)==(None,None,0)

def summarize(rows):
    with patch.object(direct,'METHODS',METHODS):out=direct.summarize(rows)
    for q in out:
        rr=[r for r in rows if r['method']==q['method'] and r[q['group_type']]==q['group']]
        q['within_two_frames']=sum(r['keyframe_error_frames'] is not None and r['keyframe_error_frames']<=2 for r in rr)
    return out

def run(data,poses,out,threshold,normal_only=False):
    if data['metadata']['source_video']!='session_01.mp4':raise ValueError('Development only')
    self_check();out.mkdir(parents=True,exist_ok=False);cal=base.calibrate(data);meta=data['metadata'];rows=[];details=[];start=perf_counter()
    for shot in data['shots']:
        sid=shot['info']['shot_id'];label=data['labels'][sid];pose=poses[sid];count=0
        assert label['status']=='selected' and label['keyframe'] is not None and label['release'] is not None
        for family,scenario,seed,s,p,foot in cases(shot,pose,label,meta,normal_only):
            tic=perf_counter();old,diag=gen.estimate(s,p,meta,cal,foot);a=old['soft_hard'];ad=diag['soft_hard'];at=perf_counter()-tic
            tic=perf_counter();b,bd,_=gap.estimate(s,p,meta,cal,'full_multiple',foot=foot);bt=perf_counter()-tic
            tic=perf_counter();c,cd=mixed(s,p,meta,cal,foot);ct=perf_counter()-tic
            assert all(b[k]==c[k] for k in ('release','release_method','release_reliability'))
            new,nd,nt=shot_aware(s,p,meta,foot,threshold)
            predictions=dict(zip(METHODS[:3],(a,b,c)));predictions.update(new)
            diagnostics={METHODS[0]:ad,METHODS[1]:bd,METHODS[2]:cd,**nd};times=dict(zip(METHODS[:3],(at,bt,ct)));times.update(nt)
            for m,pr in predictions.items():
                validate(pr,s,p,meta);dg=diagnostics[m];fit=dg.get('fit') if m in new else dg['takeoff'].get(pr['keyframe_method'].split('_change_point')[0])
                row=direct.row(sid,family,scenario,seed,m,pr,fit,label,times[m],dg.get('positive_start_count'))
                row.update(release_frame_id=pr.get('release',{}).get('source_frame_id'),release_error_s=None if 'release' not in pr else abs(pr['release']['source_timestamp']-label['release']['source_timestamp']),landing_frame_id=None if not dg.get('landing_frame') else dg['landing_frame']['source_frame_id'],airborne_duration_s=None if fit is None else fit.get('airborne_duration_s'),geometry_in_range=dg.get('geometry_in_range'),ball_state=dg.get('ball_state'),action_supported=dg.get('action_supported'));rows.append(row)
            details.append(dict(shot_id=sid,family=family,scenario=scenario,replicate=seed,predictions=predictions,diagnostics=diagnostics));count+=1
        print(f'Shot {sid:03d}: {count} scenarios passed; elapsed {perf_counter()-start:.1f}s',flush=True)
    summary=summarize(rows)
    with patch.object(gen,'POLICIES',dict.fromkeys(METHODS)):
        pairs=gen.paired(rows);paired=gen.pair_summary(pairs)
    for filename,records in [('comparison.csv',summary),('per_shot.csv',rows),('paired_summary.csv',paired),('paired_per_shot.csv',pairs)]:ref.csv_write(out/filename,records)
    base.write(out/'predictions.json',details);base.write(out/'comparison.json',dict(metadata=meta,provenance=data['provenance'],annotation_sha256=data['annotation_sha256'],calibration_for_abc_only=cal,cases=len(details),prediction_count=len(rows),methods=summary,paired=paired,elapsed_seconds=perf_counter()-start))
    for q in summary:
        if q['group_type']=='family':print(q['group'],q['method'],'key MAE',q['keyframe_error_s_mean'],'point MAE',q['ground_error_px_mean'],'fits',q['raw_takeoff_fit_count'],flush=True)
    print(f'PASS: {len(details)} cases x {len(METHODS)} methods. {out}',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--development-run',type=Path,required=True);p.add_argument('--development-cache',type=Path,required=True);p.add_argument('--development-annotations',type=Path);p.add_argument('--pose-cache',type=Path,required=True);p.add_argument('--output',type=Path);p.add_argument('--normal-only',action='store_true');args=p.parse_args()
    if base.read(args.development_run/'extraction_summary.json')['metadata']['source_video']!='session_01.mp4':p.error('Development only: session_01.mp4 required')
    data=base.load_inputs(args.development_run,args.development_cache,args.development_annotations);poses=base.load_pose_cache(args.pose_cache,data)
    threshold=float(base.read(args.development_cache/'shot_candidates.json')['configuration']['shooting_threshold'])
    out=args.output or Path(__file__).parent/'outputs'/'shot_aware_pretakeoff'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');run(data,poses,out,threshold,args.normal_only)
    base.write(out/'experiment.json',dict(source_video=data['metadata']['source_video'],pose_cache=str(args.pose_cache),pose_cache_sha256=hashlib.sha256(args.pose_cache.read_bytes()).hexdigest(),script_hashes={Path(m.__file__).name:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in (base,ref,prior,gen,full,gap,direct,jump)},experiment_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),methods=METHODS,normal_only=args.normal_only,shooting_threshold_from_phase4=threshold,base_config=base.CONFIG,refinement_config=ref.CFG,ranking='Hard BIC; geometry interval, ball proximity (near > unknown > far), positive action window coverage, combined > bbox > ankle, delta BIC, earliest tie. Complete linear cycles use best delta per start; no duration constraint. Gaps diagnostic only in D/E. No release estimate or annotation offsets in D/E.',scope='Development cache only. A/B/C reuse calibration fallback from development labels. Synthetic perturbations of same 14 shots, not independent test videos. No inference or PNG export. Weak/standing proxies not real footage. Phase 4 evidence retained except explicitly masked.'))

if __name__=='__main__':main()
