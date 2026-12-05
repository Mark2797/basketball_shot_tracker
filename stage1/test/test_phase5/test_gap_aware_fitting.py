#!/usr/bin/env python3
"""Gap-aware full-clip fitting experiment. Keep test_full_clip_fitting.py
and its dependencies beside this script. Development-only, cached poses."""
import argparse
import hashlib
from datetime import datetime
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import numpy as np
import test_full_clip_fitting as full
from test_full_clip_fitting import base, ref, prior, gen, EPS, SHIFTS, MIN_SEGMENT, EXPANDED, transition

METHODS=('current_local','full_multiple','gap_aware_full','hybrid_full_local')
MAX_GAP=ref.CFG['max_gap']


def observation_blocks(t,y):
    """Split finite observations at source-time gaps, preserving indices."""
    ix=np.flatnonzero(np.isfinite(y))
    return np.split(ix,np.flatnonzero(np.diff(t[ix])>MAX_GAP+EPS)+1) if len(ix) else []


def gap_fit(t,y,center,kind,cutoff,release_time,score):
    """DP/BIC independently per observed block; no bridging gaps."""
    ranked=[];blocks=[]
    for ix in observation_blocks(t,y):
        masked=np.full(len(y),np.nan);masked[ix]=y[ix]
        local_score=None
        if score is not None:
            local_score=np.full(len(score),np.nan);local_score[ix]=score[ix]
        f,d=full.fit(t,masked,center,kind,'full_multiple',cutoff,release_time,local_score)
        seg=d['segmentation']
        blocks.append(dict(start=int(ix[0]),end=int(ix[-1]),observations=len(ix),segment_count=None if seg is None else seg['segment_count'],breaks=[] if seg is None else seg['breaks'],eligible_count=d['eligible_count']))
        if f is None:continue
        assert f['max_observed_gap_s']<=MAX_GAP+EPS
        assert ix[0]<=f['support'][0]<=f['index']<=f['support'][1]<=ix[-1]
        tau=t[f['index']]
        if kind=='release':
            valid=np.flatnonzero(np.isfinite(local_score)&(t>=tau-EPS)&(t<=t[f['outgoing_end']]+EPS))
            if not len(valid):continue
            rank=(float(np.max(local_score[valid])),f['delta_bic'],tau)
        else:rank=(-max(0.,release_time-t[f['outgoing_end']]),tau,f['delta_bic'])
        ranked.append((rank,f))
    chosen=max(ranked,key=lambda z:z[0])[1] if ranked else None
    return chosen,dict(blocks=blocks,eligible_blocks=len(ranked),route='gap_aware' if chosen is not None else 'no_gap_fit',chosen=chosen)


def fit(t,y,center,kind,method,cutoff,release_time,score):
    if method in ('current_local','full_multiple'):
        f,d=full.fit(t,y,center,kind,method,cutoff,release_time,score)
        return f,dict(route=method,chosen=f)
    f,d=gap_fit(t,y,center,kind,cutoff,release_time,score)
    if method=='hybrid_full_local' and (f is None or ref.reliability(f,'physical_ls')!='supported'):
        local_cutoff=(t[center]+ref.CFG['release_search_after'] if center is not None else -np.inf) if kind=='release' else cutoff
        local,_=full.fit(t,y,center,kind,'current_local',local_cutoff,release_time,score)
        d['local_candidate']=local
        if local is not None and (f is None or ref.reliability(local,'physical_ls')=='supported'):
            f=local;d['route']='local_fallback'
    d['chosen']=f
    return f,d


def estimate(shot,pose,meta,cal,method,rs=0.,ks=0.,foot=None):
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
            cutoff=(anchor if anchor is not None else t[-1]) if method!='current_local' else (t[center]+ref.CFG['release_search_after'] if center is not None else -np.inf)
            release_time=None
        else:
            release_time=t[original] if original is not None else -np.inf;cutoff=release_time
        key=(kind,id(y),None if method in ('full_multiple','gap_aware_full') else center,cutoff)
        if key not in memo:memo[key]=fit(t,y,center,kind,method,cutoff,release_time,score)
        f,diag=memo[key];diagnostics.append(dict(kind=kind,original_center=original,fitting_center=center,**diag))
        return f
    with patch.object(ref,'fit_event',replacement):
        predictions,fits=gen.estimate(shot,pose,meta,cal,foot)
    assert release_calls==2
    return predictions['soft_hard'],fits['soft_hard'],diagnostics


def self_check():
    full.self_check()
    t=np.arange(60)/30.;y=np.zeros(60);y[15:30]=np.nan
    assert [len(x) for x in observation_blocks(t,y)]==[15,30]
    assert not observation_blocks(t,np.full(60,np.nan))
    y[30:]=1.
    f,d=gap_fit(t,y,None,'takeoff',t[-1],t[-1],None)
    assert f is None and len(d['blocks'])==2
    y[30:]=np.maximum(0,t[30:]-1.4)
    f,d=gap_fit(t,y,None,'takeoff',t[-1],t[-1],None)
    assert f is not None and abs(t[f['index']]-1.4)<.11 and f['support'][0]>=30
    y=np.full(60,np.nan);y[::3]=0
    assert len(observation_blocks(t,y))==1


def run(data,poses,out):
    if data['metadata']['source_video']!='session_01.mp4':raise ValueError('Development only')
    self_check();out.mkdir(parents=True,exist_ok=False)
    cal=base.calibrate(data);meta=data['metadata'];rows=[];details=[];start=perf_counter()
    for shot in data['shots']:
        sid=shot['info']['shot_id'];label=data['labels'][sid];pose=poses[sid];count=0;normal=None
        assert label['status']=='selected' and label['release'] is not None and label['keyframe'] is not None
        for family,scenario,seed,s,p,foot in gen.scenarios(shot,pose,label,meta):
            specs=[(family,scenario,0.,0.)]
            if family=='normal':
                specs += [('release_reference_shift',f'release_{x:+.2f}s',x,0.) for x in SHIFTS]
                specs += [('takeoff_reference_shift',f'takeoff_{x:+.2f}s',0.,x) for x in SHIFTS]
            for fam,sc,rs,ks in specs:
                preds={};diags={}
                for m in METHODS:
                    tic=perf_counter();pr,fit,diag=estimate(s,p,meta,cal,m,rs,ks,foot);elapsed=perf_counter()-tic
                    prior.validate(dict.fromkeys(prior.MODES,pr),s,p,meta)
                    preds[m]=pr;diags[m]=diag
                    rows.append(dict(**gen.row_for(sid,fam,sc,seed,m,pr,fit,label),seconds=elapsed,release_shift_s=rs,takeoff_shift_s=ks))
                if not rs and not ks:
                    old,_=gen.estimate(s,p,meta,cal,foot)
                    assert preds['current_local']==old['soft_hard'],(sid,sc,'local baseline parity')
                    if family in ('normal','masking'):
                        old,_=full.estimate(s,p,meta,cal,'full_multiple')
                        assert preds['full_multiple']==old,(sid,sc,'full baseline parity')
                    if fam=='normal':normal=preds
                else:
                    for m in ('full_multiple','gap_aware_full'):
                        assert preds[m]==normal[m],(sid,sc,m,'reference invariance')
                details.append(dict(shot_id=sid,family=fam,scenario=sc,replicate=seed,predictions=preds,diagnostics=diags));count+=1
        print(f'Shot {sid:03d}: {count} cases passed',flush=True)
    summaries=gen.summary(rows)
    for q in summaries:
        rr=[r for r in rows if r['method']==q['method'] and (r['family'] if q['group_type']=='family' else r['scenario'])==q['group']]
        q['seconds']=sum(r['seconds'] for r in rr)
    with patch.object(gen,'POLICIES',dict.fromkeys(METHODS)):
        pairs=gen.paired(rows);ps=gen.pair_summary(pairs)
    for name,values in [('comparison.csv',summaries),('per_shot.csv',rows),('paired_summary.csv',ps),('paired_per_shot.csv',pairs)]:ref.csv_write(out/name,values)
    base.write(out/'predictions.json',details)
    base.write(out/'comparison.json',dict(metadata=meta,provenance=data['provenance'],annotation_sha256=data['annotation_sha256'],calibration=cal,methods=summaries,paired=ps,cases=len(details),prediction_count=len(rows),elapsed_seconds=perf_counter()-start))
    for q in summaries:
        if q['group_type']=='family':print(q['group'],q['method'],q['release_mae_s'],q['keyframe_mae_s'],q['ground_mae_px'],q['raw_takeoff_fit_count'],flush=True)
    print(f'PASS: {len(details)} cases x {len(METHODS)} methods. {out}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--development-run',type=Path,required=True);p.add_argument('--development-cache',type=Path,required=True);p.add_argument('--development-annotations',type=Path);p.add_argument('--pose-cache',type=Path,required=True);p.add_argument('--output',type=Path);args=p.parse_args()
    if base.read(args.development_run/'extraction_summary.json')['metadata']['source_video']!='session_01.mp4':p.error('Development only: session_01.mp4 required')
    data=base.load_inputs(args.development_run,args.development_cache,args.development_annotations);poses=base.load_pose_cache(args.pose_cache,data)
    out=args.output or Path(__file__).parent/'outputs'/'gap_aware_fitting'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');run(data,poses,out)
    base.write(out/'experiment.json',dict(source_video=data['metadata']['source_video'],pose_cache=str(args.pose_cache),pose_cache_sha256=hashlib.sha256(args.pose_cache.read_bytes()).hexdigest(),script_hashes={Path(m.__file__).name:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in (base,ref,prior,gen,full)},methods=METHODS,base_config=base.CONFIG,refinement_config=ref.CFG,max_gap_seconds=MAX_GAP,min_independent_segment_observations=MIN_SEGMENT,reference_shifts_seconds=SHIFTS,scope='Cached development only. Gap-aware fits use independent observed blocks; hybrid uses local LS for missing or unsupported global fit. Original coarse scorer and event ranking retained. Reference shifts only change fitting centers. Weak and standing tests are synthetic signals, not footage. No inference or PNG export.'))

if __name__=='__main__':main()
