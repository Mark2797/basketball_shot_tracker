#!/usr/bin/env python3
"""Development-only comparison of independent release/takeoff BIC policies.
Requires the latest test_keyframe_refinement.py, development-only
 test_shot_keyframe_models.py and test_bic_selection.py alongside this file.
No inference, no new dependencies, no PNG export. Synthetic foot signals are
NOT real standing-shot or weak-jump footage. All timestamps remain original.
"""
import argparse
import hashlib
from datetime import datetime
from pathlib import Path
from time import perf_counter
from itertools import combinations
import numpy as np
import test_shot_keyframe_models as base
import test_keyframe_refinement as ref
import test_bic_selection as prior

POLICIES = {'soft_soft': ('physical_ls','physical_ls'), 'soft_hard': ('physical_ls','bic'),
            'hard_soft': ('bic','physical_ls'), 'hard_hard': ('bic','bic')}
# Stress settings, not estimator hyperparameters.
SEEDS=(0,1,2); NOISE=(.01,.03); STRIDES=(2,3)
WEAK=(.5,.2); FOOT_NOISE=.01; STANDING_NOISE=(.005,.015)


def estimate(shot,pose,meta,cal,foot_override=None):
    """Reuse local physical LS and existing fallback policy. Only BIC routing varies."""
    t=ref.timestamps(shot); rec=shot['records']
    d,w,bp,pp=base.extract_features(shot,pose,meta)
    b,a,c=ref.foot_signals(shot,pose,meta) if foot_override is None else foot_override
    bi=ref.coarse(shot,d,base.CONFIG['bbox_near'],base.CONFIG['bbox_far'])
    wi=ref.coarse(shot,w,base.CONFIG['wrist_near'],base.CONFIG['wrist_far'])
    anchor=shot['candidate'].get('closest_timestamp'); action=base.action_peak(shot)
    bf=ref.fit_event(t,d,bi,'release','physical_ls')
    wf=ref.fit_event(t,w,bi if bi is not None else wi,'release','physical_ls')
    out={}; diagnostics={}
    for rmode in ('physical_ls','bic'):
        chosen=bf if ref.select_fit(bf,rmode) else wf if ref.select_fit(wf,rmode) else None
        rm='bbox_change_point' if chosen is bf and chosen is not None else 'wrist_change_point' if chosen is not None else 'unavailable'
        ri=chosen['index'] if chosen else None; raw_r=ri is not None; rr=ref.reliability(chosen,rmode)
        if ri is None:
            if bi is not None: ri=bi; rm='bbox_transition_peak'
            elif wi is not None: ri=wi; rm='wrist_transition_peak'
            elif anchor is not None: ri=base.closest(t,anchor-cal['anchor_to_release']); rm='geometry_anchor_offset_fallback'
            elif action is not None: ri=base.closest(t,action); rm='action_peak_proxy'
            else: ri=base.closest(t,(t[0]+t[-1])/2); rm='clip_midpoint_proxy'
        fits={name:ref.fit_event(t,y,ri,'takeoff','physical_ls') for name,y in [('combined',c),('bbox',b),('ankle',a)]}
        for name,(rp,kp) in POLICIES.items():
            if rp!=rmode: continue
            method=next((s for s,f in fits.items() if ref.select_fit(f,kp)),None)
            tf=fits[method] if method else None; ki=tf['index'] if tf else None
            kr=ref.reliability(tf,kp); km=method+'_change_point' if method else 'unavailable'
            if rr!='supported': kr='uncertain'
            if ki is None or ki>ri or bp[ki] is None:
                limit=ri if ki is None or ki>ri else ki
                earlier=[j for j in range(limit+1) if bp[j] is not None]
                if earlier: ki=earlier[-1]; km='earlier_visible_person_proxy'; kr='uncertain'
                else: ki=ri; km='release_frame_proxy'; kr='unavailable'
            pt=None; pm=None
            if bp[ki] is not None:
                if pp[ki] is not None and all(0<=v<m for v,m in zip(pp[ki],(meta['width'],meta['height']))): pt=pp[ki]; pm='ankle_x_bbox_y'
                else: pt=bp[ki]; pm='bbox_bottom_center'
            out[name]=dict(release=base.frame_ref(rec[ri]),nominal_keyframe=base.frame_ref(rec[ki]),keyframe=base.frame_ref(rec[ki]),
                ground_contact_point=pt,release_method=rm,keyframe_method=km,point_method=pm,release_reliability=rr,keyframe_reliability=kr,
                localization_status='unavailable' if pt is None else 'estimated' if kr=='supported' else 'uncertain',raw_release_fit=raw_r,raw_takeoff_fit=tf is not None,
                person_observation_gap_s=None if pt is None else float(t[ri]-t[ki]))
            diagnostics[name]=dict(bbox_release=bf,wrist_release=wf,takeoff=fits,
                selected_release_delta_bic=None if chosen is None else chosen['delta_bic'],selected_takeoff_delta_bic=None if tf is None else tf['delta_bic'])
    return out,diagnostics


def rng_for(sid,seed,stream): return np.random.default_rng(np.random.SeedSequence([sid,seed,stream]))


def noisy(shot,pose,meta,seed,level,bbox_noise,pose_noise):
    """Independent Gaussian translation of boxes and/or keypoint jitter.
    Sigma is fraction of original person height; box size is kept except at
    clipping boundaries. Do not invent detections or raise keypoint confidence.
    """
    sid=shot['info']['shot_id']; rb=rng_for(sid,seed,10); rp=rng_for(sid,seed,20)
    hs=[p[3]-p[1] for r in shot['records'] if (p:=base.box(r['person'])) is not None]
    median=float(np.median(hs)) if hs else 1.; bounds=np.array([meta['width'],meta['height']])
    records=[]; poses=[]
    for r,k in zip(shot['records'],pose):
        p=base.box(r['person']); h=float(p[3]-p[1]) if p is not None else median; r2=dict(r)
        for obj in ('person','ball'):
            shift=rb.normal(0,level*h,2); box=base.box(r[obj])
            if bbox_noise and box is not None:
                q=np.clip(box+np.tile(shift,2),0,np.tile(bounds,2))
                r2[obj]=dict(r[obj],bbox=q.tolist()) if np.all(q[2:]>q[:2]) else None
        eps=rp.normal(0,level*h,(17,2))
        if k is not None and pose_noise:
            q=np.array(k,dtype=float); valid=(q[:,2]>0)&np.isfinite(q).all(axis=1)
            q[valid,:2]+=eps[valid]; invalid=valid & ~np.all((q[:,:2]>=0)&(q[:,:2]<bounds),axis=1)
            q[invalid]=0; k=q.tolist()
        records.append(r2); poses.append(k if base.box(r2['person']) is not None else None)
    return dict(shot,records=records),poses


def subsample(shot,pose,stride,phase):
    """Observation-rate test, not lower-FPS video re-inference."""
    keep=[i%stride==phase for i in range(len(pose))]
    records=[r if keep[i] else dict(r,person=None,ball=None) for i,r in enumerate(shot['records'])]
    return dict(shot,records=records),[p if keep[i] else None for i,p in enumerate(pose)]


def synthetic_foot(shot,pose,meta,seed,amplitude,sigma):
    """Change only takeoff signals; preserve release evidence and original pixels.
    amplitude=0 gives flat latent signal plus noise, with no true change point.
    """
    sid=shot['info']['shot_id']; b,a,_=ref.foot_signals(shot,pose,meta); signals=[]
    for j,y in enumerate((b,a)):
        y=y.copy(); valid=np.isfinite(y)
        if valid.any():
            center=float(np.median(y[valid])); eps=rng_for(sid,seed,30+j).normal(0,sigma,len(y))
            y[valid]=center+amplitude*(y[valid]-center)+eps[valid]
        signals.append(y)
    b,a=signals; paired=np.isfinite(a)&np.isfinite(b); c=np.full(len(b),np.nan)
    if paired.any(): c[paired]=(b[paired]+a[paired]-np.median(a[paired]-b[paired]))/2
    return b,a,c


def scenarios(shot,pose,label,meta):
    for name,s,p in prior.cases(shot,pose,label): yield ('normal' if name=='normal' else 'masking'),name,0,s,p,None
    for level in NOISE:
        for seed in SEEDS:
            for kind,b,p in [('bbox_noise',True,False),('pose_noise',False,True),('joint_noise',True,True)]:
                s,k=noisy(shot,pose,meta,seed,level,b,p); yield 'coordinate_noise',f'{kind}_{level:.2f}',seed,s,k,None
    for stride in STRIDES:
        for phase in range(stride):
            s,p=subsample(shot,pose,stride,phase); yield 'subsampling',f'every_{stride}th_observation',phase,s,p,None
    for amplitude in WEAK:
        for seed in SEEDS: yield 'weak_foot_signal',f'amplitude_{amplitude:.1f}_noise_{FOOT_NOISE:.3f}',seed,shot,pose,synthetic_foot(shot,pose,meta,seed,amplitude,FOOT_NOISE)
    for sigma in STANDING_NOISE:
        for seed in SEEDS: yield 'standing_proxy',f'flat_foot_noise_{sigma:.3f}',seed,shot,pose,synthetic_foot(shot,pose,meta,seed,0.,sigma)


def validate(preds,shot,pose,meta):
    # Reuse exact previous consistency checks by passing identical LS/soft outputs.
    prior.validate({'ls_only':preds['soft_soft'],'ls_soft_bic':preds['soft_soft'],'bic_model_selection':preds['hard_hard']},shot,pose,meta)
    prior.validate({'ls_only':preds['soft_hard'],'ls_soft_bic':preds['soft_hard'],'bic_model_selection':preds['hard_soft']},shot,pose,meta)
    for x,y in [('soft_soft','soft_hard'),('hard_soft','hard_hard')]:
        assert preds[x]['release']==preds[y]['release'] and preds[x]['release_method']==preds[y]['release_method'], 'Takeoff policy changed release'


def row_for(sid,family,scenario,seed,name,p,diag,label):
    target=dict(label)
    # No real standing takeoff label; no physical position accuracy from
    # synthetic signals paired with original unmodified coordinates.
    if family=='standing_proxy': target['keyframe']=None
    if family in ('standing_proxy','weak_foot_signal'): target['ground_contact_point']=None
    return dict(family=family,scenario=scenario,replicate=seed,**ref.row(sid,name,p,target),
        release_frame_id=p['release']['source_frame_id'],keyframe_id=p['keyframe']['source_frame_id'],
        point_x=None if p['ground_contact_point'] is None else p['ground_contact_point'][0],point_y=None if p['ground_contact_point'] is None else p['ground_contact_point'][1],
        point_output=p['ground_contact_point'] is not None,release_delta_bic=diag['selected_release_delta_bic'],takeoff_delta_bic=diag['selected_takeoff_delta_bic'],
        release_to_keyframe_s=p['release']['source_timestamp']-p['keyframe']['source_timestamp'])


def mean(values): return float(np.mean(values)) if values else None


def summary(rows):
    out=[]
    for group_type,key in [('family','family'),('scenario','scenario')]:
        for group in dict.fromkeys(r[key] for r in rows):
            rr=[r for r in rows if r[key]==group]
            for s in ref.summarize(rr):
                m=[r for r in rr if r['method']==s['method']]
                out.append(dict(group_type=group_type,group=group,**s,distinct_shots=len({r['shot_id'] for r in m}),ground_point_outputs=sum(r['point_output'] for r in m),
                    release_frame_outputs=len(m),shot_frame_outputs=len(m),takeoff_fit_rate=sum(r['raw_takeoff_fit'] for r in m)/len(m),mean_release_to_keyframe_s=mean([r['release_to_keyframe_s'] for r in m])))
    return out


def paired(rows):
    groups={}
    for r in rows: groups.setdefault((r['family'],r['scenario'],r['shot_id'],r['replicate']),{})[r['method']]=r
    out=[]
    for (fam,sc,sid,seed),g in groups.items():
        for x,y in combinations(POLICIES,2):
            a,b=g[x],g[y]; q=dict(family=fam,scenario=sc,shot_id=sid,replicate=seed,method_a=x,method_b=y,
                release_changed=a['release_frame_id']!=b['release_frame_id'],keyframe_changed=a['keyframe_id']!=b['keyframe_id'],ground_changed=(a['point_x'],a['point_y'])!=(b['point_x'],b['point_y']))
            for e in ('release_error_s','keyframe_error_s','ground_error_px'): q['a_'+e]=a[e]; q['b_'+e]=b[e]
            out.append(q)
    return out


def pair_summary(rows):
    out=[]
    for fam in dict.fromkeys(r['family'] for r in rows):
        for x,y in combinations(POLICIES,2):
            rr=[r for r in rows if r['family']==fam and r['method_a']==x and r['method_b']==y]
            q=dict(family=fam,method_a=x,method_b=y,cases=len(rr),**{k:sum(r[k] for r in rr) for k in ('release_changed','keyframe_changed','ground_changed')})
            for e in ('release_error_s','keyframe_error_s','ground_error_px'):
                pairs=[(r['a_'+e],r['b_'+e]) for r in rr if r['a_'+e] is not None and r['b_'+e] is not None]
                q.update({e+'_common':len(pairs),e+'_a_only':sum(r['a_'+e] is not None and r['b_'+e] is None for r in rr),e+'_b_only':sum(r['b_'+e] is not None and r['a_'+e] is None for r in rr),e+'_a_mean':mean([a for a,b in pairs]),e+'_b_mean':mean([b for a,b in pairs]),e+'_b_better':sum(b<a-1e-9 for a,b in pairs),e+'_b_worse':sum(b>a+1e-9 for a,b in pairs),e+'_tie':sum(abs(a-b)<=1e-9 for a,b in pairs)})
                by_shot={}
                for r in rr:
                    a,b=r['a_'+e],r['b_'+e]
                    if a is not None and b is not None: by_shot.setdefault(r['shot_id'],[]).append(b-a)
                q[e+'_shot_balanced_delta_b_minus_a']=mean([mean(v) for v in by_shot.values()])
            out.append(q)
    return out


def run(data,poses,out):
    if data['metadata']['source_video']!='session_01.mp4': raise ValueError('Development only')
    ref.self_check(); cal=base.calibrate(data); meta=data['metadata']; rows=[]; predictions=[]; start=perf_counter()
    out.mkdir(parents=True,exist_ok=False)
    for shot in data['shots']:
        sid=shot['info']['shot_id']; label=data['labels'][sid]; pose=poses[sid]; count=0
        if label['status']!='selected' or label['release'] is None or label['keyframe'] is None: raise ValueError('Manual labels required')
        for fam,sc,seed,s,p,foot in scenarios(shot,pose,label,meta):
            preds,diag=estimate(s,p,meta,cal,foot); validate(preds,s,p,meta)
            if fam in ('normal','masking'):
                old,_=ref.evaluate_shot(s,p,meta,cal)
                assert preds['soft_soft']==old['physical_ls'], (sid,sc,'soft parity')
                assert preds['hard_hard']==old['bic'], (sid,sc,'hard parity')
            for name,pr in preds.items(): rows.append(row_for(sid,fam,sc,seed,name,pr,diag[name],label))
            predictions.append(dict(shot_id=sid,family=fam,scenario=sc,replicate=seed,predictions=preds,fits=diag)); count+=1
        print(f'Shot {sid:03d}: {count} cases passed; previous policy parity passed',flush=True)
    summaries=summary(rows); pairs=paired(rows); ps=pair_summary(pairs)
    for file,values in [('comparison.csv',summaries),('per_shot.csv',rows),('paired_summary.csv',ps),('paired_per_shot.csv',pairs)]: ref.csv_write(out/file,values)
    base.write(out/'predictions.json',predictions)
    base.write(out/'comparison.json',dict(metadata=meta,provenance=data['provenance'],annotation_sha256=data['annotation_sha256'],calibration=cal,methods=summaries,paired=ps,elapsed_seconds=perf_counter()-start))
    for s in summaries:
        if s['group_type']=='family': print(f"{s['group']:20} {s['method']:10} release={s['release_mae_s']} key={s['keyframe_mae_s']} ground={s['ground_mae_px']} takeoff_fit={s['raw_takeoff_fit_count']}/{s['shots']}")
    print(f'PASS: {len(predictions)} cases x {len(POLICIES)} policies; all references retained. {out}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--development-run',type=Path,required=True); p.add_argument('--development-cache',type=Path,required=True); p.add_argument('--development-annotations',type=Path); p.add_argument('--pose-cache',type=Path,required=True); p.add_argument('--output',type=Path); args=p.parse_args()
    if base.read(args.development_run/'extraction_summary.json')['metadata']['source_video']!='session_01.mp4': p.error('Development only: session_01.mp4 required')
    data=base.load_inputs(args.development_run,args.development_cache,args.development_annotations); poses=base.load_pose_cache(args.pose_cache,data)
    out=args.output or Path(__file__).parent/'outputs'/'bic_generalization'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    run(data,poses,out)
    base.write(out/'experiment.json',dict(source_video=data['metadata']['source_video'],pose_cache=str(args.pose_cache),pose_cache_sha256=hashlib.sha256(args.pose_cache.read_bytes()).hexdigest(),script_hashes={Path(m.__file__).name:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in (base,ref,prior)},policies=POLICIES,refinement_config=ref.CFG,base_config=base.CONFIG,stress_config=dict(seeds=SEEDS,coordinate_noise_fraction_person_height=NOISE,observation_strides=STRIDES,weak_signal_amplitude=WEAK,weak_signal_noise=FOOT_NOISE,standing_signal_noise=STANDING_NOISE),scope='development only; cached coordinate jitter and observation masks; fixed candidates and frame refs; weak/standing signal proxies not real footage; no position error for synthetic foot signals; no takeoff ground truth for standing proxy; no model inference or PNG export; repeated cases are not independent shots'))


if __name__=='__main__': main()
