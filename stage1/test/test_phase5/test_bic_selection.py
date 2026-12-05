#!/usr/bin/env python3
"""Compare LS-only, soft BIC and BIC model selection on session_01.

Keep the latest simplified test_keyframe_refinement.py and development-only
 test_shot_keyframe_models.py next to this script. No new models or inference.
 LS-only and soft BIC deliberately share predictions: BIC is diagnostic in
 the latter. The underlying helper computes BIC in both, so no timing claim
 about eliminating BIC is made. Hard BIC selects zero vs one change point
 on each signal; if the single line wins, try the existing alternate signal
 or best-effort fallback. This is the same decision as the prior `bic` mode.
 All outputs are frame references, not exported image files.
"""
import argparse
import hashlib
from datetime import datetime
from pathlib import Path
from time import perf_counter
import numpy as np
import test_keyframe_refinement as ref
import test_shot_keyframe_models as base

MODES = ('ls_only', 'ls_soft_bic', 'bic_model_selection')


def evaluate(shot, pose, meta, cal):
    all_preds, diag = ref.evaluate_shot(shot, pose, meta, cal)
    soft = all_preds['physical_ls']
    hard = all_preds['bic']
    # Same geometry, fitting, and fallbacks; suppress only BIC-based metadata.
    # The original helper still computes BIC; it has no effect on LS choice.
    ls = dict(soft)
    for field, method_field in [('release_reliability', 'release_method'),
                                ('keyframe_reliability', 'keyframe_method')]:
        if ls[method_field].endswith('_change_point'):
            ls[field] = 'not_assessed'  # not a confidence claim
    if ls['ground_contact_point'] is not None and ls['keyframe_method'].endswith('_change_point'):
        ls['localization_status'] = 'unverified'
    return dict(zip(MODES, (ls, soft, hard))), {m: diag['fits'][m] for m in ('physical_ls','bic')}


def cases(shot, pose, label):
    """Exactly the previous 11 masking scenarios, plus unmodified observations."""
    t=ref.timestamps(shot); n=len(t); all_=np.ones(n,bool); none=np.zeros(n,bool)
    r=label['release']['source_timestamp']; k=label['keyframe']['source_timestamp']
    mid=(t[0]+t[-1])/2
    specs=[('normal',none,none,none,False,False),
           ('all_person_missing',all_,none,all_,False,False),
           ('all_ball_missing',none,all_,none,False,False),
           ('all_pose_missing',none,none,all_,False,False),
           ('anchor_missing',none,none,none,True,False),
           ('anchor_and_person_missing',all_,none,all_,True,False),
           ('person_gap',abs(t-k)<=.20,none,abs(t-k)<=.20,False,False),
           ('ball_release_gap',none,abs(t-r)<=.15,none,False,False),
           ('pose_release_gap',none,none,abs(t-r)<=.20,False,False),
           ('person_first_half',t<=mid,none,t<=mid,False,False),
           ('person_last_half',t>=mid,none,t>=mid,False,False),
           ('all_evidence_missing',all_,all_,all_,True,True)]
    for name,pm,bm,km,am,ac in specs:
        rs=[dict(v,person=None if pm[i] else v['person'],ball=None if bm[i] else v['ball']) for i,v in enumerate(shot['records'])]
        c=dict(shot['candidate'])
        if am:
            for key in ('closest_timestamp','closest_frame_id','geometry_event_id'): c[key]=None
        if ac: c['action_peak_times']=[]
        altered=dict(shot,records=rs,candidate=c,action_windows=[] if ac else shot['action_windows'])
        ps=[None if pm[i] or km[i] else v for i,v in enumerate(pose)]
        yield name,altered,ps


def validate(preds, shot, pose, meta):
    a,b,c=(preds[m] for m in MODES)
    for field in ('release','keyframe','ground_contact_point','release_method','keyframe_method','point_method','raw_release_fit','raw_takeoff_fit'):
        assert a[field]==b[field], f'Soft BIC unexpectedly changed {field}'
    for p in preds.values():
        r,k=p['release'],p['keyframe']; pt=p['ground_contact_point']; records=shot['records']
        assert r is not None and k is not None
        for f in (r,k): assert f==base.frame_ref(records[f['clip_frame_id']])
        assert k['source_timestamp']<=r['source_timestamp']
        if pt is not None:
            j=k['clip_frame_id']; assert base.visible_person(records[j],meta) is not None
            assert 0<=pt[0]<meta['width'] and 0<=pt[1]<meta['height']
            if p['point_method']=='ankle_x_bbox_y': assert pose[j] is not None
        if all(base.visible_person(r,meta) is None for r in records): assert pt is None


def selected_fit(p, fits, event):
    method=p['release_method' if event=='release' else 'keyframe_method']
    if not method.endswith('_change_point'): return None
    name=method.removesuffix('_change_point')
    return fits.get(name+'_release') if event=='release' else fits['takeoff'].get(name)


def paired_row(sid, scenario, preds, fits, label):
    a,b=preds['ls_soft_bic'],preds['bic_model_selection']
    ae,be=base.error(a,label),base.error(b,label)
    row=dict(shot_id=sid,scenario=scenario)
    for event in ('release','keyframe'):
        af=selected_fit(a,fits['physical_ls'],event); bf=selected_fit(b,fits['bic'],event)
        row.update({event+'_changed':a[event]!=b[event],event+'_soft_method':a[event+'_method'],event+'_hard_method':b[event+'_method'],
                    event+'_soft_frame':a[event]['source_frame_id'],event+'_hard_frame':b[event]['source_frame_id'],
                    event+'_soft_delta_bic':None if af is None else af['delta_bic'],
                    event+'_hard_delta_bic':None if bf is None else bf['delta_bic'],
                    event+'_soft_error_s':ae[event+'_error_s'],event+'_hard_error_s':be[event+'_error_s']})
    row.update(ground_changed=a['ground_contact_point']!=b['ground_contact_point'],ground_soft_error_px=ae['ground_error_px'],ground_hard_error_px=be['ground_error_px'])
    return row


def mean(a): return float(np.mean(a)) if a else None


def pair_summary(rows):
    out=dict(cases=len(rows),release_changed=sum(r['release_changed'] for r in rows),keyframe_changed=sum(r['keyframe_changed'] for r in rows),ground_changed=sum(r['ground_changed'] for r in rows))
    for event in ('release','keyframe','ground'):
        unit='px' if event=='ground' else 's'
        a=event+'_soft_error_'+unit; b=event+'_hard_error_'+unit
        pairs=[(r[a],r[b]) for r in rows if r[a] is not None and r[b] is not None]
        # Pair only common observations; expose missing outcomes separately.
        eps=1e-9
        out.update({event+'_common_count':len(pairs),event+'_soft_only_count':sum(r[a] is not None and r[b] is None for r in rows),event+'_hard_only_count':sum(r[b] is not None and r[a] is None for r in rows),event+'_soft_paired_mae_'+unit:mean([x for x,y in pairs]),event+'_hard_paired_mae_'+unit:mean([y for x,y in pairs]),event+'_hard_better':sum(y<x-eps for x,y in pairs),event+'_hard_worse':sum(y>x+eps for x,y in pairs),event+'_tie':sum(abs(y-x)<=eps for x,y in pairs)})
        if event!='ground':out[event+'_soft_bic_nonpositive_count']=sum(r[event+'_soft_delta_bic'] is not None and r[event+'_soft_delta_bic']<=0 for r in rows)
    return out


def reliability_summary(rows):
    out=[]
    for event in ('release','keyframe'):
        for status in ('supported','uncertain','unavailable'):
            a=[r for r in rows if r['method']=='ls_soft_bic' and r[event+'_reliability']==status]
            errors=[r[event+'_error_s'] for r in a if r[event+'_error_s'] is not None]
            out.append(dict(event=event,status=status,count=len(a),mae_s=mean(errors)))
    return out


def run(data,poses,out):
    if data['metadata']['source_video']!='session_01.mp4': raise ValueError('Development only')
    ref.self_check(); cal=base.calibrate(data); meta=data['metadata']; rows=[]; pairs=[]; predictions=[]; start=perf_counter()
    out.mkdir(parents=True,exist_ok=False)
    for shot in data['shots']:
        sid=shot['info']['shot_id']; label=data['labels'][sid]
        if label['status']!='selected' or label['release'] is None or label['keyframe'] is None:
            raise ValueError(f'Shot {sid}: this benchmark requires both manual labels')
        for scenario,altered,pose in cases(shot,poses[sid],label):
            preds,fits=evaluate(altered,pose,meta,cal); validate(preds,altered,pose,meta)
            rows.extend(dict(scenario=scenario,**ref.row(sid,name,p,label)) for name,p in preds.items())
            pairs.append(paired_row(sid,scenario,preds,fits,label))
            predictions.append(dict(shot_id=sid,scenario=scenario,predictions=preds,fits=fits))
        print(f'Shot {sid:03d}: normal + 11 masking scenarios passed',flush=True)
    scenarios=list(dict.fromkeys(r['scenario'] for r in rows)); summaries=[]; comparisons=[]
    for scenario in scenarios+['all_masked']:
        rr=[r for r in rows if (r['scenario']!='normal' if scenario=='all_masked' else r['scenario']==scenario)]
        pp=[r for r in pairs if (r['scenario']!='normal' if scenario=='all_masked' else r['scenario']==scenario)]
        summaries.extend(dict(scenario=scenario,**s) for s in ref.summarize(rr))
        comparisons.append(dict(scenario=scenario,**pair_summary(pp)))
    base.write(out/'comparison.json',dict(metadata=meta,provenance=data['provenance'],annotation_sha256=data['annotation_sha256'],calibration=cal,methods=summaries,paired=comparisons,soft_reliability={s:reliability_summary([r for r in rows if r['scenario']==s]) for s in scenarios},elapsed_seconds=perf_counter()-start))
    ref.csv_write(out/'comparison.csv',summaries);ref.csv_write(out/'paired_summary.csv',comparisons);ref.csv_write(out/'paired_per_shot.csv',pairs);ref.csv_write(out/'per_shot.csv',rows)
    base.write(out/'predictions.json',predictions)
    for x in comparisons:
        print(f"{x['scenario']:26} changed release/key/point: {x['release_changed']}/{x['keyframe_changed']}/{x['ground_changed']} of {x['cases']}")
    print(f'PASS: {len(pairs)} cases including {len(data["shots"])} normal; all frame references preserved. {out}')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--development-run',type=Path,required=True);p.add_argument('--development-cache',type=Path,required=True);p.add_argument('--development-annotations',type=Path);p.add_argument('--pose-cache',type=Path,required=True);p.add_argument('--output',type=Path);args=p.parse_args()
    if base.read(args.development_run/'extraction_summary.json')['metadata']['source_video']!='session_01.mp4':p.error('Development only: session_01.mp4 required')
    data=base.load_inputs(args.development_run,args.development_cache,args.development_annotations); poses=base.load_pose_cache(args.pose_cache,data)
    out=args.output or Path(__file__).parent/'outputs'/'bic_selection'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    run(data,poses,out)
    base.write(out/'experiment.json',dict(source_video=data['metadata']['source_video'],pose_cache=str(args.pose_cache),pose_cache_sha256=hashlib.sha256(args.pose_cache.read_bytes()).hexdigest(),refinement_sha256=hashlib.sha256(Path(ref.__file__).read_bytes()).hexdigest(),base_sha256=hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest(),refinement_config=ref.CFG,base_config=base.CONFIG,scope='development only; cached masking; no new model inference; no PNG export; same predictions for LS-only and soft BIC; no runtime ablation'))


if __name__=='__main__':main()
