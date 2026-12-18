#!/usr/bin/env python3
"""Development-only benchmark of exhaustive vs selective YOLO11-Pose.
Keep the current test_shot_keyframe_models.py, test_keyframe_refinement.py,
test_bic_selection.py and test_bic_generalization.py beside this script.
Default: cached replay + fresh full/selective inference on session_01 only.
--cache-only: no video decoding or neural inference, including masking tests.
The existing Soft-Hard estimator and parameters are unchanged. No PNG export.
"""
import argparse
import hashlib
from datetime import datetime
from pathlib import Path
from time import perf_counter
import numpy as np
import test_shot_keyframe_models as base
import test_keyframe_refinement as ref
import test_bic_selection as prior
import test_bic_generalization as gen


def selected_prediction(shot, poses, meta, cal):
    preds, diagnostics = gen.estimate(shot, poses, meta, cal)
    p = preds['soft_hard']
    prior.validate(dict(ls_only=p, ls_soft_bic=p, bic_model_selection=p), shot, poses, meta)
    return p, diagnostics['soft_hard']


def initial_plan(shot, meta):
    """BBox release is preferred even when its BIC diagnostic is weak.
    If it cannot be fitted, retain the full wrist search and all fallbacks.
    Otherwise only the existing takeoff fitting interval needs pose.
    """
    t = ref.timestamps(shot)
    d, _, _, _ = base.extract_features(shot, None, meta)
    bi = ref.coarse(shot, d, base.CONFIG['bbox_near'], base.CONFIG['bbox_far'])
    fit = ref.fit_event(t, d, bi, 'release', 'physical_ls')
    if fit is None:
        return set(range(len(t))), 'exhaustive_wrist_fallback'
    release = t[fit['index']]
    ids = np.flatnonzero((t >= release-ref.CFG['takeoff_before']-1e-9) &
                         (t <= release+ref.CFG['takeoff_after']+1e-9))
    return set(map(int, ids)), 'takeoff_window'


def inferable(shot, meta, ids):
    """Match the previous crop validity rule exactly."""
    good = set()
    for i in ids:
        p = base.box(shot['records'][i]['person'])
        if p is None:
            continue
        m = base.CONFIG['crop_margin']*(p[3]-p[1])
        x1 = max(0, int(np.floor(p[0]-m)))
        y1 = max(0, int(np.floor(p[1]-m)))
        x2 = min(meta['width'], int(np.ceil(p[2]+m)))
        y2 = min(meta['height'], int(np.ceil(p[3]+m)))
        if x2>x1 and y2>y1:
            good.add(i)
    return good


class CachedProvider:
    def __init__(self, shot, meta, full):
        self.shot, self.meta, self.full = shot, meta, full
        self.calls = self.decode_passes = 0
        self.attempted = set()
        self.poses = [None]*len(full)

    def get(self, ids):
        ids = inferable(self.shot, self.meta, ids)-self.attempted
        for i in ids:
            self.poses[i] = self.full[i]
        self.attempted.update(ids)
        self.calls += len(ids)
        return self.poses


class CountModel:
    def __init__(self, model):
        self.model, self.calls = model, 0

    def predict(self, *args, **kwargs):
        self.calls += 1
        return self.model.predict(*args, **kwargs)


class LiveProvider(CachedProvider):
    def __init__(self, shot, meta, model, device):
        super().__init__(shot, meta, [None]*len(shot['records']))
        self.model, self.device = model, device

    def get(self, ids):
        ids = inferable(self.shot, self.meta, ids)-self.attempted
        if not ids:
            return self.poses
        # Reuse the original crop, matching, decoding and timestamp checks.
        # Mask person only in this temporary inference view, never in the estimator.
        view = dict(self.shot, records=[r if i in ids else dict(r, person=None)
                                      for i,r in enumerate(self.shot['records'])])
        counter = CountModel(self.model)
        fresh = base.pose_inference(view, counter, self.device, self.meta)
        if counter.calls != len(ids):
            raise RuntimeError('Unexpected number of model.predict calls')
        for i in ids:
            self.poses[i] = fresh[i]
        self.attempted.update(ids)
        self.calls += counter.calls
        self.decode_passes += 1
        return self.poses


def execute(shot, meta, cal, provider, selective):
    start = perf_counter()
    n = len(shot['records'])
    ids, plan = initial_plan(shot, meta) if selective else (set(range(n)), 'exhaustive')
    poses = provider.get(ids)
    p, diag = selected_prediction(shot, poses, meta, cal)
    # Earlier visible-person fallback can land outside the fitting interval.
    # Infer at the actual selected frame, not an arbitrary neighboring frame.
    j = p['keyframe']['clip_frame_id']
    extra = inferable(shot, meta, {j})-provider.attempted
    extra_count = len(extra)
    expanded = False
    if extra:
        poses = provider.get(extra)
        p, diag = selected_prediction(shot, poses, meta, cal)
        j = p['keyframe']['clip_frame_id']
        if inferable(shot, meta, {j})-provider.attempted:
            # Defensive recovery if adding a pose changes the selected frame.
            poses = provider.get(set(range(n)))
            p, diag = selected_prediction(shot, poses, meta, cal)
            expanded = True
    return dict(prediction=p, diagnostics=diag, plan=plan, planned_frames=len(ids),
                inference_calls=provider.calls, inferred_clip_frame_ids=sorted(provider.attempted),
                matched_poses=sum(k is not None for k in poses), decode_passes=provider.decode_passes,
                extra_frame_requests=extra_count, expanded_to_full=expanded,
                elapsed_seconds=perf_counter()-start)


def compare_row(shot, label, scenario, a, b, phase):
    pa,pb=a['prediction'],b['prediction']
    e1,e2=base.error(pa,label),base.error(pb,label)
    x,y=pa['ground_contact_point'],pb['ground_contact_point']
    both=x is not None and y is not None
    dist=float(np.linalg.norm(np.asarray(x)-y)) if both else None
    same_point=(x is None and y is None) or (both and dist<=1e-6)
    out=dict(phase=phase, scenario=scenario, shot_id=shot['info']['shot_id'], clip_frames=len(shot['records']),
             release_same=pa['release']==pb['release'], keyframe_same=pa['keyframe']==pb['keyframe'],
             point_same=same_point, point_distance_px=dist, full_point_available=x is not None,
             selective_point_available=y is not None, prediction_exact=pa==pb,
             full_release_method=pa['release_method'], selective_release_method=pb['release_method'],
             full_keyframe_method=pa['keyframe_method'], selective_keyframe_method=pb['keyframe_method'],
             full_point_method=pa['point_method'], selective_point_method=pb['point_method'],
             selective_plan=b['plan'], extra_frame_requests=b['extra_frame_requests'], expanded_to_full=b['expanded_to_full'])
    for name,r,e in [('full',a,e1),('selective',b,e2)]:
        for k in ('inference_calls','matched_poses','decode_passes','elapsed_seconds'):
            out[name+'_'+k]=r[k]
        for k in ('release_error_s','keyframe_error_s','ground_error_px'):
            out[name+'_'+k]=e[k]
    return out


def summarize(rows):
    def mean(v): return float(np.mean(v)) if v else None
    result=[]
    groups={}
    for r in rows:
        groups.setdefault((r['phase'],r['scenario']),[]).append(r)
        if r['scenario']!='normal': groups.setdefault((r['phase'],'all_masking'),[]).append(r)
    for (phase,scenario),rs in groups.items():
        q=dict(phase=phase,scenario=scenario,cases=len(rs))
        for k in ('release_same','keyframe_same','point_same','prediction_exact','full_point_available','selective_point_available','expanded_to_full'):
            q[k+'_count']=sum(r[k] for r in rs)
        q['max_point_difference_px']=max((r['point_distance_px'] for r in rs if r['point_distance_px'] is not None),default=None)
        for m in ('full','selective'):
            for k in ('inference_calls','matched_poses','decode_passes','elapsed_seconds'):
                q[m+'_'+k]=sum(r[m+'_'+k] for r in rs)
            for k in ('release_error_s','keyframe_error_s','ground_error_px'):
                q[m+'_'+k+'_mean']=mean([r[m+'_'+k] for r in rs if r[m+'_'+k] is not None])
        f=q['full_inference_calls']; q['inference_call_reduction']=None if f==0 else 1-q['selective_inference_calls']/f
        # Cached replay durations are NOT actual neural inference timings.
        q['live_speedup']=q['full_elapsed_seconds']/q['selective_elapsed_seconds'] if phase=='live' and q['selective_elapsed_seconds']>0 else None
        for k in ('release_error_s','keyframe_error_s','ground_error_px'):
            pairs=[(r['full_'+k],r['selective_'+k]) for r in rs if r['full_'+k] is not None and r['selective_'+k] is not None]
            q[k+'_common']=len(pairs); q[k+'_paired_delta']=mean([b-a for a,b in pairs])
        result.append(q)
    return result


def cached_experiment(data, poses, cal):
    meta=data['metadata']; rows=[]; predictions=[]
    for shot in data['shots']:
        sid=shot['info']['shot_id']; label=data['labels'][sid]
        for scenario,s,p in prior.cases(shot,poses[sid],label):
            a=execute(s,meta,cal,CachedProvider(s,meta,p),False)
            b=execute(s,meta,cal,CachedProvider(s,meta,p),True)
            reference,_=selected_prediction(s,p,meta,cal)
            # Baseline must reproduce the previous full cache estimator.
            if a['prediction']!=reference:
                raise AssertionError(f'Full cache baseline mismatch: shot {sid}, {scenario}')
            row=compare_row(s,label,scenario,a,b,'cache_replay')
            rows.append(row); predictions.append(dict(phase='cache_replay',scenario=scenario,shot_id=sid,full=a,selective=b))
        print(f'Cache replay: shot {sid:03d} completed',flush=True)
    return rows,predictions


def live_experiment(data, cal, model, device):
    meta=data['metadata']; rows=[]; predictions=[]
    # One warm-up prediction outside measured runs, using the same model/crop.
    warmup_start=perf_counter(); warmed=False
    for shot in data['shots']:
        ids=sorted(inferable(shot,meta,range(len(shot['records']))))
        if ids:
            LiveProvider(shot,meta,model,device).get({ids[0]}); warmed=True; break
    warmup_seconds=perf_counter()-warmup_start
    for i,shot in enumerate(data['shots']):
        sid=shot['info']['shot_id']; label=data['labels'][sid]
        # Alternate order to reduce systematic warm-cache/order effects.
        methods=(False,True) if i%2==0 else (True,False)
        results={}; all_poses={}
        for selective in methods:
            provider=LiveProvider(shot,meta,model,device)
            results[selective]=execute(shot,meta,cal,provider,selective)
            all_poses[selective]=provider.poses
        a,b=results[False],results[True]
        r=compare_row(shot,label,'normal',a,b,'live')
        common=[(all_poses[False][j],all_poses[True][j]) for j in b['inferred_clip_frame_ids']]
        r['shared_pose_attempts']=len(common)
        r['shared_pose_match_status_equal']=sum((x is None)==(y is None) for x,y in common)
        r['shared_pose_max_abs_difference']=max((float(np.max(np.abs(np.asarray(x)-np.asarray(y)))) for x,y in common if x is not None and y is not None),default=None)
        r['first_method']='selective' if methods[0] else 'full'
        rows.append(r); predictions.append(dict(phase='live',scenario='normal',shot_id=sid,full=a,selective=b))
        print(f"Live shot {sid:03d}: {a['inference_calls']} -> {b['inference_calls']} calls; {a['elapsed_seconds']:.2f}s -> {b['elapsed_seconds']:.2f}s",flush=True)
    return rows,predictions,dict(warmed=warmed,warmup_seconds=warmup_seconds)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--development-run',type=Path,required=True)
    p.add_argument('--development-cache',type=Path,required=True)
    p.add_argument('--development-annotations',type=Path)
    p.add_argument('--pose-cache',type=Path,required=True)
    p.add_argument('--device',default='mps')
    p.add_argument('--pose-weights',type=Path,default=base.ROOT/'tracker_pipeline'/'models'/'yolo11m-pose.pt')
    p.add_argument('--cache-only',action='store_true')
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    if base.read(args.development_run/'extraction_summary.json')['metadata']['source_video']!='session_01.mp4':
        p.error('Development only: session_01.mp4 required')
    data=base.load_inputs(args.development_run,args.development_cache,args.development_annotations)
    poses=base.load_pose_cache(args.pose_cache,data); cal=base.calibrate(data)
    out=args.output or Path(__file__).parent/'outputs'/'selective_pose'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    source_experiment=base.read(args.pose_cache.parent.parent/'experiment.json')
    old_sha=(source_experiment.get('model') or {}).get('sha256')
    config=dict(source_video=data['metadata']['source_video'],provenance=data['provenance'],annotation_sha256=data['annotation_sha256'],calibration=cal,
                pose_cache=str(args.pose_cache),pose_cache_sha256=hashlib.sha256(args.pose_cache.read_bytes()).hexdigest(),original_weights_sha256=old_sha,
                base_config=base.CONFIG,refinement_config=ref.CFG,policy='soft_hard',cache_only=args.cache_only,
                script_hashes={Path(m.__file__).name:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in (base,ref,prior,gen)},
                scope='development only; cache masking simulates observation loss, not real footage; actual inference timings only in live results; no PNG export')
    base.write(out/'experiment.json',config)
    rows,preds=cached_experiment(data,poses,cal)
    ref.csv_write(out/'cache_per_shot.csv',rows); base.write(out/'cache_predictions.json',preds)
    base.write(out/'cache_comparison.json',summarize(rows))
    live_rows=[]
    if not args.cache_only:
        import ultralytics
        from ultralytics import YOLO
        import torch
        args.pose_weights.parent.mkdir(parents=True,exist_ok=True)
        start=perf_counter(); model=YOLO(str(args.pose_weights)); model_load=perf_counter()-start
        ckpt=Path(model.ckpt_path); sha=hashlib.sha256(ckpt.read_bytes()).hexdigest() if ckpt.is_file() else None
        if old_sha is not None and sha!=old_sha:
            raise ValueError('Fresh weights differ from original cache; use the same pose weights')
        config['live_model']=dict(weights=str(ckpt),sha256=sha,device=args.device,ultralytics_version=ultralytics.__version__,torch_version=torch.__version__,model_load_seconds=model_load)
        base.write(out/'experiment.json',config)
        live_rows,live_preds,warmup=live_experiment(data,cal,model,args.device)
        config['warmup']=warmup
        ref.csv_write(out/'live_per_shot.csv',live_rows); base.write(out/'live_predictions.json',live_preds)
    summary=summarize(rows+live_rows)
    ref.csv_write(out/'comparison.csv',summary); base.write(out/'comparison.json',summary); base.write(out/'experiment.json',config)
    for r in summary:
        if r['scenario'] in ('normal','all_masking'):
            print(f"{r['phase']} {r['scenario']}: frames equal {r['release_same_count']}/{r['cases']} release, {r['keyframe_same_count']}/{r['cases']} shot; points equal {r['point_same_count']}/{r['cases']}; calls {r['full_inference_calls']} -> {r['selective_inference_calls']}; live speedup={r['live_speedup']}")
    print('Saved:',out)


if __name__=='__main__': main()
