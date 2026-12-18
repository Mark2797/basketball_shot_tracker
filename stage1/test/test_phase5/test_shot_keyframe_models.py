#!/usr/bin/env python3
"""Phase 5B experimental benchmark; no production code changes.

Development-only benchmark (session_01 only; no holdout data loaded).
From the project root:
    python stage1/test/test_phase5/test_shot_keyframe_models.py \
        --development-run stage1/test/test_phase5/outputs/session_01/20261204_194109_832159 \
        --development-cache stage1/test/test_input_adaptation/outputs/session_01/20261204_185018_995305/original \
        --device mps
Ground truth defaults to data/annotations/<source_video>_keyframes.json.
Development labels calibrate offsets and measure development fit; results
are not an independent test. --skip-pose uses only cached detections.
--pose-cache PATH reuses this benchmark's saved pose observations (same
sidecars, pose configuration and source). Missing-person stress tests mask
observations without changing clips or action scores; no model retraining.

YOLO11 pose predicts COCO landmarks, NOT release probabilities. The pose
method ranks observed ball/wrist separation transitions with a fixed
heuristic. All timings use actual source timestamps; missing observations
remain missing. Oracle rows are diagnostics, not deployable methods.
"""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from annotate_shot_keyframes import load_session, load_annotations, frame_ref

CONFIG = dict(pose_imgsz=640, pose_conf=0.25, keypoint_conf=0.30,
              person_iou=0.30, crop_margin=0.25, lookback=2.5,
              before_anchor=0.20, transition_window=0.18, min_samples=2,
              bbox_near=0.10, bbox_far=0.15, wrist_near=0.18, wrist_far=0.22,
              location_lookback=0.20, edge_margin_px=2.0)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def box(obj):
    if not obj or obj.get('bbox') is None:
        return None
    b = np.asarray(obj['bbox'], dtype=float)
    return b if b.shape == (4,) and np.isfinite(b).all() and b[2] > b[0] and b[3] > b[1] else None


def center(b):
    return (b[:2] + b[2:]) / 2


def iou(a,b):
    inter = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    return float(inter / ((a[2:]-a[:2]).prod() + (b[2:]-b[:2]).prod() - inter))


def closest(times, t):
    return int(np.argmin(abs(times-t)))


def load_inputs(run, cache, annotation=None):
    metadata, shots, provenance = load_session(run)
    annotation = annotation or ROOT/'data'/'annotations'/(metadata['source_video']+'_keyframes.json')
    if not annotation.is_file():
        raise FileNotFoundError(annotation)
    labels = load_annotations(annotation, metadata, shots, provenance)
    if set(labels) != {s['info']['shot_id'] for s in shots}:
        raise ValueError('Incomplete annotations')
    tracks = read(cache/'tracked_detections.json')
    candidates = read(cache/'shot_candidates.json')
    actions = read(cache/'action_timeline.json')
    if any(x['metadata'] != metadata for x in (tracks,candidates,actions)):
        raise ValueError('Phase 4 cache metadata mismatch')
    cands = {c['event_id']: c for c in candidates['candidates']}
    for shot in shots:
        info = shot['info']; c = cands[info['candidate_id']]
        for k in ('source','peak_time','clip_start_time','clip_end_time'):
            if info[k] != c[k]:
                raise ValueError(f'Candidate mismatch: {info["shot_id"]} {k}')
        for r in shot['records']:
            tr = tracks['frames'][r['source_frame_id']]
            if tr['frame_id'] != r['source_frame_id'] or abs(tr['timestamp']-r['source_timestamp']) > 2e-6 or any(tr[k]!=r[k] for k in ('person','ball','hoop')):
                raise ValueError('Sidecar/Phase 4 cache mismatch')
        shot['candidate'] = c
        shot['action_windows'] = [w for w in actions['windows'] if info['clip_start_time'] <= w['center_time'] < info['clip_end_time'] and w.get('MViTv2-S',{}).get('shooting_score') is not None]
    return dict(metadata=metadata, shots=shots, labels=labels, provenance=provenance,
                annotation_sha256=hashlib.sha256(annotation.read_bytes()).hexdigest())


def action_peak(shot):
    # Prefer attached action support; all available clip windows are fallback,
    # including geometry-only candidates (no positive action windows).
    peaks = shot['candidate'].get('action_peak_times', [])
    windows = shot['action_windows']
    if peaks:
        windows = [w for w in windows if any(abs(w['center_time']-p)<1e-6 for p in peaks)] or windows
    if not windows:
        return None
    return float(max(windows,key=lambda w:w['MViTv2-S']['shooting_score'])['center_time'])


def calibrate(dev):
    a, ap, delta, key = [], [], [], []
    for s in dev['shots']:
        e=dev['labels'][s['info']['shot_id']]
        if e['status']!='selected': continue
        k=e['keyframe']['source_timestamp']; key.append(s['info']['peak_time']-k)
        if e['release'] is None: continue
        r=e['release']['source_timestamp']; a.append(s['info']['peak_time']-r); delta.append(r-k)
        p=action_peak(s)
        if p is not None: ap.append(p-r)
    if not a or not ap or not key: raise ValueError('Development annotations insufficient for calibration')
    return dict(anchor_to_release=float(np.median(a)), anchor_to_keyframe=float(np.median(key)),
                action_to_release=float(np.median(ap)), release_to_keyframe=float(np.median(delta)),
                source_video=dev['metadata']['source_video'], n_release=len(a), n_action=len(ap), n_keyframe=len(key))


def visible_person(record, metadata):
    """Conservative proxy for a fully visible box, not proof of ground contact."""
    p=box(record['person'])
    if p is None: return None
    m=CONFIG['edge_margin_px']
    if p[0]<=m or p[1]<=m or p[2]>=metadata['width']-m or p[3]>=metadata['height']-m:
        return None
    return p


def extract_features(shot, pose=None, metadata=None):
    records=shot['records']; n=len(records)
    dist=np.full(n,np.nan); wrist=np.full(n,np.nan)
    bbox_points=[None]*n; pose_points=[None]*n
    for i,r in enumerate(records):
        p,b=box(r['person']),box(r['ball'])
        if p is None: continue
        h=p[3]-p[1]
        usable=metadata is None or visible_person(r,metadata) is not None
        if usable: bbox_points[i]=[float((p[0]+p[2])/2),float(p[3])]
        kp=None if pose is None else pose[i]
        if kp is not None:
            kp=np.array(kp,dtype=float)
            if usable and all(np.isfinite(kp[j]).all() and kp[j,2]>=CONFIG['keypoint_conf'] for j in (15,16)):
                # Ankles are above the soles; use ankle midpoint x and bbox bottom y.
                x=float(np.mean(kp[[15,16],0]))
                if metadata is None or (0<=x<metadata['width'] and all(0<=kp[j,1]<metadata['height'] for j in (15,16))):
                    pose_points[i]=[x,float(p[3])]
        if b is None: continue
        bc=center(b)
        dist[i]=np.linalg.norm(bc-np.clip(bc,p[:2],p[2:]))/h
        if kp is not None:
            valid=[j for j in (9,10) if kp[j,2]>=CONFIG['keypoint_conf']]
            if valid: wrist[i]=min(np.linalg.norm(bc-kp[j,:2]) for j in valid)/h
    return dist,wrist,bbox_points,pose_points


def transition_scores(shot, distances, near, far):
    """Score a near-to-far transition with observed upward ball motion.

    The score is dimensionless and not a probability. Uses source-time
    neighborhoods; no interpolation or ground-truth-dependent search.
    """
    t=np.array([r['source_timestamp'] for r in shot['records']]); scores=np.full(len(t),np.nan)
    anchor=shot['candidate'].get('closest_timestamp')
    if anchor is not None: allowed=(t>=anchor-CONFIG['lookback']) & (t<=anchor-CONFIG['before_anchor'])
    else: allowed=np.ones(len(t),dtype=bool)
    w=CONFIG['transition_window']; m=CONFIG['min_samples']
    records=shot['records']
    for i in np.flatnonzero(allowed & np.isfinite(distances)):
        pre=np.flatnonzero((t>=t[i]-w)&(t<t[i])&np.isfinite(distances))
        post=np.flatnonzero((t>=t[i])&(t<=t[i]+w)&np.isfinite(distances))
        if len(pre)<m or len(post)<m: continue
        lo=float(np.median(distances[pre])); hi=float(np.median(distances[post]))
        # Require support near the transition on both sides, not across large gaps.
        if t[i]-t[pre[-1]]>0.10 or t[post[-1]]-t[i]<0.06 or lo>near or hi<far or hi<=lo: continue
        b0,b1,p=box(records[pre[-1]]['ball']),box(records[post[-1]]['ball']),box(records[i]['person'])
        if b0 is None or b1 is None or p is None: continue
        rise=(center(b0)[1]-center(b1)[1])/(p[3]-p[1])
        if rise<=0: continue
        # Prefer transition onset rather than the farthest separated frame.
        if distances[i]<lo or distances[i]>hi: continue
        scores[i]=min(hi-lo,1.0)+min(rise,1.0)-0.5*lo-0.5*abs(distances[i]-(lo+hi)/2)
    return scores


def predict(shot, cal, pose=None, label=None, metadata=None):
    t=np.array([r['source_timestamp'] for r in shot['records']]); p=shot['info']['peak_time']; a=action_peak(shot)
    d,w,bp,pp=extract_features(shot,pose,metadata); preds={}; timelines={}
    def put(name,release=None,key=None,pose_point=False,strict_key=False):
        # Do not silently clamp an out-of-clip timing estimate to a boundary.
        def index(value):
            return closest(t,value) if value is not None and t[0]<=value<=t[-1] else None
        ri=index(release)
        target=(None if ri is None else t[ri]-cal['release_to_keyframe']) if key is None else key
        nominal=index(target)
        points=pp if pose_point else bp
        ki=None; status='unavailable'; reason='no_timing_estimate' if target is None else 'timing_outside_clip' if nominal is None else 'no_visible_person_or_required_keypoints'
        if nominal is not None:
            if points[nominal] is not None:
                ki=nominal; status='observed'; reason=None
            elif not strict_key:
                # Earlier only: avoid moving a pre-takeoff estimate into the jump.
                eligible=[j for j in range(nominal-1,-1,-1)
                          if t[nominal]-t[j]<=CONFIG['location_lookback']+1e-9 and points[j] is not None]
                if eligible:
                    ki=eligible[0]; status='earlier_observation'; reason='missing_at_nominal_frame'
        preds[name]=dict(release=None if ri is None else frame_ref(shot['records'][ri]),
                         nominal_keyframe=None if nominal is None else frame_ref(shot['records'][nominal]),
                         keyframe=None if ki is None else frame_ref(shot['records'][ki]),
                         ground_contact_point=None if ki is None else points[ki],
                         localization_status=status, localization_reason=reason)
    put('anchor_fixed',p-cal['anchor_to_release'],p-cal['anchor_to_keyframe'])
    if a is not None:
        put('action_peak_raw',a); put('action_peak_calibrated',a-cal['action_to_release'])
    else:
        put('action_peak_raw'); put('action_peak_calibrated')
    for name,ds,near,far in [('bbox_transition',d,CONFIG['bbox_near'],CONFIG['bbox_far'])]+([] if pose is None else [('wrist_transition',w,CONFIG['wrist_near'],CONFIG['wrist_far'])]):
        s=transition_scores(shot,ds,near,far); timelines[name]=[None if not np.isfinite(v) else float(v) for v in s]
        ri=None if not np.isfinite(s).any() else int(np.nanargmax(s)); r=None if ri is None else t[ri]
        put(name,r)
        # A practical fallback is measured separately; never count it as pose success.
        put(name+'_anchor_fallback',p-cal['anchor_to_release'] if r is None else r,
            p-cal['anchor_to_keyframe'] if r is None else None)
        if name=='wrist_transition':
            put(name+'_ankle_x',r,pose_point=True)
            put(name+'_ankle_x_anchor_fallback',p-cal['anchor_to_release'] if r is None else r,
                p-cal['anchor_to_keyframe'] if r is None else None,pose_point=True)
    if pose is not None:
        put('anchor_fixed_ankle_x',p-cal['anchor_to_release'],p-cal['anchor_to_keyframe'],pose_point=True)
        # Same timing estimator, different point estimator.
        br=preds['bbox_transition']['release']
        put('bbox_transition_ankle_x',None if br is None else br['source_timestamp'],pose_point=True)
    if label is not None and label['release'] is not None:
        put('oracle_release_offset',label['release']['source_timestamp'])
    if label is not None and label['keyframe'] is not None:
        put('oracle_keyframe_bbox',key=label['keyframe']['source_timestamp'],strict_key=True)
        if pose is not None: put('oracle_keyframe_ankle_x',key=label['keyframe']['source_timestamp'],pose_point=True,strict_key=True)
    return preds,timelines


def pose_inference(shot, model, device, metadata):
    import av
    records=shot['records']; out=[]; width,height=metadata['width'],metadata['height']
    origin=None
    with av.open(str(shot['clip'])) as container:
        for i,f in enumerate(container.decode(video=0)):
            if i>=len(records) or f.time is None or (f.width,f.height)!=(width,height): raise ValueError('Invalid decoded clip')
            if origin is None: origin=float(f.time)
            if abs(float(f.time)-origin-records[i]['clip_timestamp'])>2e-6: raise ValueError('Clip timing mismatch')
            p=box(records[i]['person']); item=None
            if p is not None:
                margin=CONFIG['crop_margin']*(p[3]-p[1]); x1=max(0,int(np.floor(p[0]-margin))); y1=max(0,int(np.floor(p[1]-margin))); x2=min(width,int(np.ceil(p[2]+margin))); y2=min(height,int(np.ceil(p[3]+margin)))
                if x2>x1 and y2>y1:
                    crop=f.to_ndarray(format='bgr24')[y1:y2,x1:x2]
                    result=model.predict(crop,imgsz=CONFIG['pose_imgsz'],conf=CONFIG['pose_conf'],device=device,verbose=False)[0]
                    if result.keypoints is not None and len(result.boxes):
                        boxes=result.boxes.xyxy.cpu().numpy()+np.array([x1,y1,x1,y1]); overlaps=[iou(p,b) for b in boxes]; j=int(np.argmax(overlaps))
                        if overlaps[j]>=CONFIG['person_iou']:
                            kp=result.keypoints.data[j].cpu().numpy().astype(float)
                            if kp.shape!=(17,3): raise ValueError('Expected 17 COCO keypoints with confidence')
                            invalid = (~np.isfinite(kp).all(axis=1)) | (np.all(kp[:,:2] == 0, axis=1))
                            kp[invalid] = 0
                            kp[:,:2]+=np.array([x1,y1]); item=kp.tolist()
            out.append(item)
    if len(out)!=len(records): raise ValueError('Decoded clip frame count mismatch')
    return out


def error(pred,label):
    o={}
    for k in ('release','nominal_keyframe','keyframe'):
        a,b=pred[k],label['keyframe' if k=='nominal_keyframe' else k]
        o[k+'_error_s']=None if a is None or b is None else abs(a['source_timestamp']-b['source_timestamp'])
        o[k+'_error_frames']=None if a is None or b is None else abs(a['source_frame_id']-b['source_frame_id'])
    a,b=pred['ground_contact_point'],label['ground_contact_point']
    o['ground_error_px']=None if a is None or b is None else float(np.linalg.norm(np.asarray(a)-b))
    return o


def summarize(rows):
    report=[]
    for name in sorted({r['method'] for r in rows}):
        rr=[r for r in rows if r['method']==name]; o=dict(method=name,shots=len(rr))
        o['earlier_observation_count']=sum(r['localization_status']=='earlier_observation' for r in rr)
        o['unavailable_localization_count']=sum(r['localization_status']=='unavailable' for r in rr)
        for k in ('release','nominal_keyframe','keyframe','ground'):
            unit='px' if k=='ground' else 's'; a=[r[k+'_error_'+unit] for r in rr if r[k+'_error_'+unit] is not None]
            o[k+'_available']=len(a); o[k+'_mae_'+unit]=float(np.mean(a)) if a else None; o[k+'_median_'+unit]=float(np.median(a)) if a else None
            if k!='ground':
                o[k+'_within_0_1s']=sum(v<=0.100001 for v in a); o[k+'_within_0_2s']=sum(v<=0.200001 for v in a)
                af=[r[k+'_error_frames'] for r in rr if r[k+'_error_frames'] is not None]; o[k+'_mae_frames']=float(np.mean(af)) if af else None
        report.append(o)
    return report


def evaluate(data,cal,out,model=None,device='mps',cached_pose=None):
    out.mkdir(parents=True,exist_ok=True); rows=[]; allpred=[]; pose_cache=[]; pose_seconds=0.; scoring_seconds=0.
    for shot in data['shots']:
        sid=shot['info']['shot_id']; label=data['labels'][sid]; pose=None
        if cached_pose is not None:
            pose=cached_pose[sid]
        elif model is not None:
            start=perf_counter(); pose=pose_inference(shot,model,device,data['metadata']); pose_seconds+=perf_counter()-start
            pose_cache.append(dict(shot_id=sid, keypoints=pose)); write(out/'pose_cache.json',pose_cache)
        start=perf_counter(); preds,scores=predict(shot,cal,pose,label,data['metadata']); scoring_seconds+=perf_counter()-start
        allpred.append(dict(shot_id=sid,predictions=preds,scores=scores))
        if pose is not None and cached_pose is not None: pose_cache.append(dict(shot_id=sid,keypoints=pose))
        if label['status']=='selected':
            for name,p in preds.items(): rows.append(dict(shot_id=sid,method=name,localization_status=p['localization_status'],**error(p,label)))
        print(f'  shot {sid:03d} | pose observations: {sum(p is not None for p in pose) if pose is not None else "skipped"}/{len(shot["records"])}',flush=True)
    if pose_cache: write(out/'pose_cache.json',pose_cache)
    summary=summarize(rows); write(out/'predictions.json',allpred); write(out/'comparison.json',dict(metadata=data['metadata'], calibration=cal,configuration=CONFIG,provenance=data['provenance'],annotation_sha256=data['annotation_sha256'],pose_seconds=pose_seconds,scoring_seconds=scoring_seconds,methods=summary))
    for fname,rs in [('comparison.csv',summary),('per_shot.csv',rows)]:
        with (out/fname).open('w',newline='') as f:
            if rs:
                writer=csv.DictWriter(f,fieldnames=list(rs[0])); writer.writeheader(); writer.writerows(rs)
    for r in summary:
        print(f'  {r["method"]:32} keyframe MAE={r["keyframe_mae_s"]!s:20} available={r["keyframe_available"]}/{r["shots"]} ground MAE={r["ground_mae_px"]}')
    return summary, {e['shot_id']:e['keypoints'] for e in pose_cache}


def missing_person_tests(data,cal,poses,out):
    """Stress-test estimation with missing person evidence, not simulated image inference."""
    rows=[]; counts=[]
    for shot in data['shots']:
        sid=shot['info']['shot_id']; label=data['labels'][sid]
        t=np.array([r['source_timestamp'] for r in shot['records']]); n=len(t)
        key=label['keyframe']['source_timestamp'] if label['keyframe'] is not None else None
        masks={'all_person_missing':np.ones(n,dtype=bool),
               'first_half_missing':t<=0.5*(t[0]+t[-1]),
               'last_half_missing':t>=0.5*(t[0]+t[-1])}
        if key is not None:
            masks['keyframe_gap_0_15s']=abs(t-key)<=0.15+1e-9
            masks['keyframe_gap_0_40s']=abs(t-key)<=0.40+1e-9
        for scenario,mask in masks.items():
            modified=dict(shot,records=[dict(r,person=None) if mask[i] else r for i,r in enumerate(shot['records'])])
            pose=None if sid not in poses else [None if mask[i] else v for i,v in enumerate(poses[sid])]
            pred,_=predict(modified,cal,pose,None,data['metadata'])
            for name,v in pred.items():
                k=v['keyframe']; point=v['ground_contact_point']; nominal=v['nominal_keyframe']
                assert (k is None)==(point is None), 'Inconsistent localization'
                if k is not None:
                    i=k['clip_frame_id']; assert not mask[i] and visible_person(modified['records'][i],data['metadata']) is not None
                    assert nominal is not None and 0<=nominal['source_timestamp']-k['source_timestamp']<=CONFIG['location_lookback']+1e-9
                    assert 0<=point[0]<data['metadata']['width'] and 0<=point[1]<data['metadata']['height']
                if scenario=='all_person_missing':
                    assert k is None and point is None
                    if name.startswith(('bbox_transition','wrist_transition')) and not name.endswith('anchor_fallback'):
                        assert v['release'] is None
                rows.append(dict(scenario=scenario,shot_id=sid,method=name,masked_frames=int(mask.sum()),
                                 localization_status=v['localization_status'],**error(v,label)))
            counts.append(dict(shot_id=sid,scenario=scenario,masked_frames=int(mask.sum()),clip_frames=n))
    summaries={scenario:summarize([r for r in rows if r['scenario']==scenario]) for scenario in sorted({r['scenario'] for r in rows})}
    write(out/'missing_person_tests.json',dict(status='passed',scope='cached observation masking; not real out-of-view image validation',scenario_count=len(counts),cases=counts,methods=summaries))
    with (out/'missing_person_per_shot.csv').open('w',newline='') as f:
        if rows:
            writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(f'PASS: {len(counts)} missing-person scenarios; no fabricated localization',flush=True)


def load_pose_cache(path,data):
    report=read(path.parent/'comparison.json')
    pose_keys=('pose_imgsz','pose_conf','person_iou','crop_margin')
    if report['provenance']!=data['provenance'] or report['metadata']!=data['metadata'] or any(report['configuration'].get(k)!=CONFIG[k] for k in pose_keys):
        raise ValueError('Pose cache provenance or configuration mismatch')
    entries=read(path); poses={e['shot_id']:e['keypoints'] for e in entries}
    if len(entries)!=len(poses) or set(poses)!={s['info']['shot_id'] for s in data['shots']}: raise ValueError('Pose cache shot mismatch')
    for s in data['shots']:
        values=poses[s['info']['shot_id']]
        if len(values)!=len(s['records']): raise ValueError('Pose cache frame count mismatch')
        for r,kp in zip(s['records'],values):
            if kp is not None:
                arr=np.asarray(kp,dtype=float)
                if box(r['person']) is None or arr.shape!=(17,3) or not np.isfinite(arr).all(): raise ValueError('Invalid cached pose')
    return poses


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--development-run',type=Path,required=True); p.add_argument('--development-cache',type=Path,required=True); p.add_argument('--development-annotations',type=Path)
    p.add_argument('--device',default='mps'); p.add_argument('--pose-weights',default=str(ROOT/'tracker_pipeline'/'models'/'yolo11m-pose.pt'))
    group=p.add_mutually_exclusive_group(); group.add_argument('--skip-pose',action='store_true'); group.add_argument('--pose-cache',type=Path)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    if read(args.development_run/'extraction_summary.json')['metadata']['source_video']!='session_01.mp4': raise ValueError('This development benchmark is restricted to session_01.mp4; holdout session_01-2 must remain untouched.')
    dev=load_inputs(args.development_run,args.development_cache,args.development_annotations)
    cal=calibrate(dev); out=args.output or Path(__file__).parent/'outputs'/'keyframe_models'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); out.mkdir(parents=True,exist_ok=False)
    write(out/'calibration.json',cal); model=None; model_info=None; cached=None
    if args.pose_cache is not None:
        cached=load_pose_cache(args.pose_cache,dev); model_info=dict(reused_pose_cache=str(args.pose_cache),sha256=hashlib.sha256(args.pose_cache.read_bytes()).hexdigest())
    elif not args.skip_pose:
        from ultralytics import YOLO
        weights=Path(args.pose_weights); weights.parent.mkdir(parents=True,exist_ok=True)
        model=YOLO(str(weights)); ckpt=Path(model.ckpt_path)
        model_info=dict(weights=str(ckpt),sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest() if ckpt.is_file() else None,device=args.device)
    write(out/'experiment.json',dict(configuration=CONFIG,model=model_info,development=dev['metadata']['source_video'],scope='development only; no holdout evaluation'))
    print('Calibration:',cal,flush=True)
    print('=== development',dev['metadata']['source_video'],'===',flush=True)
    _,poses=evaluate(dev,cal,out/'development',model,args.device,cached)
    missing_person_tests(dev,cal,poses,out/'development')
    print('Saved:',out)


if __name__=='__main__': main()
