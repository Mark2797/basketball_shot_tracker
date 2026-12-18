"""Phase 5B: estimate release and last-grounded shooting frame.

Frozen development algorithm: full-clip YOLO11m-Pose, local physical hinge
least squares, hard BIC for both events. No annotations, experimental caches,
or test modules are required at runtime. Frame IDs and coordinates refer to
Phase 5A sidecars; images are lossless PNGs of the decoded clip (not the
original pre-encoding source). A supported fit is not proof of foot contact.
"""
import hashlib
import math
import os
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np

from .shot_extractor import load_json, save_json, TIMESTAMP_TOLERANCE

DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[1] / 'tracker_pipeline' / 'models'

# Frozen, previously evaluated parameters. The offset is used ONLY when no
# supported release fit or transition peak exists; learned on session_01.
ANCHOR_TO_RELEASE_FALLBACK = 1.0343666666666689
CONFIG = dict(pose_imgsz=640, pose_conf=0.25, keypoint_conf=0.30,
              person_iou=0.30, crop_margin=0.25, lookback=2.5,
              before_anchor=0.20, transition_window=0.18, min_samples=2,
              bbox_near=0.10, bbox_far=0.15, wrist_near=0.18, wrist_far=0.22,
              edge_margin_px=2.0)
CFG = dict(release_before=0.40, release_after=0.20, release_search_after=0.05,
           takeoff_before=0.65, takeoff_after=0.12, max_gap=0.12,
           action_search_radius=1.5, pose_keypoint_conf=0.30)


def frame_ref(record):
    return {k: record[k] for k in ('clip_frame_id', 'clip_timestamp',
                                    'source_frame_id', 'source_timestamp')}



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


def coarse(shot, y, near, far):
    scores=transition_scores(shot,y,near,far); t=timestamps(shot)
    if shot['candidate'].get('closest_timestamp') is None:
        # Do not interpret an action peak as a hoop arrival time. Use it only
        # as a broad search region; do not guess if there is no action evidence.
        peaks=shot['candidate'].get('action_peak_times',[])
        if not peaks: return None
        allowed=np.any([abs(t-p)<=CFG['action_search_radius'] for p in peaks],axis=0)
        scores[~allowed]=np.nan
    return int(np.nanargmax(scores)) if np.isfinite(scores).any() else None


def foot_signals(shot,pose,meta):
    """Positive signal = upward image motion; use one clip-level height scale.

    BBox bottom and ankle y are centered independently before combining.
    Neither is a direct measurement of physical foot-floor contact.
    """
    boxes=[visible_person(r,meta) for r in shot['records']]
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


def fit_simple(t, y, ix, candidates):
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
        if c<=tol or slope<=tol: continue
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


def fit_event(t, y, center, kind):
    """Fit the original local physical hinge; retain even rejected diagnostics."""
    if center is None:
        return None
    before = CFG['release_before'] if kind == 'release' else CFG['takeoff_before']
    after = CFG['release_after'] if kind == 'release' else CFG['takeoff_after']
    cutoff = t[center] + (CFG['release_search_after'] if kind == 'release' else 0.)
    ix = contiguous(t, y, t[center], t[center]-before, t[center]+after)
    return fit_simple(t, y, ix, ix[t[ix] <= cutoff+1e-9])


def select_fit(fit):
    """The single hard-BIC policy used for both events."""
    return fit is not None and fit['bic_prefers_hinge']


def reliability(fit):
    return ('supported' if select_fit(fit) and fit['post_slope'] > 0
            and fit['post_slope'] > fit['pre_slope']
            and fit['max_observed_gap_s'] <= CFG['max_gap'] else 'uncertain')


def estimate_frames(shot, pose, metadata):
    """Pure estimator on ordered observations; no inference or ground truth.

    Returns (prediction, fit diagnostics). `shot` contains info, records,
    candidate and action_windows. Pose is one COCO17 array or None per frame.
    Both references always point to real frames of a nonempty clip; the ground
    point is None if there is no suitable person observation.
    """
    if not shot['records'] or len(pose) != len(shot['records']):
        raise ValueError('Expected one pose entry per frame of a nonempty clip')
    for kp in pose:
        if kp is not None:
            a = np.asarray(kp, dtype=float)
            if a.shape != (17,3) or not np.isfinite(a).all():
                raise ValueError('Expected finite COCO17 keypoints with confidence')
    t = timestamps(shot)
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError('Expected strictly increasing source timestamps')
    rec = shot['records']
    d, w, bp, pp = extract_features(shot, pose, metadata)
    b, a, c = foot_signals(shot, pose, metadata)
    bi = coarse(shot, d, CONFIG['bbox_near'], CONFIG['bbox_far'])
    wi = coarse(shot, w, CONFIG['wrist_near'], CONFIG['wrist_far'])
    anchor = shot['candidate'].get('closest_timestamp')
    action = action_peak(shot)
    bf = fit_event(t, d, bi, 'release')
    # Preserve the validated search center: use the BBox coarse time for the
    # wrist fit when available, otherwise the wrist's own coarse time.
    wf = fit_event(t, w, bi if bi is not None else wi, 'release')
    chosen = bf if select_fit(bf) else wf if select_fit(wf) else None
    rm = ('bbox_change_point' if chosen is bf and chosen is not None else
          'wrist_change_point' if chosen is not None else 'unavailable')
    ri = chosen['index'] if chosen else None
    raw_r = ri is not None
    rr = reliability(chosen)
    if ri is None:
        if bi is not None:
            ri, rm = bi, 'bbox_transition_peak'
        elif wi is not None:
            ri, rm = wi, 'wrist_transition_peak'
        elif anchor is not None:
            ri, rm = closest(t, anchor-ANCHOR_TO_RELEASE_FALLBACK), 'geometry_anchor_offset_fallback'
        elif action is not None:
            ri, rm = closest(t, action), 'action_peak_proxy'
        else:
            ri, rm = closest(t, (t[0]+t[-1])/2), 'clip_midpoint_proxy'
    fits = {name: fit_event(t, y, ri, 'takeoff')
            for name, y in [('combined', c), ('bbox', b), ('ankle', a)]}
    method = next((s for s, f in fits.items() if select_fit(f)), None)
    tf = fits[method] if method else None
    ki = tf['index'] if tf else None
    kr = reliability(tf)
    km = method+'_change_point' if method else 'unavailable'
    if rr != 'supported':
        kr = 'uncertain'
    if ki is None or ki > ri or bp[ki] is None:
        limit = ri if ki is None or ki > ri else ki
        earlier = [j for j in range(limit+1) if bp[j] is not None]
        if earlier:
            ki, km, kr = earlier[-1], 'earlier_visible_person_proxy', 'uncertain'
        else:
            ki, km, kr = ri, 'release_frame_proxy', 'unavailable'
    pt, pm = None, None
    if bp[ki] is not None:
        if pp[ki] is not None and all(0 <= v < m for v, m in zip(pp[ki], (metadata['width'], metadata['height']))):
            pt, pm = pp[ki], 'ankle_x_bbox_y'
        else:
            pt, pm = bp[ki], 'bbox_bottom_center'
    prediction = dict(release=frame_ref(rec[ri]), nominal_keyframe=frame_ref(rec[ki]),
        keyframe=frame_ref(rec[ki]), ground_contact_point=pt, release_method=rm,
        keyframe_method=km, point_method=pm, release_reliability=rr, keyframe_reliability=kr,
        localization_status='unavailable' if pt is None else 'estimated' if kr=='supported' else 'uncertain',
        raw_release_fit=raw_r, raw_takeoff_fit=tf is not None,
        # Historical field name: this is elapsed release-to-keyframe time,
        # NOT a measurement of a missing-observation gap.
        person_observation_gap_s=None if pt is None else float(t[ri]-t[ki]))
    diagnostics = dict(bbox_release=bf, wrist_release=wf, takeoff=fits,
        selected_release_delta_bic=None if chosen is None else chosen['delta_bic'],
        selected_takeoff_delta_bic=None if tf is None else tf['delta_bic'])
    return prediction, diagnostics



def pose_inference(shot, model, device, metadata):
    import av
    records=shot['records']; out=[]; width,height=metadata['width'],metadata['height']
    origin=None
    with av.open(str(shot['clip'])) as container:
        for i,f in enumerate(container.decode(video=0)):
            if i>=len(records) or f.time is None or not math.isfinite(f.time) or (f.width,f.height)!=(width,height): raise ValueError('Invalid decoded clip')
            if origin is None: origin=float(f.time)
            if abs(float(f.time)-origin-records[i]['clip_timestamp'])>TIMESTAMP_TOLERANCE: raise ValueError('Clip timing mismatch')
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


def _safe_path(root, relative):
    p = (root / relative).resolve()
    if not p.is_relative_to(root):
        raise ValueError(f'Path escapes extraction directory: {relative}')
    return p


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_session(extraction_dir, tracked, shot_candidates, action_timeline):
    """Check Phase 5A/4 provenance and attach candidate evidence, no labels."""
    root = Path(extraction_dir).resolve()
    summary_path = root/'extraction_summary.json'
    summary = load_json(summary_path)
    meta = summary['metadata']
    if any(x['metadata'] != meta for x in (tracked, shot_candidates, action_timeline)):
        raise ValueError('Phase 4/5A metadata mismatch')
    candidates = {c['event_id']: c for c in shot_candidates['candidates']}
    if len(candidates) != len(shot_candidates['candidates']):
        raise ValueError('Duplicate candidate IDs')
    ids = [s['shot_id'] for s in summary['shots']]
    cids = [s['candidate_id'] for s in summary['shots']]
    if (len(ids) != len(set(ids)) or any(type(i) is not int or i < 1 for i in ids)
            or len(cids) != len(candidates) or set(cids) != set(candidates)):
        raise ValueError('Extraction must retain each candidate exactly once')
    shots = []
    for info in summary['shots']:
        sid = info['shot_id']
        candidate = candidates[info['candidate_id']]
        for k in ('source','peak_time','clip_start_time','clip_end_time'):
            if info[k] != candidate[k]:
                raise ValueError(f'Candidate mismatch: shot {sid}, {k}')
        clip = _safe_path(root, info['clip_path'])
        side = _safe_path(root, info['frames_path'])
        if not clip.is_file():
            raise FileNotFoundError(clip)
        payload = load_json(side)
        records = payload['frames']
        if payload['shot_id'] != sid or not records or len(records) != info['clip_frame_count']:
            raise ValueError(f'Invalid sidecar for shot {sid}')
        if records[0]['source_frame_id'] != info['first_source_frame_id'] or records[-1]['source_frame_id'] != info['last_source_frame_id']:
            raise ValueError(f'Source frame bounds mismatch: shot {sid}')
        for i, r in enumerate(records):
            t, fid, ct = r['source_timestamp'], r['source_frame_id'], r['clip_timestamp']
            if (r['clip_frame_id'] != i or type(fid) is not int or not 0 <= fid < len(tracked['frames'])
                    or not math.isfinite(t) or not info['clip_start_time'] <= t < info['clip_end_time']
                    or not math.isfinite(ct) or abs(ct-(t-records[0]['source_timestamp'])) > TIMESTAMP_TOLERANCE
                    or (i and (fid != records[i-1]['source_frame_id']+1 or t <= records[i-1]['source_timestamp'] or ct <= records[i-1]['clip_timestamp']))):
                raise ValueError(f'Invalid frame identity/timing: shot {sid}, frame {i}')
            tr = tracked['frames'][fid]
            if (tr['frame_id'] != fid or abs(tr['timestamp']-t) > TIMESTAMP_TOLERANCE
                    or any(tr[k] != r[k] for k in ('person','ball','hoop'))):
                raise ValueError(f'Sidecar/Phase 4 observation mismatch: shot {sid}, frame {i}')
        windows = [w for w in action_timeline['windows'] if info['clip_start_time'] <= w['center_time'] < info['clip_end_time']
                   and w.get('MViTv2-S', {}).get('shooting_score') is not None]
        shots.append(dict(info=info, clip=clip, records=records, candidate=candidate,
                          action_windows=windows, sidecar_sha256=_digest(side)))
    return meta, shots, dict(extraction_summary_sha256=_digest(summary_path),
                             sidecar_sha256={str(s['info']['shot_id']):s['sidecar_sha256'] for s in shots})


def export_frames(shot, metadata, prediction, folder):
    """Second sequential decode: save exactly the selected frames, no overlays."""
    import av
    import cv2
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    wanted = {'release_frame.png': prediction['release']['clip_frame_id'],
              'shot_frame.png': prediction['keyframe']['clip_frame_id']}
    records = shot['records']
    for key in ('release','keyframe'):
        r = prediction[key]
        idx = r['clip_frame_id']
        if not 0 <= idx < len(records) or frame_ref(records[idx]) != r:
            raise ValueError('Prediction does not identify an actual clip frame')
    origin = None
    count = 0
    saved = set()
    with av.open(str(shot['clip'])) as container:
        for i, f in enumerate(container.decode(video=0)):
            if i >= len(records) or f.time is None or not math.isfinite(f.time) or (f.width, f.height) != (metadata['width'], metadata['height']):
                raise ValueError('Invalid decoded clip')
            if origin is None:
                origin = float(f.time)
            if abs(float(f.time)-origin-records[i]['clip_timestamp']) > TIMESTAMP_TOLERANCE:
                raise ValueError('Clip timing mismatch during PNG export')
            count += 1
            names = [name for name, idx in wanted.items() if idx == i]
            if names:
                image = f.to_ndarray(format='bgr24')
                for name in names:
                    if not cv2.imwrite(str(folder/name), image):
                        raise OSError(f'Could not write {folder/name}')
                    saved.add(name)
    if count != len(records) or saved != set(wanted):
        raise ValueError('Incomplete decoded clip or PNG export')


class ShotFrameEstimator:
    """Run Phase 5B once per session, independent of development experiments.

    Output is a new directory, separate from Phase 5A: two PNGs and
    keyframes.json per shot, plus keyframe_summary.json. Phase 5C can merge
    the two directories later. No input clips or sidecars are modified.
    """
    def __init__(self, model_dir=None, device=None):
        self.model_path = (Path(model_dir) if model_dir is not None else DEFAULT_MODEL_DIR)/'yolo11m-pose.pt'
        self.device = device
        self._model = None

    def _load_model(self):
        if self._model is None:
            if not self.model_path.is_file():
                raise FileNotFoundError(self.model_path)
            # Follow the existing Stage 1 safe checkpoint loading policy.
            os.environ['ULTRALYTICS_SAFE_LOAD'] = '1'
            os.environ['TORCH_FORCE_WEIGHTS_ONLY_LOAD'] = '1'
            import torch
            from ultralytics import YOLO
            if self.device is None:
                self.device = ('cuda' if torch.cuda.is_available() else
                               'mps' if torch.backends.mps.is_available() else 'cpu')
            self._model = YOLO(str(self.model_path)).to(self.device)
        return self._model

    def process_session(self, extraction_dir, tracked, shot_candidates, action_timeline, output_dir):
        output_dir = Path(output_dir).resolve()
        if output_dir.exists():
            raise FileExistsError(output_dir)
        metadata, shots, provenance = load_session(extraction_dir, tracked, shot_candidates, action_timeline)
        started = perf_counter()
        load_started = perf_counter()
        model = self._load_model() if shots else None
        load_seconds = perf_counter()-load_started
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        results = []
        with tempfile.TemporaryDirectory(prefix='.keyframes-', dir=output_dir.parent) as tmp:
            root = Path(tmp)/'result'
            (root/'shots').mkdir(parents=True)
            for shot in shots:
                sid = shot['info']['shot_id']
                start = perf_counter()
                poses = pose_inference(shot, model, self.device, metadata)
                pose_seconds = perf_counter()-start
                start = perf_counter()
                prediction, diagnostics = estimate_frames(shot, poses, metadata)
                estimation_seconds = perf_counter()-start
                folder = root/'shots'/f'shot_{sid:03d}'
                start = perf_counter()
                export_frames(shot, metadata, prediction, folder)
                record = dict(shot_id=sid, candidate_id=shot['info']['candidate_id'],
                              **prediction, diagnostics=diagnostics,
                              release_frame_path=str((folder/'release_frame.png').relative_to(root)),
                              shot_frame_path=str((folder/'shot_frame.png').relative_to(root)),
                              keyframes_path=str((folder/'keyframes.json').relative_to(root)),
                              pose_frames=len(poses), matched_pose_frames=sum(p is not None for p in poses),
                              timing_seconds=dict(pose=pose_seconds, estimation=estimation_seconds,
                                                  image_export=perf_counter()-start))
                save_json(folder/'keyframes.json', record)
                results.append(record)
            result = dict(schema_version='1.0', metadata=metadata, provenance=provenance,
                configuration=dict(algorithm='local_physical_ls', bic_policy='hard_hard',
                    pose_model='yolo11m-pose.pt', pose_inference='full_clip', device=self.device,
                    pose_model_sha256=_digest(self.model_path) if shots else None,
                    observation_config=dict(CONFIG), regression_config=dict(CFG),
                    anchor_to_release_fallback_seconds=ANCHOR_TO_RELEASE_FALLBACK,
                    fallback_calibration_source='session_01.mp4'),
                summary=dict(shots=len(results), release_images=len(results), shot_images=len(results),
                    localized=sum(r['ground_contact_point'] is not None for r in results),
                    uncertain=sum(r['localization_status']=='uncertain' for r in results),
                    unavailable=sum(r['localization_status']=='unavailable' for r in results),
                    model_loading_seconds=load_seconds, elapsed_seconds=perf_counter()-started), shots=results)
            save_json(root/'keyframe_summary.json', result)
            if output_dir.exists():
                raise FileExistsError(output_dir)
            root.rename(output_dir)
        return result

