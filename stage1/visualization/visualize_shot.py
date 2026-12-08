"""Render editing-ready diagnostic clips from one finalized Stage 1 shot.
Run from the repository root: python -m stage1.visualization.visualize_shot --help
This module never changes Stage 1 outputs or reruns full-video inference.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import sys

from . import grouped

import cv2
import numpy as np

from stage1_pipeline.object_tracker import combine_ball_candidates, merge_ball_candidates
from stage1_pipeline.shot_detector import _geometry_arrays
from stage1_pipeline.shot_frame_estimator import (
    ShotFrameEstimator, pose_inference, extract_features, foot_signals, estimate_frames,
    CONFIG as POSE_CONFIG, CFG as FIT_CONFIG,
)

VIEWS = {
    'detection': '01_raw_detections', 'merge': '02_before_after_merge',
    'tracking': '03_object_tracking', 'kalman': '04_kalman_prediction',
    'geometry': '05_geometry_detection', 'action': '06_action_recognition',
    'fusion': '07_hybrid_shot_detection', 'pose': '08_pose_and_feet',
    'keyframes': '09_keyframe_estimation', 'final': '10_final_result',
}
W, H = 1920, 1080
BG=(24,19,15); PANEL=(39,32,27); WHITE=(244,245,245); MUTED=(175,174,169)
BLUE=(255,178,82); GREEN=(100,218,100); GOLD=(70,199,255); PINK=(210,115,255); RED=(110,115,255); ORANGE=(70,150,255)
SOURCE_COLORS={'primary_balls':GOLD,'fallback_balls':BLUE,'roi_balls':PINK}
EDGES=[(0,1),(0,2),(1,3),(2,4),(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def asset(root, path, manifest):
    p=(root/path).resolve()
    if not p.is_relative_to(root.resolve()) or not p.is_file():
        raise ValueError(f'Missing or unsafe asset: {path}')
    if manifest['artifact_sha256'].get(path)!=sha(p):
        raise ValueError(f'Asset hash mismatch: {path}')
    return p


def load_shot(session, shot_id):
    root=session/'stage1_output'; inter=session/'stage1_intermediate'
    m=read(root/'stage1_manifest.json'); run=read(inter/'run.json')
    if m['schema_version']!='1.0' or run['status']!='completed' or run['source_sha256']!=m['source_sha256']:
        raise ValueError('Expected matching completed production output (schema 1.0)')
    package=Path(__file__).resolve().parents[2]/'stage1_pipeline'
    for name in ('object_tracker.py','shot_detector.py','shot_frame_estimator.py','action_recognizer.py'):
        if run['module_sha256'].get(name)!=sha(package/name):
            raise ValueError(f'Production module changed since run: {name}')
    shot=next((s for s in m['shots'] if s['shot_id']==shot_id),None)
    if shot is None: raise ValueError(f'Shot {shot_id} not found. IDs: {[s["shot_id"] for s in m["shots"]]}')
    paths={k:asset(root,shot[k],m) for k in ('clip_path','frames_path','keyframes_path','release_frame_path','shot_frame_path')}
    side=read(paths['frames_path']); key=read(paths['keyframes_path']); records=side['frames']
    if side['shot_id']!=shot_id or key['shot_id']!=shot_id or len(records)!=shot['clip_frame_count'] or not records:
        raise ValueError('Mismatched shot IDs or frame count')
    if any(key[k]!=shot[k] for k in ('release','keyframe','ground_contact_point','localization_status')):
        raise ValueError('Keyframe/manifest mismatch')
    raw=read(inter/'raw_detections.json'); tracked=read(inter/'tracked_detections.json')
    actions=read(inter/'action_timeline.json'); candidates=read(inter/'shot_candidates.json')
    if any(p['metadata']!=m['metadata'] for p in (raw,tracked,actions,candidates)):
        raise ValueError('Metadata mismatch between intermediate caches and final manifest')
    if candidates['configuration']!=m['configuration']['shot_detection']:
        raise ValueError('Candidate configuration differs from manifest')
    candidate=next(c for c in candidates['candidates'] if c['event_id']==shot['candidate_id'])
    if any(candidate[k]!=shot[k] for k in ('source','peak_time','clip_start_time','clip_end_time')):
        raise ValueError('Candidate/manifest mismatch')
    cfg=tracked['configuration']; raws=[]; merged=[]; ids=[]
    for i,r in enumerate(records):
        fid=r['source_frame_id']; rr=raw['frames'][fid]; tr=tracked['frames'][fid]
        if r['clip_frame_id']!=i or rr['frame_id']!=fid or tr['frame_id']!=fid or abs(rr['timestamp']-r['source_timestamp'])>2e-6 or abs(tr['timestamp']-r['source_timestamp'])>2e-6 or any(tr[k]!=r[k] for k in ('person','hoop','ball')):
            raise ValueError(f'Cache/sidecar mismatch: source frame {fid}')
        clusters=merge_ball_candidates(combine_ball_candidates(rr),cfg['ball_duplicate_iou'],cfg['ball_duplicate_normalized_distance'],cfg['ball_duplicate_size_similarity'])
        b=r['ball']; selected=b['bbox']
        if selected is not None and not any(np.allclose(c['bbox'],selected,rtol=0,atol=1e-6) and c['sources']==b['sources'] for c in clusters):
            raise ValueError(f'Cached accepted box not reproduced by merging at frame {fid}')
        raws.append(rr); merged.append(clusters); ids.append(fid)
    _,_,hoop,person=_geometry_arrays(tracked)
    ts=np.array([r['source_timestamp'] for r in records]); ct=np.array([r['clip_timestamp'] for r in records])
    if np.any(np.diff(ct)<=0) or np.any(np.diff(ts)<=0): raise ValueError('Non-increasing timestamps')
    windows=[w for w in actions['windows'] if shot['clip_start_time']<=w['center_time']<shot['clip_end_time']]
    return dict(session=session.name,root=root,manifest=m,run=run,shot=shot,key=key,paths=paths,records=records,raw=raws,merged=merged,candidate=candidate,configuration=candidates['configuration'],tracking_config=cfg,windows=windows,geometry_events=candidates['geometry_events'],action_partitions=candidates['action_partitions'],times=ts,clip_times=ct,hoop=hoop[ids],person=person[ids],meta=m['metadata'])


def text(im,s,xy,scale=.75,color=WHITE,thick=2):
    cv2.putText(im,str(s),tuple(map(int,xy)),cv2.FONT_HERSHEY_SIMPLEX,scale,color,thick,cv2.LINE_AA)


def pt(p): return tuple(np.rint(p).astype(int))
def center(b): return (np.array(b[:2])+b[2:])/2

def box(im,b,color,label=None,thick=3):
    if b is None: return
    x,y,x2,y2=np.rint(b).astype(int)
    cv2.rectangle(im,(x,y),(x2,y2),color,thick,cv2.LINE_AA)
    if label: draw_labels(im,[(b,color,label)])


def draw_labels(im,items,bounds=None):
    """Place labels inside the visible crop, avoiding other labels and boxes.
    If no clear space remains, omit the label rather than cover the evidence.
    """
    h,w=im.shape[:2]; L,T,R,B=bounds or (0,0,w,h)
    occupied=[]; boxes=[tuple(map(float,b)) for b,_,_ in items if b is not None]
    def overlaps(a,b):return a[0]<b[2] and a[2]>b[0] and a[1]<b[3] and a[3]>b[1]
    for b,color,label in items:
        if b is None or not label: continue
        x,y,x2,y2=map(int,b); scale=.65
        (tw,th),bl=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,scale,2)
        ww,hh=tw+12,th+bl+10
        if R-L<ww+4 or B-T<hh+4:continue
        candidates=[(x,y-hh-4),(x,y2+4),(x2+5,y),(x-ww-5,y),(x2+5,y2-hh),(x-ww-5,y2-hh)]
        candidates += [(x,y-hh-4-j*(hh+4)) for j in range(1,4)]
        candidates += [(x,y2+4+j*(hh+4)) for j in range(1,4)]
        for xx,yy in candidates:
            xx=int(np.clip(xx,L+2,R-ww-2)); yy=int(np.clip(yy,T+2,B-hh-2)); rect=(xx,yy,xx+ww,yy+hh)
            if any(overlaps(rect,z) for z in occupied+boxes):continue
            cv2.rectangle(im,(xx,yy),(xx+ww,yy+hh),BG,-1)
            text(im,label,(xx+6,yy+th+5),scale,color)
            occupied.append(rect);break


def accepted_cluster(cluster,ball):
    return (ball['bbox'] is not None and
            cluster['sources']==ball['sources'] and
            np.allclose(cluster['bbox'],ball['bbox'],rtol=0,atol=1e-6))


def cluster_colors(im,clusters,ball):
    for cl in clusters:
        box(im,cl['bbox'],GREEN if accepted_cluster(cl,ball) else RED,thick=4)
    return im

def marker(im,p,color,r=9):
    if p is None: return
    cv2.circle(im,pt(p),r,color,3,cv2.LINE_AA)
    cv2.circle(im,pt(p),2,color,-1,cv2.LINE_AA)


def fitted_rect(im,x,y,w,h):
    ih,iw=im.shape[:2]; s=min(w/iw,h/ih); ww,hh=max(1,round(iw*s)),max(1,round(ih*s))
    return x+(w-ww)//2,y+(h-hh)//2,ww,hh


def place(canvas,im,x,y,w,h):
    xx,yy,ww,hh=fitted_rect(im,x,y,w,h)
    canvas[yy:yy+hh,xx:xx+ww]=cv2.resize(im,(ww,hh),interpolation=cv2.INTER_AREA if ww<im.shape[1] else cv2.INTER_LINEAR)
    return xx,yy,ww,hh


def base(title,subtitle):
    im=np.full((H,W,3),BG,dtype=np.uint8); text(im,title,(42,58),1.30,WHITE,3); text(im,subtitle,(44,100),.75,MUTED); cv2.line(im,(42,120),(1878,120),PANEL,3); return im


def tracking(im,r,trail=None,bounds=None,show_status=True):
    p=r['person']; h=r['hoop']; b=r['ball']
    items=[((p or {}).get('bbox'),BLUE,'person'),(h['bbox'],GOLD,'hoop: '+h['status'] if show_status else 'hoop'),(b['bbox'],GREEN,'ball: '+b['status'] if show_status else 'ball')]
    if trail:
        for j in range(1,len(trail)):
            a,c=trail[j-1],trail[j]
            if a is not None and c is not None: cv2.line(im,pt(a),pt(c),GREEN,3,cv2.LINE_AA)
    for bb,col,_ in items:box(im,bb,col)
    draw_labels(im,items,bounds)
    return im

def raw_boxes(im,raw,balls_only=False,labels=True):
    if not balls_only:
        for k,c in [('persons',BLUE),('hoops',GREEN)]:
            for d in raw[k]: box(im,d['bbox'],c,f'{d["class"]} {d["confidence"]:.2f}')
    for k,c in SOURCE_COLORS.items():
        for d in raw[k]: box(im,d['bbox'],c,f'{d["confidence"]:.2f}' if labels else None)
    return im


def draw_skeleton(im,kp):
    if kp is None: return
    k=np.asarray(kp); valid=(k[:,2]>=POSE_CONFIG['keypoint_conf']) & np.isfinite(k).all(axis=1)
    for a,b in EDGES:
        if valid[a] and valid[b]: cv2.line(im,pt(k[a,:2]),pt(k[b,:2]),GOLD,4,cv2.LINE_AA)
    for j in np.flatnonzero(valid): cv2.circle(im,pt(k[j,:2]),5,PINK if j in (15,16) else GREEN,-1,cv2.LINE_AA)


def plot(canvas,rect,x,y,title,now=None,threshold=None,anchors=(),ylim=None,color=GREEN,fit=None):
    X,Y,WW,HH=rect; cv2.rectangle(canvas,(X,Y),(X+WW,Y+HH),PANEL,-1)
    scale=min(.84,(WW-36)/max(1,cv2.getTextSize(title,cv2.FONT_HERSHEY_SIMPLEX,1.,2)[0][0])); text(canvas,title,(X+18,Y+34),scale)
    l,r,t,b=X+92,X+WW-26,Y+62,Y+HH-52
    x=np.asarray(x,dtype=float); y=np.asarray(y,dtype=float); finite=np.isfinite(x)&np.isfinite(y)
    if len(x)==0: text(canvas,'No available evidence',(l,t+40),.68,MUTED); return
    xmin,xmax=float(x.min()),float(x.max()); xmax=max(xmax,xmin+.01)
    if ylim is None:
        vals=y[finite].tolist()+([] if threshold is None else [threshold])
        if fit is not None: vals+=list(fit[1])
        ymin,ymax=(min(vals),max(vals)) if vals else (0.,1.)
        pad=max((ymax-ymin)*.12,.005); ymin-=pad; ymax+=pad
    else: ymin,ymax=ylim
    def xy(a,v): return (round(l+(a-xmin)/(xmax-xmin)*(r-l)),round(b-(v-ymin)/max(ymax-ymin,1e-9)*(b-t)))
    for j in range(3):
        v=ymin+(ymax-ymin)*j/2; yy=xy(xmin,v)[1]; cv2.line(canvas,(l,yy),(r,yy),(75,68,62),1); 
        label=f'{v:.2f}'; scale=.60
        while cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,scale,1)[0][0]>l-X-14 and scale>.15: scale*=.95
        tw=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,scale,1)[0][0]
        text(canvas,label,(l-10-tw,yy+6),scale,MUTED,1)
    if threshold is not None and ymin<=threshold<=ymax: cv2.line(canvas,xy(xmin,threshold),xy(xmax,threshold),GOLD,2,cv2.LINE_AA)
    for j in range(len(x)):
        if not finite[j]: continue
        p=xy(x[j],y[j]); cv2.circle(canvas,p,3,color,-1,cv2.LINE_AA)
        if j and finite[j-1]: cv2.line(canvas,xy(x[j-1],y[j-1]),p,color,2,cv2.LINE_AA)
    if fit is not None:
        fx,fy=fit
        for j in range(1,len(fx)): cv2.line(canvas,xy(fx[j-1],fy[j-1]),xy(fx[j],fy[j]),GOLD,3,cv2.LINE_AA)
    for at,ac in anchors:
        if xmin<=at<=xmax: cv2.line(canvas,xy(at,ymin),xy(at,ymax),ac,2,cv2.LINE_AA)
    if now is not None and xmin<=now<=xmax: cv2.line(canvas,xy(now,ymin),xy(now,ymax),WHITE,2,cv2.LINE_AA)
    text(canvas,f'{xmin:.2f}s',(l,b+28),.60,MUTED,1); 
    label=f'{xmax:.2f}s'; tw=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,.60,1)[0][0]
    text(canvas,label,(r-tw,b+28),.60,MUTED,1)


def score_data(d):
    w=d['windows']; return np.array([r['center_time'] for r in w]),np.array([np.nan if r['MViTv2-S'] is None else r['MViTv2-S']['shooting_score'] for r in w])


def hinge(d,fit):
    if fit is None: return None
    ts=d['times']; a,b,c=fit['coefficients']; lo,hi=fit['support']; tau=ts[fit['index']]; x=ts[lo:hi+1]; return x,a+b*(x-tau)+c*np.maximum(x-tau,0)


def crop_focus(im,points,extent=190):
    valid=[p for p in points if p is not None]
    if not valid: return None
    x,y=np.mean(valid,axis=0); h,w=im.shape[:2]; x=int(np.clip(x-extent/2,0,max(0,w-extent))); y=int(np.clip(y-extent/2,0,max(0,h-extent))); return im[y:y+extent,x:x+extent]


def render(d,i,frame,view):
    r=d['records'][i]; raw=d['raw'][i]; b=r['ball']; s=d['shot']; key=d['key']; now=r['source_timestamp']; ts=d['times']; cfg=d['configuration']; subtitle=f'{d["session"]}  |  Final shot {s["shot_id"]:03d}  |  source frame {r["source_frame_id"]:05d}  |  {now:.3f} s'
    title={'detection':'02 / Multi-source object detection','merge':'03 / Complete-link bounding box merging','tracking':'03 / Selected observations and tracking','kalman':'03 / Kalman prediction and association','geometry':'04 / Ball-to-hoop geometry','action':'04 / MViTv2-S action recognition','fusion':'04 / Hybrid event fusion','pose':'05 / Pose and ground-point evidence','keyframes':'05B / Local hinge least-squares fitting + BIC model selection','final':'05 / Final Stage 1 result'}[view]
    c=base(title,subtitle); img=frame.copy(); bc=center(b['bbox']) if b['bbox'] is not None else None; pred=b['predicted_center']; h=r['hoop']['bbox']; hc=center(h) if h is not None else None
    def footer(msg): text(c,msg,(44,1040),.72,MUTED)
    def big(im): place(c,im,40,132,1840,860)
    def left(im): place(c,im,40,150,1180,740)
    if view=='detection':
        raw_boxes(img,raw); big(img); footer('Gold: basketball YOLOv8 ball   |   Blue: YOLO11m full frame   |   Pink: YOLO11m person ROI   |   Green: hoop')
    elif view=='merge':
        a=raw_boxes(frame.copy(),raw,True,False); z=frame.copy(); clusters=d['merged'][i]
        cluster_colors(z,clusters,b)
        ra=place(c,a,42,190,900,510); rz=place(c,z,978,190,900,510)
        text(c,'Before: raw candidates',(ra[0],ra[1]-15),.9); text(c,'After: merged + association',(rz[0],rz[1]-15),.9)
        focus=bc if bc is not None else (center(clusters[0]['bbox']) if clusters else None)
        if focus is not None:
            za=frame.copy()
            cluster_colors(za,clusters,b)
            for im,x in [(a,310),(za,1245)]: place(c,crop_focus(im,[focus]),x,705,280,280)
        footer(f'{len(combine_ball_candidates(raw))} raw -> {len(clusters)} clusters -> {int(b["bbox"] is not None)} accepted | Green: selected | Red: unselected')
    elif view=='tracking':
        trail=[center(q['ball']['bbox']) if q['ball']['bbox'] is not None else None for q in d['records'][max(0,i-18):i+1]]
        big(tracking(img,r,trail)); footer(f'Ball: {b["status"]}    |    Sources: {b["source_count"]}    |    Trail: accepted observations only (gaps not interpolated)')
    elif view=='kalman':
        tracking(img,r); marker(img,pred,PINK,14); marker(img,bc,GREEN,8)
        if pred is not None and bc is not None: cv2.line(img,pt(pred),pt(bc),GOLD,3,cv2.LINE_AA)
        left(img); text(c,'Prediction vs observation',(1240,180),.9); text(c,'Pink: prior predicted center',(1240,230),.7,PINK); text(c,'Green: accepted observation',(1240,267),.7,GREEN); text(c,'Gold: accepted innovation',(1240,304),.7,GOLD)
        inset=frame.copy(); box(inset,b['bbox'],GREEN); marker(inset,pred,PINK,14); marker(inset,bc,GREEN,8)
        if pred is not None and bc is not None: cv2.line(inset,pt(pred),pt(bc),GOLD,3,cv2.LINE_AA)
        q=crop_focus(inset,[pred,bc]);
        if q is not None: place(c,q,1260,340,570,500)
        ds=b['mahalanobis_sq']; err=b['association_error']; footer(f'Status: {b["status"]}  |  d^2: {ds:.3f} / {d["tracking_config"]["ball_gate_d2"]}' if ds is not None else f'Status: {b["status"]}  |  No accepted innovation diagnostic')
    elif view=='geometry':
        tracking(img,r)
        if hc is not None: cv2.circle(img,pt(hc),round(cfg['geometry_distance_threshold']*math.hypot(d['meta']['width'],d['meta']['height'])),GOLD,3,cv2.LINE_AA)
        if bc is not None and hc is not None: cv2.line(img,pt(bc),pt(hc),GREEN,3,cv2.LINE_AA); marker(img,bc,GREEN); marker(img,hc,GOLD)
        left(img); plot(c,(1230,180,650,380),ts,d['hoop'],'Ball-hoop distance / diagonal',now,cfg['geometry_distance_threshold'],[(s['peak_time'],BLUE)] if d['candidate']['geometry_event_id'] is not None else [])
        plot(c,(1230,590,650,370),ts,d['person'],'Ball-person distance / person height',now,cfg['separation_threshold'],color=BLUE)
        val=d['hoop'][i]; footer(f'Near-hoop gate: {cfg["geometry_distance_threshold"]:.3f}  |  Current: {val:.4f}' if np.isfinite(val) else 'No observed ball-hoop distance for this frame')
    elif view in ('action','fusion'):
        left(img if view=='action' else tracking(img,r)); wx,wy=score_data(d); plot(c,(1230,170,650,380),wx,wy,'Shooting score (2 s windows)',now,cfg['shooting_threshold'],ylim=(0,1))
        if len(wx):
            j=int(np.argmin(abs(wx-now))); window=d['windows'][j]; model=window['MViTv2-S']; text(c,f'Nearest window center: {wx[j]:.2f} s',(1230,590),.67,MUTED)
            if model:
                for k,p in enumerate(model['top_predictions'][:3]): text(c,f'{p["label"][:28]}: {p["score"]:.3f}',(1230,630+k*35),.64,GREEN if k==0 else WHITE)
            else: text(c,'Window unavailable',(1230,630),.7,MUTED)
        if view=='fusion':
            plot(c,(1230,755,650,210),ts,d['hoop'],'Geometry evidence',now,cfg['geometry_distance_threshold'],[(s['peak_time'],BLUE)] if d['candidate']['geometry_event_id'] is not None else [])
            footer(f'Final candidate: {s["source"]}   |   clip {s["clip_start_time"]:.2f} - {s["clip_end_time"]:.2f}s   |   event anchor {s["peak_time"]:.2f}s')
        else: footer('Window-level softmax scores, not per-frame predictions. White cursor = current source time.')
    elif view=='pose':
        kp=d['pose'][i]; draw_skeleton(img,kp); p=r['person']; point=d['pose_points'][i] if d['pose_points'][i] is not None else d['bbox_points'][i]
        if p: box(img,p['bbox'],BLUE)
        if point is not None: marker(img,point,GREEN,12)
        left(img)
        if p:
            x1,y1,x2,y2=map(int,p['bbox']); crop=img[max(0,y1-20):min(img.shape[0],y2+25),max(0,x1-25):min(img.shape[1],x2+25)]
            if crop.size: place(c,crop,1240,190,630,740)
        footer('Replayed YOLO11m-Pose  |  Pink: ankles  |  Green: current foot proxy (not necessarily ground contact)')
    elif view=='keyframes':
        left(tracking(img,r)); diag=key['diagnostics']; rm=key['release_method']; km=key['keyframe_method']; release=key['release']['source_timestamp']; takeoff=key['keyframe']['source_timestamp']
        rf=diag['wrist_release'] if rm=='wrist_change_point' else diag['bbox_release'] if rm=='bbox_change_point' else None; name=km.removesuffix('_change_point'); tf=diag['takeoff'].get(name) if km.endswith('_change_point') else None
        ry=d['wrist'] if rm=='wrist_change_point' else d['bbox_dist']; ty=d['foot_signals'].get(name,d['foot_signals']['bbox'])
        def local_plot(rect,y,label,anchor,ac,fit):
            mask=np.abs(ts-anchor)<=.7
            if fit is not None:
                lo,hi=fit['support']; mask[lo:hi+1]=True; label+=f' | BIC gain {fit["delta_bic"]:.1f}'
            if not np.isfinite(y[mask]).any(): label+=' (fit only)'
            plot(c,rect,ts[mask],y[mask],label,now,anchors=[(anchor,ac)],fit=hinge(d,fit))
        local_plot((1230,170,650,370),ry,'Release separation',release,PINK,rf)
        local_plot((1230,565,650,390),ty,'Takeoff upward signal',takeoff,BLUE,tf)
        footer('Saved LS hinge fits (gold); current time (white); release (pink); pre-takeoff (blue). BIC gain > 0 favors hinge.')
    elif view=='final':
        tracking(img,r); left(img); text(c,'Exported pre-takeoff frame',(1230,172),.8); text(c,'Exported release frame',(1230,565),.8)
        place(c,d['final_images'][0],1230,188,650,350); place(c,d['final_images'][1],1230,585,650,350)
        gp=s['ground_contact_point']; g='unavailable' if gp is None else f'({gp[0]:.1f}, {gp[1]:.1f}) px'; footer(f'Ground point: {g}  |  {s["localization_status"]}  |  Make/Miss and court projection are Stage 2')
    return c


def probe_frames(path):
    p=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_frames','-show_entries','frame=best_effort_timestamp_time,width,height','-of','json',str(path)],capture_output=True,text=True,check=True)
    return json.loads(p.stdout)['frames']


def decode(path,d):
    cap=cv2.VideoCapture(str(path)); count=0
    try:
        if not cap.isOpened(): raise ValueError(f'Cannot open {path}')
        while True:
            ok,im=cap.read()
            if not ok: break
            if count>=len(d['records']) or im.shape[:2]!=(d['meta']['height'],d['meta']['width']): raise ValueError('Decoded frame mismatch')
            yield count,im; count+=1
        if count!=len(d['records']): raise ValueError(f'Decoded {count} frames; expected {len(d["records"])}')
    finally: cap.release()


def write_view(d,view,path,fps,speed,width):
    # Output only is CFR for editing. Select source frames by actual timestamps.
    if view in grouped.GROUPED:
        idx, schedule = grouped.source_schedule(d,view,fps,speed)
    else:
        idx, schedule = None, None
    ct=d['clip_times']; end=ct[-1]+(np.median(np.diff(ct)) if len(ct)>1 else 1/fps)
    detail_speed=1.0 if speed is None else speed
    target=np.arange(max(1,math.ceil(end/detail_speed*fps)))*detail_speed/fps
    if idx is None: idx=np.clip(np.searchsorted(ct,target,side='right')-1,0,len(ct)-1)
    counts=np.bincount(idx,minlength=len(ct)); height=width*9//16
    cmd=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','bgr24','-video_size',f'{width}x{height}','-framerate',str(fps),'-i','-','-an','-c:v','libx264','-threads','2','-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
    with tempfile.TemporaryFile() as log:
        p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=log)
        try:
            for i,im in decode(d['paths']['clip_path'],d):
                if not counts[i]: continue
                frame=grouped.render_group(d,i,im,view,sys.modules[__name__]) if view in grouped.GROUPED else render(d,i,im,view)
                if width!=W: frame=cv2.resize(frame,(width,height),interpolation=cv2.INTER_AREA)
                chunk=frame.tobytes()
                for _ in range(counts[i]): p.stdin.write(chunk)
            p.stdin.close(); rc=p.wait()
            if rc: log.seek(0); raise RuntimeError(log.read().decode(errors='replace'))
        except BaseException:
            p.kill(); p.wait(); raise
    if len(probe_frames(path))!=len(idx): raise ValueError(f'Encoded frame count mismatch: {path}')
    return schedule if schedule is not None else {"frames":len(idx),"duration":len(idx)/fps}


def prepare(d,pose_enabled,model_dir,device):
    d['pose_enabled']=pose_enabled
    d['focus_bounds']=grouped.focus_bounds(d)
    d['pose_focus_bounds']=grouped.pose_focus_bounds(d)
    s=d['shot']; shot=dict(info=s,clip=d['paths']['clip_path'],records=d['records'],candidate=d['candidate'],action_windows=[w for w in d['windows'] if w['MViTv2-S'] is not None]); meta=d['meta']
    frames=probe_frames(shot['clip']); times=np.array([float(f['best_effort_timestamp_time']) for f in frames]);
    if len(times)!=len(d['records']) or not np.allclose(times-times[0],d['clip_times'],rtol=0,atol=2e-6) or any((f['width'],f['height'])!=(meta['width'],meta['height']) for f in frames): raise ValueError('Clip PTS or dimensions do not match sidecar')
    if pose_enabled:
        e=ShotFrameEstimator(model_dir,device); expected=d['manifest']['configuration']['keyframes']['pose_model_sha256']
        if sha(e.model_path)!=expected: raise ValueError('Pose checkpoint differs from production run')
        if POSE_CONFIG!=d['manifest']['configuration']['keyframes']['observation_config'] or FIT_CONFIG!=d['manifest']['configuration']['keyframes']['regression_config']: raise ValueError('Pose configuration differs from run')
        print('Replaying production pose inference for selected clip...',flush=True); pose=pose_inference(shot,e._load_model(),e.device,meta)
    else: pose=[None]*len(d['records'])
    d['pose_replay_comparison']=None
    if pose_enabled:
        replay,_=estimate_frames(shot,pose,meta)
        d['pose_replay_comparison']={k:{'saved':s[k],'replayed':replay[k]} for k in ('release','keyframe','ground_contact_point','localization_status')}
    d['pose']=pose; d['bbox_dist'],d['wrist'],d['bbox_points'],d['pose_points']=extract_features(shot,pose,meta); bb,aa,cc=foot_signals(shot,pose,meta); d['foot_signals']={'bbox':bb,'ankle':aa,'combined':cc}
    # Images and ground point are the actual final export, never replay estimates.
    a=cv2.imread(str(d['paths']['shot_frame_path'])); b=cv2.imread(str(d['paths']['release_frame_path']))
    if a is None or b is None: raise ValueError('Cannot decode final keyframe PNGs')
    marker(a,s['ground_contact_point'],GREEN,15); d['final_images']=[a,b]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('outputs/session_01'),help='Session folder; for --rank-shots may also be the outputs root')
    p.add_argument('--shot-id',type=int,default=None,help='Final exported shot ID; default: best ranked shot in selected session')
    p.add_argument('--output',type=Path)
    p.add_argument('--device',choices=['cpu','cuda','mps'],default=None)
    p.add_argument('--model-dir',type=Path)
    p.add_argument('--skip-pose',action='store_true')
    p.add_argument('--layout',choices=['grouped','detailed'],default='grouped')
    p.add_argument('--detail-level',choices=['presentation','technical'],default=None,help='Grouped text density (default presentation); detailed layout is the separate diagnostic renderer')
    p.add_argument('--views',nargs='+',choices=list(VIEWS)+list(grouped.GROUPED),default=None,help='Explicit views; overrides --layout')
    p.add_argument('--fps',type=int,default=30)
    p.add_argument('--speed',type=float,default=None,help='Default: fit grouped slots; detailed 1x. Explicit grouped speed may accelerate to fit.')
    p.add_argument('--width',type=int,choices=[960,1280,1920],default=1920)
    p.add_argument('--list-shots',action='store_true')
    p.add_argument('--rank-shots',action='store_true',help='Rank shots by cached observation coverage; no inference')
    a=p.parse_args()
    if a.rank_shots or a.list_shots:
        if a.list_shots and not a.rank_shots:
            m=read(a.input/'stage1_output/stage1_manifest.json')
            for s in m['shots']: print(s['shot_id'],s['source'],s['localization_status'],f'{s["clip_start_time"]:.2f}-{s["clip_end_time"]:.2f}s',s['ground_contact_point'])
            return
        sessions=[a.input] if (a.input/'stage1_output/stage1_manifest.json').is_file() else sorted(x for x in a.input.iterdir() if (x/'stage1_output/stage1_manifest.json').is_file())
        if not sessions: p.error('No session manifests found')
        rows=sorted([r for session in sessions for r in grouped.rank_session(session,read,asset)],key=lambda r:(r['preferred'],r['score']),reverse=True)
        print('Session       Shot  Core ball  Flight ball  Full ball  Max gap(s)  Both+supported  Rank score')
        for r in rows:
            print(f'{r["session"]:13s} {r["shot_id"]:4d} {r["active_coverage"]:10.1%} {r["flight_coverage"]:12.1%} {r["full_coverage"]:10.1%} {r["max_gap_seconds"]:11.3f} {str(r["preferred"]):15s} {r["score"]:.3f}')
        print('Core = pre-takeoff - 0.25s through event/release + 0.5s; flight = release to event anchor. Coverage is not ground-truth tracking accuracy or physical visibility.')
        return
    if not (1<=a.fps<=120 and (a.speed is None or (math.isfinite(a.speed) and .1<=a.speed<=4))): p.error('fps must be 1-120; speed must be 0.1-4')
    if a.output is None: p.error('--output is required for rendering')
    if a.output.exists(): p.error('Output directory must not already exist')
    if not all(shutil.which(x) for x in ('ffmpeg','ffprobe')): p.error('ffmpeg and ffprobe must be installed')
    if a.shot_id is None:
        rows=grouped.rank_session(a.input,read,asset)
        if not rows: p.error('Session contains no exported shots')
        a.shot_id=rows[0]['shot_id']; print(f'Auto-selected final shot {a.shot_id}: core ball coverage {rows[0]["active_coverage"]:.1%}',flush=True)
    d=load_shot(a.input,a.shot_id)
    d['detail_level']=a.detail_level or 'presentation'
    views=list(dict.fromkeys(a.views or (grouped.GROUPED if a.layout=='grouped' else VIEWS)))
    views=[v for v in views if not (v=='pose' and a.skip_pose)]
    if a.detail_level is not None and not any(v in grouped.GROUPED for v in views):
        p.error('--detail-level applies to grouped views; --layout detailed is the separate diagnostic renderer')
    pose_enabled=not a.skip_pose and any(v in ('pose','keyframes','pose_keyframes') for v in views)
    prepare(d,pose_enabled,a.model_dir,a.device)
    a.output.mkdir(parents=True); shutil.copy2(d['paths']['clip_path'],a.output/'00_original.mp4')
    report={'session':d['session'],'shot_id':a.shot_id,'source_sha256':d['manifest']['source_sha256'],'original_shot_id':d['shot']['original_shot_id'],'candidate_id':d['shot']['candidate_id'],'pose_replayed':pose_enabled,'pose_replay_comparison':d['pose_replay_comparison'],'matched_pose_frames':sum(x is not None for x in d['pose']),'detail_level':d['detail_level'] if any(v in grouped.GROUPED for v in views) else 'diagnostic','render_fps':a.fps,'requested_playback_speed':a.speed,'shot_selection':grouped.shot_metrics(d['shot'],d['records'],d['meta']['width']),'focus_bounds':d['focus_bounds'],'pose_focus_bounds':d['pose_focus_bounds'],'views':{},'status':'rendering'}
    try:
        for view in views:
            name=grouped.GROUPED[view][0] if view in grouped.GROUPED else VIEWS[view]
            path=a.output/(name+'.mp4'); print(f'Rendering {path.name}...',flush=True)
            report['views'][path.name]=write_view(d,view,path,a.fps,a.speed,a.width)
        i=d['shot']['keyframe']['clip_frame_id']; img=next(im for j,im in decode(d['paths']['clip_path'],d) if j==i)
        c=grouped.render_group(d,i,img,'result',sys.modules[__name__]) if any(v in grouped.GROUPED for v in views) else render(d,i,img,'final')
        if not cv2.imwrite(str(a.output/'final_result.png'),c): raise RuntimeError('Cannot write final_result.png')
        report['total_rendered_seconds']=sum(v['duration'] for v in report['views'].values())
        report['status']='completed'
    except BaseException:
        report['status']='failed'
        raise
    finally: (a.output/'visualization_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f'Completed: {a.output}',flush=True)

if __name__=='__main__': main()
