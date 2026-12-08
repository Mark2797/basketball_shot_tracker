"""Compact, editing-ready demo views. No new detection or tracking inference."""
import math
import numpy as np
import cv2

# Output duration in seconds, at the requested FPS. The source interval is
# fitted to the slot by default; a brief final hold aids reading.
GROUPED = {
    'input': ('00_demo_input', 2.5),
    'detection_merge': ('01_detection_and_merge', 3.0),
    'tracking_filter': ('02_tracking_and_kalman', 3.0),
    'hybrid': ('03_geometry_action_fusion', 3.0),
    'pose_keyframes': ('04_pose_and_keyframes', 3.0),
    'result': ('05_final_result', 3.5),
}


def active_interval(s, records, before=.25, after=.5):
    """Diagnostic selection interval; not a new production shot boundary."""
    lo=max(records[0]['source_timestamp'],s['keyframe']['source_timestamp']-before)
    hi=min(records[-1]['source_timestamp'],max(s['release']['source_timestamp'],s['peak_time'])+after)
    return lo,max(lo,hi)


def shot_metrics(s, records, width):
    ts=np.asarray([r['source_timestamp'] for r in records],float)
    observed=np.asarray([r['ball']['bbox'] is not None for r in records],bool)
    person=np.asarray([bool(r['person']) for r in records],bool)
    lo,hi=active_interval(s,records); active=(ts>=lo)&(ts<=hi)
    release=s['release']['source_timestamp']; peak=s['peak_time']; flight=(ts>=release)&(ts<=peak)
    def fraction(a,mask): return float(a[mask].mean()) if mask.any() else 0.
    dt=float(np.median(np.diff(ts))) if len(ts)>1 else 0.
    gap=0.; maxgap=0.
    for i in np.flatnonzero(active):
        gap=0. if observed[i] else gap+(float(ts[i+1]-ts[i]) if i+1<len(ts) else dt)
        maxgap=max(maxgap,gap)
    full=float(observed.mean()); core=fraction(observed,active); flying=fraction(observed,flight)
    person_cov=fraction(person,active); point=s['ground_contact_point']
    centered=0. if point is None else max(0.,1.-2.*abs(point[0]/width-.5))
    reliable=(s['source']=='both' and s['release_reliability']=='supported' and s['keyframe_reliability']=='supported' and s['localization_status']=='estimated')
    # Display-selection heuristic only, not detection accuracy. Prefer both
    # branches + supported fits, then observed coverage in the important interval.
    score=.43*core+.25*flying+.16*full+.08*person_cov+.08*centered-.1*min(maxgap,1.)
    return dict(shot_id=s['shot_id'],source=s['source'],localization=s['localization_status'],preferred=reliable,active_coverage=core,flight_coverage=flying,full_coverage=full,person_coverage=person_cov,max_gap_seconds=maxgap,score=score,active_start=lo,active_end=hi)


def rank_session(session, read, asset):
    root=session/'stage1_output'; m=read(root/'stage1_manifest.json'); result=[]
    for s in m['shots']:
        side=read(asset(root,s['frames_path'],m)); rec=side['frames']
        if side['shot_id']!=s['shot_id'] or len(rec)!=s['clip_frame_count'] or not rec:
            raise ValueError(f'Invalid frame sidecar: {session.name} shot {s["shot_id"]}')
        row=shot_metrics(s,rec,m['metadata']['width']); row['session']=session.name; result.append(row)
    return sorted(result,key=lambda r:(r['preferred'],r['score']),reverse=True)


def presentation_interval(d,view):
    s=d['shot']; ts=d['times']; k=s['keyframe']['source_timestamp']; r=s['release']['source_timestamp']; p=s['peak_time']
    if view=='pose_keyframes': lo,hi=k-.55,max(r+.6,k+.85)
    elif view=='result': lo,hi=k-.35,max(p,r)+.75
    else: lo,hi=k-.40,max(p,r)+.60
    lo=max(float(ts[0]),lo); hi=min(float(ts[-1]),hi)
    return lo,max(lo,hi)


def source_schedule(d,view,fps,speed):
    """Same chronological frames; no interpolation or fabricated observations.
    By default fit the full selected interval to the slot, including slow motion.
    An explicit speed is a lower bound; speed up if needed to fit the slot.
    Final result reserves its last ~0.65 s as a readable still when possible.
    """
    lo,hi=presentation_interval(d,view); duration=GROUPED[view][1]; n=max(1,round(duration*fps))
    hold=.65 if view=='result' else .15
    moving=max(1/fps,duration-hold); actual=max(0.01,(hi-lo)/moving) if speed is None else max(speed,(hi-lo)/moving)
    target=np.minimum(lo+np.arange(n)*actual/fps,hi)
    idx=np.clip(np.searchsorted(d['times'],target,side='right')-1,0,len(d['times'])-1)
    return idx,dict(source_start=float(d['times'][idx[0]]),source_end=float(d['times'][idx[-1]]),playback_speed=float(actual),duration=n/fps,frames=n)


def focus_bounds(d):
    """Fixed crop covering shooter, observed ball and hoop across active interval.
    Not a tracking operation; coordinates remain in the original frame.
    """
    lo,hi=presentation_interval(d,'result'); boxes=[]
    for r in d['records']:
        if not lo<=r['source_timestamp']<=hi: continue
        for kind in ('person','ball','hoop'):
            b=(r.get(kind) or {}).get('bbox')
            if b is not None: boxes.append(b)
    w,h=d['meta']['width'],d['meta']['height']
    if not boxes:return 0,0,w,h
    b=np.asarray(boxes,float); x0,y0=b[:,:2].min(axis=0); x1,y1=b[:,2:].max(axis=0)
    mx,my=(x0+x1)/2,(y0+y1)/2; cw=max(480.,(x1-x0)*1.16+60.); ch=max(350.,(y1-y0)*1.16+60.)
    # Wide fixed crop: fit rather than stretch.
    if cw/ch<1.45:cw=ch*1.45
    else:ch=cw/1.45
    cw=min(w,cw); ch=min(h,ch); x0=int(np.clip(mx-cw/2,0,w-cw)); y0=int(np.clip(my-ch/2,0,h-ch))
    return x0,y0,min(w,x0+math.ceil(cw)),min(h,y0+math.ceil(ch))


def render_group(d,i,frame,view,v):
    """Use shared drawing functions from visualize_shot; v is the parent module."""
    r=d['records'][i]; b=r['ball']; s=d['shot']; key=d['key']; ts=d['times']; now=r['source_timestamp']; cfg=d['configuration']
    bc=v.center(b['bbox']) if b['bbox'] is not None else None; pred=b['predicted_center']; hb=r['hoop']['bbox']; hc=v.center(hb) if hb is not None else None
    sub=f'{d["session"]} | Shot {s["shot_id"]:03d} | source {now:.3f} s | frame {r["source_frame_id"]}'
    titles={'input':'Input / Original shot footage','detection_merge':'02-03 / Detect and merge ball candidates','tracking_filter':'03 / Tracking and Kalman association','hybrid':'04 / Geometry + action recognition','pose_keyframes':'05B / Pose, release and pre-takeoff','result':'05D / Final Stage 1 output'}
    c=v.base(titles[view],sub); x0,y0,x1,y1=d['focus_bounds']
    def t(msg,x,y,scale=.78,color=v.WHITE):v.text(c,msg,(x,y),scale,color)
    def put(im,x,y,w,h,crop=True):return v.place(c,im[y0:y1,x0:x1] if crop else im,x,y,w,h)
    def title_at(msg,rect,scale=.87):t(msg,rect[0],rect[1]-15,scale)
    def center_text(msg,rect,y,scale=.74,color=v.WHITE):
        tw=v.cv2.getTextSize(msg,v.cv2.FONT_HERSHEY_SIMPLEX,scale,2)[0][0]
        t(msg,rect[0]+(rect[2]-tw)//2,y,scale,color)
    def tracked(im,trail_points=None):return v.tracking(im,r,trail_points,bounds=(x0,y0,x1,y1))
    def foot(msg):t(msg,44,1041,.73,v.MUTED)
    def trail():return [v.center(q['ball']['bbox']) if q['ball']['bbox'] is not None else None for q in d['records'][max(0,i-20):i+1]]
    if view=='input':
        put(frame,40,136,1840,866,False); foot('Original production clip | No overlays or inference changes'); return c
    if view=='detection_merge':
        raw=d['raw'][i]; clusters=d['merged'][i]; a=v.raw_boxes(frame.copy(),raw,True,False); z=frame.copy()
        # Person and hoop are context, not part of ball candidate counts.
        for obj in raw['persons']+raw['hoops']:
            v.box(a,obj['bbox'],v.MUTED);v.box(z,obj['bbox'],v.MUTED)
        v.cluster_colors(z,clusters,b)
        ra=put(a,40,212,900,455); rz=put(z,980,212,900,455)
        title_at('Raw ball candidates',ra,.94);title_at('Merged clusters + association',rz,.94)
        nr=len(v.combine_ball_candidates(raw)); nc=len(clusters); na=int(b['bbox'] is not None)
        t(f'{nr} raw detections  ->  {nc} clusters  ->  {na} accepted observation'+('s' if na!=1 else ''),44,156,.97,v.WHITE)
        focus=bc if bc is not None else (v.center(clusters[0]['bbox']) if clusters else pred)
        if focus is not None:
            # Same source region on both sides; no labels can obscure the ball.
            la=v.place(c,v.crop_focus(a,[focus],extent=140),40,710,900,245)
            lz=v.place(c,v.crop_focus(z,[focus],extent=140),980,710,900,245)
            title_at('Same ball-region detail',la,.72);title_at('Same ball-region detail',lz,.72)
        else:
            center_text('No ball candidate / prediction',ra,835,.85,v.MUTED)
            center_text('No merged candidate',rz,835,.85,v.MUTED)
        # Align legends to actual video left edges, not the containing cells.
        t('YOLOv8',ra[0],990,.74,v.GOLD);t('YOLO11m',ra[0]+170,990,.74,v.BLUE);t('Person ROI',ra[0]+355,990,.74,v.PINK)
        t('Accepted',rz[0],990,.76,v.GREEN);t('Unselected',rz[0]+220,990,.76,v.RED)
        foot('Merge spatial duplicates first; tracking selects at most one ball. Gray = person/hoop context.')
    elif view=='tracking_filter':
        img=tracked(frame.copy(),trail()); v.marker(img,pred,v.PINK,14);v.marker(img,bc,v.GREEN,8)
        if pred is not None and bc is not None:cv2.line(img,v.pt(pred),v.pt(bc),v.GOLD,3,cv2.LINE_AA)
        main_rect=put(img,40,190,1170,740);title_at('Tracked observations',main_rect,.88)
        t('Kalman association',1240,178,1.0);t('Pink: prior prediction',1240,230,.79,v.PINK);t('Green: accepted observation',1240,270,.79,v.GREEN);t('Gold: innovation',1240,310,.79,v.GOLD)
        inset=frame.copy();v.box(inset,b['bbox'],v.GREEN);v.marker(inset,pred,v.PINK,13);v.marker(inset,bc,v.GREEN,8)
        if pred is not None and bc is not None:cv2.line(inset,v.pt(pred),v.pt(bc),v.GOLD,3,cv2.LINE_AA)
        q=v.crop_focus(inset,[pred,bc],extent=180)
        if q is not None:
            qr=v.place(c,q,1240,365,600,470);title_at('Prediction / observation detail',qr,.72)
        else:t('No observation or prediction',1240,550,.8,v.MUTED)
        ds=b['mahalanobis_sq'];t(f'Ball: {b["status"]} | Sources: {b["source_count"]}',1240,905,.77)
        t(f'Mahalanobis d^2: {ds:.2f} / {d["tracking_config"]["ball_gate_d2"]:.2f}' if ds is not None else 'No accepted innovation',1240,945,.77,v.MUTED)
        foot('Observation trail breaks at missing frames | Predictions are diagnostics, not detections')
    elif view=='hybrid':
        im=tracked(frame.copy())
        if hc is not None:cv2.circle(im,v.pt(hc),round(cfg['geometry_distance_threshold']*math.hypot(d['meta']['width'],d['meta']['height'])),v.GOLD,3,cv2.LINE_AA)
        if bc is not None and hc is not None:cv2.line(im,v.pt(bc),v.pt(hc),v.GREEN,3,cv2.LINE_AA)
        main_rect=put(im,40,190,1170,690);title_at('Ball-to-hoop geometry',main_rect,.88)
        val=d['hoop'][i]; t(f'Ball-hoop distance: {val:.4f}' if np.isfinite(val) else 'Ball-hoop distance unavailable',main_rect[0],main_rect[1]+main_rect[3]+38,.9,v.GREEN)
        t(f'Candidate: {s["source"]} | Anchor: {s["peak_time"]:.2f} s',main_rect[0],main_rect[1]+main_rect[3]+76,.85)
        lo,hi=presentation_interval(d,'hybrid');mask=(ts>=lo)&(ts<=hi)
        v.plot(c,(1230,155,650,360),ts[mask],d['hoop'][mask],'Geometry / normalized distance',now,cfg['geometry_distance_threshold'],[(s['peak_time'],v.BLUE)] if d['candidate']['geometry_event_id'] is not None else [])
        wx,wy=v.score_data(d); wm=(wx>=lo-.4)&(wx<=hi+.4)
        v.plot(c,(1230,535,650,360),wx[wm],wy[wm],'MViTv2-S / shooting score',now,cfg['shooting_threshold'],ylim=(0,1))
        if len(wx):
            j=int(np.argmin(abs(wx-now))); sc=wy[j]; t(f'Nearest shooting score: {sc:.2f}' if np.isfinite(sc) else 'Window unavailable',1240,930,.80,v.GREEN)
            model=d['windows'][j]['MViTv2-S']
            if model and model['top_predictions']:
                top=model['top_predictions'][0];t(f'Top class: {top["label"][:29]} ({top["score"]:.2f})',1240,970,.66,v.MUTED)
        foot('Geometry + window-level action evidence | Gold = thresholds | White = current source time')
    elif view=='pose_keyframes':
        im=frame.copy(); p=r['person'];kp=d['pose'][i];v.draw_skeleton(im,kp)
        point=d['pose_points'][i] if d['pose_points'][i] is not None else d['bbox_points'][i]
        if p:v.box(im,p['bbox'],v.BLUE)
        v.marker(im,point,v.GREEN,12)
        if p:
            x,y,xx,yy=map(int,p['bbox']); padx=max(25,int((xx-x)*.35));pady=max(30,int((yy-y)*.2)); crop=im[max(0,y-pady):min(im.shape[0],yy+pady),max(0,x-padx):min(im.shape[1],xx+padx)]
            if crop.size:pr=v.place(c,crop,48,190,1050,700)
            else:pr=put(im,48,190,1050,700)
        else:pr=put(im,48,190,1050,700)
        title_at('YOLO11m-Pose replay' if d.get('pose_enabled') else 'Pose replay disabled',pr,.84)
        t('Pink: ankles | Green: current foot proxy' if d.get('pose_enabled') else 'Green: bbox foot proxy (no pose replay)',max(48,pr[0]-100),940,.77,v.MUTED)
        diag=key['diagnostics']; rm=key['release_method'];km=key['keyframe_method']; release=s['release']['source_timestamp'];takeoff=s['keyframe']['source_timestamp']; name=km.removesuffix('_change_point')
        rf=diag.get('wrist_release') if rm=='wrist_change_point' else diag.get('bbox_release') if rm=='bbox_change_point' else None;tf=diag['takeoff'].get(name) if km.endswith('_change_point') else None
        def local(rect,y,label,anchor,col,fit):
            mask=np.abs(ts-anchor)<=.65
            if fit is not None:
                a,z=fit['support'];mask[a:z+1]=True;label+=f' | BIC +{fit["delta_bic"]:.1f}'
            if not np.isfinite(y[mask]).any():label+=' (fit only)'
            v.plot(c,rect,ts[mask],y[mask],label,now,anchors=[(anchor,col)],fit=v.hinge(d,fit))
        local((1120,155,760,395),d['wrist'] if rm=='wrist_change_point' else d['bbox_dist'],'Release separation',release,v.PINK,rf)
        local((1120,570,760,395),d['foot_signals'].get(name,d['foot_signals']['bbox']),'Pre-takeoff signal',takeoff,v.BLUE,tf)
        foot('Saved production fits (gold) | Release (pink) | Pre-takeoff (blue) | Replay signals when available')
    elif view=='result':
        im=tracked(frame.copy()); main_rect=put(im,40,184,1100,705)
        title_at('Final extracted shot',main_rect,.88)
        gp=s['ground_contact_point']
        # Actual exported keyframes, aligned labels to the fitted rectangles.
        ar=put(d['final_images'][0],1180,190,700,330);br=put(d['final_images'][1],1180,595,700,330)
        title_at('Pre-takeoff / ground point',ar,.83);title_at('Release frame',br,.83)
        t(f'Location: ({gp[0]:.1f}, {gp[1]:.1f}) px' if gp is not None else 'Location unavailable',main_rect[0],main_rect[1]+main_rect[3]+38,.95,v.GREEN)
        t(f'{s["localization_status"]} | release {s["release"]["source_timestamp"]:.2f}s | pre-takeoff {s["keyframe"]["source_timestamp"]:.2f}s',main_rect[0],main_rect[1]+main_rect[3]+76,.77)
        foot('Saved clip and keyframes (zoomed for display) | Make/Miss and court projection remain Stage 2')

    return c
