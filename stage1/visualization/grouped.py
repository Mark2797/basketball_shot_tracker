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


def pose_focus_bounds(d):
    """Stable padded shooter crop across the pose presentation interval."""
    lo,hi=presentation_interval(d,'pose_keyframes')
    first=max(0,int(np.searchsorted(d['times'],lo,side='right')-1))
    last=int(np.searchsorted(d['times'],hi,side='right'))
    boxes=[r['person']['bbox'] for r in d['records'][first:last]
           if r.get('person') and r['person'].get('bbox') is not None]
    w,h=d['meta']['width'],d['meta']['height']
    if not boxes: return d['focus_bounds']
    b=np.asarray(boxes,float); x0,y0=b[:,:2].min(axis=0); x1,y1=b[:,2:].max(axis=0)
    ph=max(1.,float(np.median(b[:,3]-b[:,1])))
    cw=max(x1-x0+.65*ph,.85*(y1-y0+.45*ph))
    ch=max(y1-y0+.45*ph,cw/.85)
    cw=min(w,int(math.ceil(cw))); ch=min(h,int(math.ceil(ch)))
    x=int(np.clip((x0+x1-cw)/2,0,w-cw)); y=int(np.clip((y0+y1-ch)/2,0,h-ch))
    return x,y,x+cw,y+ch


# Sequential presentation steps, not production phase identifiers.
HEADINGS = {
    'input': ('01 / Video Input', '', 'Short excerpt; labels show source time'),
    'detection_merge': ('02 / Detection & Merging', 'Multi-source YOLO + duplicate box merging', 'Complete-link clustering merges duplicate ball boxes'),
    'tracking_filter': ('03 / Object Tracking', 'Kalman association: predict, gate, select', 'Kalman association: gate, then prefer source agreement'),
    'hybrid': ('04 / Hybrid Shot Detection', 'Hoop geometry + MViTv2-S action recognition', 'Near-hoop geometry + MViTv2-S (2 s windows)'),
    'pose_keyframes': ('05 / Pose & Keyframe Estimation', 'Local hinge least squares + BIC model selection', 'Hinge least squares + BIC (straight line vs. hinge)'),
    'result': ('06 / Final Stage 1 Output', '', 'NMS removes duplicate shot candidates'),
}


def legend_layout(items,rect,scale=.76,gap=36):
    """Center each legend independently using actual text widths."""
    def measure():
        return [cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,scale,2)[0][0] for label,_ in items]
    widths=measure()
    while sum(widths)+gap*(len(items)-1)>rect[2]-24 and scale>.2:
        scale*=.95; gap=max(4,round(gap*.95)); widths=measure()
    total=sum(widths)+gap*(len(items)-1)
    x=rect[0]+(rect[2]-total)//2
    result=[]
    for (label,color),width in zip(items,widths):
        result.append((label,color,x,scale)); x+=width+gap
    return result


def render_group(d,i,frame,view,v):
    """Use shared drawing functions from visualize_shot; v is the parent module."""
    r=d['records'][i]; b=r['ball']; s=d['shot']; key=d['key']; ts=d['times']; now=r['source_timestamp']; cfg=d['configuration']
    bc=v.center(b['bbox']) if b['bbox'] is not None else None; pred=b['predicted_center']; hb=r['hoop']['bbox']; hc=v.center(hb) if hb is not None else None
    technical=d.get('detail_level','presentation')=='technical'
    sub=f'{now:.2f} s'
    title,short,explained=HEADINGS[view]
    method=explained if technical else short
    c=v.base(title,''); x0,y0,x1,y1=d['focus_bounds']
    # Method left; source metadata right, sharing a baseline.
    sw=cv2.getTextSize(sub,cv2.FONT_HERSHEY_SIMPLEX,.75,2)[0][0]
    sx=1878-sw
    ms=min(.79,(sx-44-42)/max(1,cv2.getTextSize(method,cv2.FONT_HERSHEY_SIMPLEX,1.,2)[0][0]))
    v.text(c,method,(44,100),ms,v.WHITE)
    v.text(c,sub,(sx,100),.75,v.MUTED)
    def t(msg,x,y,scale=.78,color=v.WHITE,max_width=None):
        available=min(1878-x,max_width if max_width is not None else 1878-x)
        while cv2.getTextSize(msg,cv2.FONT_HERSHEY_SIMPLEX,scale,2)[0][0]>available and scale>.15:
            scale*=.96
        v.text(c,msg,(x,y),scale,color)
    def put(im,x,y,w,h,crop=True):return v.place(c,im[y0:y1,x0:x1] if crop else im,x,y,w,h)
    def title_at(msg,rect,scale=.87):t(msg,rect[0],rect[1]-15,scale,max_width=rect[2])
    def center_text(msg,rect,y,scale=.74,color=v.WHITE):
        while cv2.getTextSize(msg,cv2.FONT_HERSHEY_SIMPLEX,scale,2)[0][0]>rect[2]-12 and scale>.15:
            scale*=.96
        tw=cv2.getTextSize(msg,cv2.FONT_HERSHEY_SIMPLEX,scale,2)[0][0]
        t(msg,rect[0]+(rect[2]-tw)//2,y,scale,color)
    def tracked(im,trail_points=None):return v.tracking(im,r,trail_points,bounds=(x0,y0,x1,y1),show_status=False)
    def foot(msg):t(msg,44,1041,.73,v.MUTED)
    def trail():return [v.center(q['ball']['bbox']) if q['ball']['bbox'] is not None else None for q in d['records'][max(0,i-20):i+1]]
    if view=='input':
        put(frame,40,136,1840,910,False); return c
    if view=='detection_merge':
        raw=d['raw'][i]; clusters=d['merged'][i]; a=v.raw_boxes(frame.copy(),raw,True,False); z=frame.copy()
        # Person and hoop are context, not part of ball candidate counts.
        for obj in raw['persons']+raw['hoops']:
            v.box(a,obj['bbox'],v.MUTED);v.box(z,obj['bbox'],v.MUTED)
        v.cluster_colors(z,clusters,b)
        ra=put(a,40,212,900,455); rz=put(z,980,212,900,455)
        title_at('Raw ball detections',ra,.94);title_at('Merged candidates',rz,.94)
        nr=len(v.combine_ball_candidates(raw)); nc=len(clusters); na=int(b['bbox'] is not None)
        center_text(f'{nr} raw -> {nc} merged -> {na} accepted',(40,0,1840,0),156,.97)
        focus=bc if bc is not None else (v.center(clusters[0]['bbox']) if clusters else pred)
        if focus is not None:
            # Same source region on both sides; no labels can obscure the ball.
            la=v.place(c,v.crop_focus(a,[focus],extent=140),40,710,900,245)
            lz=v.place(c,v.crop_focus(z,[focus],extent=140),980,710,900,245)
        else:
            center_text('No ball candidate / prediction',ra,835,.85,v.MUTED)
            center_text('No merged candidate',rz,835,.85,v.MUTED)
        # Main image and inset share the same center on each side.
        for items,rect in [([('YOLOv8',v.GOLD),('YOLO11m',v.BLUE),('YOLO11m ROI',v.PINK)],ra),
                           ([('Accepted',v.GREEN),('Unselected',v.RED)],rz)]:
            for label,color,x,scale in legend_layout(items,rect):
                t(label,x,990,scale,color)
        if technical: foot('Gray: person/hoop | Red: not selected (not necessarily false)')
    elif view=='tracking_filter':
        img=tracked(frame.copy(),trail()); v.marker(img,pred,v.PINK,14);v.marker(img,bc,v.GREEN,8)
        if pred is not None and bc is not None:cv2.line(img,v.pt(pred),v.pt(bc),v.GOLD,3,cv2.LINE_AA)
        main_rect=put(img,40,150,1170,800)
        side_x,side_w=1305,470
        def side(msg,y,scale=.79,color=v.WHITE):t(msg,side_x,y,scale,color,max_width=side_w)
        side('Prediction',190,.88,v.PINK);side('Accepted observation',234,.88,v.GREEN);side('Innovation (difference)',278,.88,v.GOLD)
        inset=frame.copy();v.box(inset,b['bbox'],v.GREEN);v.marker(inset,pred,v.PINK,13);v.marker(inset,bc,v.GREEN,8)
        if pred is not None and bc is not None:cv2.line(inset,v.pt(pred),v.pt(bc),v.GOLD,3,cv2.LINE_AA)
        q=v.crop_focus(inset,[pred,bc],extent=180)
        if q is not None:
            qr=v.place(c,q,side_x,325,side_w,470)
        else:side('No observation or prediction',550,.8,v.MUTED)
        ds=b['mahalanobis_sq']; gate=d['tracking_config']['ball_gate_d2']
        if ds is not None:
            side(f'd^2 = {ds:.2f} <= {gate:.2f}',858,.85,v.GREEN)
            side('Mahalanobis gate',898,.76,v.MUTED)
        else:
            side('No accepted residual' if bc is not None else 'No accepted observation',858,.78,v.MUTED)
        if technical: foot('Predictions guide selection; only observed boxes are exported.')
    elif view=='hybrid':
        im=tracked(frame.copy())
        if hc is not None:cv2.circle(im,v.pt(hc),round(cfg['geometry_distance_threshold']*math.hypot(d['meta']['width'],d['meta']['height'])),v.GOLD,3,cv2.LINE_AA)
        if bc is not None and hc is not None:cv2.line(im,v.pt(bc),v.pt(hc),v.GREEN,3,cv2.LINE_AA)
        main_rect=put(im,40,150,1170,745)
        evidence={'both':'Geometry + action','geometry_only':'Geometry only','action_only':'Action only'}.get(s['source'],s['source'])
        t(f'Evidence: {evidence}',main_rect[0],main_rect[1]+main_rect[3]+44,.95,v.GREEN,max_width=main_rect[2])
        lo,hi=presentation_interval(d,'hybrid');mask=(ts>=lo)&(ts<=hi)
        v.plot(c,(1230,155,650,360),ts[mask],d['hoop'][mask],'Ball-to-hoop distance (normalized)',now,cfg['geometry_distance_threshold'],[(s['peak_time'],v.BLUE)] if technical and d['candidate']['geometry_event_id'] is not None else [])
        wx,wy=v.score_data(d); wm=(wx>=lo-.4)&(wx<=hi+.4)
        v.plot(c,(1230,535,650,360),wx[wm],wy[wm],'Shooting score (2 s windows)',now,cfg['shooting_threshold'],ylim=(0,1))
        foot(f'Gold: distance <= {cfg["geometry_distance_threshold"]:.3f}, score >= {cfg["shooting_threshold"]:.2f} | White: time' + (' | Blue: closest approach' if d['candidate']['geometry_event_id'] is not None else '') if technical else 'Gold: thresholds | White: current time')
    elif view=='pose_keyframes':
        im=frame.copy(); p=r['person'];kp=d['pose'][i];v.draw_skeleton(im,kp)
        point=d['pose_points'][i] if d['pose_points'][i] is not None else d['bbox_points'][i]
        if p:v.box(im,p['bbox'],v.BLUE)
        v.marker(im,point,v.GREEN,12)
        px0,py0,px1,py1=d['pose_focus_bounds']
        pr=v.place(c,im[py0:py1,px0:px1],48,190,1050,700)
        title_at('YOLO11m-Pose' if d.get('pose_enabled') else 'Pose unavailable (skipped)',pr,.84)
        center_text('Pink: ankles | Green: foot estimate' if d.get('pose_enabled') else 'Green: box-based foot estimate',pr,940,.77,v.MUTED)
        diag=key['diagnostics']; rm=key['release_method'];km=key['keyframe_method']; release=s['release']['source_timestamp'];takeoff=s['keyframe']['source_timestamp']; name=km.removesuffix('_change_point')
        rf=diag.get('wrist_release') if rm=='wrist_change_point' else diag.get('bbox_release') if rm=='bbox_change_point' else None;tf=diag['takeoff'].get(name) if km.endswith('_change_point') else None
        def local(rect,y,label,anchor,col,fit):
            mask=np.abs(ts-anchor)<=.65
            if fit is not None:
                a,z=fit['support'];mask[a:z+1]=True
            else: label+=' (fallback)'
            if not np.isfinite(y[mask]).any() and fit is not None:label+=' (saved fit only)'
            v.plot(c,rect,ts[mask],y[mask],label,now,anchors=[(anchor,col)],fit=v.hinge(d,fit))
        local((1120,155,760,395),d['wrist'] if rm=='wrist_change_point' else d['bbox_dist'],('Release: ball-to-wrist distance' if rm=='wrist_change_point' else 'Release: ball-to-person distance'),release,v.PINK,rf)
        local((1120,570,760,395),d['foot_signals'].get(name,d['foot_signals']['bbox']),({'combined':'Pre-takeoff: box + ankle motion','bbox':'Pre-takeoff: box motion','ankle':'Pre-takeoff: ankle motion'}.get(name,'Pre-takeoff: box motion') if technical else 'Pre-takeoff: upward motion'),takeoff,v.BLUE,tf)
        foot('Gold: LS fit | Pink: release | Blue: pre-takeoff' if not technical else 'Gold: saved LS fit | Pink: release | Blue: pre-takeoff')
    elif view=='result':
        im=tracked(frame.copy()); main_rect=put(im,40,184,1100,705)
        title_at('Extracted shot',main_rect,.88)
        gp=s['ground_contact_point']
        # Actual exported keyframes, aligned labels to the fitted rectangles.
        ar=put(d['final_images'][0],1180,190,700,330);br=put(d['final_images'][1],1180,595,700,330)
        title_at('Pre-takeoff / ground point',ar,.83);title_at('Release',br,.83)
        status=s['localization_status']; col=v.GREEN if status=='estimated' else v.GOLD
        t(f'Shot location: ({gp[0]:.1f}, {gp[1]:.1f}) px' if gp is not None else 'Shot location unavailable',main_rect[0],main_rect[1]+main_rect[3]+38,.95,col,max_width=main_rect[2])
        t(('Image-space estimate' if status=='estimated' else f'Image-space estimate ({status})') if gp is not None else 'No image-space estimate',main_rect[0],main_rect[1]+main_rect[3]+76,.77,v.MUTED,max_width=main_rect[2])
        foot('Stage 2: Make/Miss & court projection')

    return c
