#!/usr/bin/env python3
"""Development-only direct pre-takeoff: complete jump shape vs local hinge baselines.
Requires test_direct_pretakeoff.py and its existing dependencies. NumPy only.
"""
import argparse
import hashlib
from pathlib import Path
from datetime import datetime
from time import perf_counter
import numpy as np
import test_direct_pretakeoff as direct
from test_direct_pretakeoff import gen, base, ref, prior

METHODS = ('current_local','direct_hard_bic','grounded_rising','complete_linear','complete_quadratic')
NEW = METHODS[2:]
CONTEXT = direct.HALF  # existing 0.77s window / 2, on each side of a cycle
MIN = 3
EPS = 1e-9

class Stats:
    """Finite observations, prefix moments for exact O(1) interval LS statistics."""
    def __init__(self,t,y):
        self.t=np.asarray(t,float)-t[0]; self.valid=np.isfinite(y)
        self.x=self.t[self.valid]; v=np.asarray(y)[self.valid].astype(float)
        self.offset=float(v.mean()) if len(v) else 0.; self.y=v-self.offset
        x=self.x; v=self.y
        data=np.stack([np.ones(len(x)),x,x*x,x**3,x**4,v,v*x,v*x*x,v*v])
        self.p=np.pad(np.cumsum(data,axis=1),((0,0),(1,0)))
        self.l=np.searchsorted(x,self.t,'left'); self.r=np.searchsorted(x,self.t,'right')
        self.lo=np.searchsorted(x,self.t-CONTEXT-EPS,'left')
        self.hi=np.searchsorted(x,self.t+CONTEXT+EPS,'right')
    def get(self,l,r):
        l,r=np.broadcast_arrays(l,r);return self.p[:,r]-self.p[:,l]
    def ramp(self,l,r,a,b):
        # q(x)=a+b*x on [l,r); return sum(q), sum(q^2), sum(q*y)
        n,x,x2,_,_,y,xy,_,_=self.get(l,r)
        return a*n+b*x,a*a*n+2*a*b*x+b*b*x2,a*y+b*xy
    def parabola(self,l,r,a,b):
        n,x,x2,x3,x4,y,xy,x2y,_=self.get(l,r)
        u=-4*a*b/(b-a)**2; v=4*(a+b)/(b-a)**2; w=-4/(b-a)**2
        return u*n+v*x+w*x2, u*u*n+2*u*v*x+(v*v+2*u*w)*x2+2*v*w*x3+w*w*x4,u*y+v*xy+w*x2y
    def compare(self,l,r,q,k):
        """Compare constant + positive bump against best constant/linear null.
        Same finite observations for all competing models within this window.
        k includes searched boundary locations; common variance cancels.
        """
        n,x,x2,_,_,y,xy,_,y2=self.get(l,r)
        n=np.maximum(n,1); syy=np.maximum(y2-y*y/n,0.)
        sxx=x2-x*x/n; sxy=xy-x*y/n
        line=np.maximum(syy-np.divide(sxy*sxy,sxx,out=np.zeros_like(sxy),where=sxx>EPS),0.)
        z,z2,zy=q; szz=z2-z*z/n; szy=zy-z*y/n
        h=np.divide(szy,szz,out=np.zeros_like(szy),where=szz>EPS)
        rss=np.maximum(syy-h*szy,0.)
        floor=np.finfo(float).eps*np.maximum(syy,1.)
        b0=n*np.log(np.maximum(syy,floor)/n)+np.log(n)
        b1=n*np.log(np.maximum(line,floor)/n)+2*np.log(n)
        bj=n*np.log(np.maximum(rss,floor)/n)+k*np.log(n)
        delta=np.where((szz>EPS)&(h>EPS)&(syy>floor),np.minimum(b0,b1)-bj,-np.inf)
        return delta,h,y/n-h*z/n+self.offset,rss


def scan(t,y):
    """Exhaustively scan source-frame boundaries. No release/ball/anchor.
    Cycle windows span candidate takeoff through landing plus existing context
    on each side. All feasible durations; triangle apex is also enumerated.
    Missing observations omitted, never interpolated or split into blocks.
    """
    s=Stats(t,y); T=s.t; N=len(T); best={m:None for m in NEW}; counts={m:0 for m in NEW}; positive=counts.copy()
    # Keep best candidate per takeoff for inspection, not all O(N^3) triples.
    by_start={m:[] for m in NEW}
    def save(m,j,ends,apices,l,r,delta,h,offset,rss):
        good=np.isfinite(delta); counts[m]+=int(good.sum()); positive[m]+=int(np.sum(delta>0))
        if not np.any(good):return
        z=int(np.argmax(delta)); e=None if ends is None else int(ends[z]); a=None if apices is None else int(apices[z]); jj=int(j)
        # scalar or vector window indices
        L=int(np.broadcast_to(l,delta.shape)[z]); R=int(np.broadcast_to(r,delta.shape)[z])
        observed=s.x[L:R]; tau=T[jj]; left=observed[observed<tau]; right=observed[observed>tau]
        gap=float(max(tau-left[-1],right[0]-tau) if s.valid[jj] else right[0]-left[-1]) if len(left) and len(right) else None
        f=dict(index=jj,landing_index=e,apex_index=a,delta_bic=float(delta[z]),bic_prefers_hinge=bool(delta[z]>0),sse=float(rss[z]),amplitude=float(h[z]),baseline=float(offset[z]),observations=R-L, boundary_observed=bool(s.valid[jj]),boundary_gap_s=gap,max_observed_gap_s=float(np.max(np.diff(observed))),support=[int(np.flatnonzero(s.valid)[L]),int(np.flatnonzero(s.valid)[R-1])],airborne_duration_s=None if e is None else float(T[e]-T[jj]))
        by_start[m].append(f)
        if best[m] is None or f['delta_bic']>best[m]['delta_bic']:best[m]=f
    for j,a in enumerate(T):
        L=s.lo[j]; R=s.hi[j]
        if s.l[j]-L<MIN:continue
        if R-s.r[j]>=MIN:
            q=s.ramp(s.r[j],R,-a,1.)
            vals=s.compare(L,R,q,3)
            save('grounded_rising',j,None,None,L,R,*[np.atleast_1d(v) for v in vals])
        # Strictly inside airborne interval, plus observed ground context.
        ends=np.flatnonzero((np.arange(N)>j)&(s.l-s.r[j]>=MIN)&(s.hi-s.r>=MIN))
        if not len(ends):continue
        b=T[ends]; R=s.hi[ends]
        vals=s.compare(L,R,s.parabola(s.r[j],s.l[ends],a,b),4)
        save('complete_quadratic',j,ends,None,L,R,*vals)
        # Enumerate all apex/landing pairs: >=1 observed on each strict side
        # of apex inside cycle, >=3 total inside. Endpoints may be unobserved.
        mm,ee=np.where((np.arange(N)[:,None]>j)&(np.arange(N)[:,None]<ends[None,:])&(s.l[:,None]-s.r[j]>=1)&(s.l[ends][None,:]-s.r[:,None]>=1))
        if not len(mm):continue
        k=ends[ee]; apex=T[mm]; b=T[k]
        q1=s.ramp(s.r[j],s.r[mm],-a/(apex-a),1/(apex-a))
        q2=s.ramp(s.r[mm],s.l[k],b/(b-apex),-1/(b-apex))
        vals=s.compare(L,s.hi[k],tuple(u+v for u,v in zip(q1,q2)),5)
        save('complete_linear',j,k,mm,L,s.hi[k],*vals)
    return best,counts,positive,by_start


def estimate(shot,pose,meta,foot):
    t=ref.timestamps(shot); b,a,c=ref.foot_signals(shot,pose,meta) if foot is None else foot
    _,_,bp,pp=base.extract_features(shot,pose,meta); visible=[i for i,v in enumerate(bp) if v is not None]
    scans={name:scan(t,y) for name,y in [('combined',c),('bbox',b),('ankle',a)]}
    out={}; selected={}
    for m in NEW:
        sig,f=next(((name,v[0][m]) for name,v in scans.items() if v[0][m] is not None and v[0][m]['delta_bic']>0),(None,None))
        nominal=f['index'] if f else base.closest(t,(t[0]+t[-1])/2)
        if f:
            earlier=[i for i in visible if i<=nominal]; ki=earlier[-1] if earlier else nominal
            km=sig+'_'+m if ki==nominal and bp[ki] is not None else 'earlier_visible_person_proxy' if earlier else 'boundary_frame_proxy'
        else:
            ki=min(visible,key=lambda i:(abs(t[i]-t[nominal]),i)) if visible else nominal
            km='clip_midpoint_visible_proxy' if visible else 'clip_midpoint_proxy'
        pt=pm=None
        if bp[ki] is not None:
            if pp[ki] is not None and all(0<=v<lim for v,lim in zip(pp[ki],(meta['width'],meta['height']))):pt=pp[ki];pm='ankle_x_bbox_y'
            else:pt=bp[ki];pm='bbox_bottom_center'
        # Evidence metadata only. Never re-rank/reject by gap.
        supported=bool(f and f['boundary_observed'] and f['boundary_gap_s']<=ref.CFG['max_gap']+EPS and ki==nominal and pt is not None)
        rec=shot['records']; out[m]=dict(keyframe=base.frame_ref(rec[ki]),nominal_keyframe=base.frame_ref(rec[nominal]),ground_contact_point=pt,keyframe_method=km,point_method=pm,keyframe_reliability='supported' if supported else 'uncertain' if pt is not None else 'unavailable',localization_status='estimated' if supported else 'uncertain' if pt is not None else 'unavailable',raw_takeoff_fit=f is not None)
        selected[m]=dict(signal=sig,fit=f)
        if f and f['landing_index'] is not None:
            selected[m]['landing_frame']=base.frame_ref(rec[f['landing_index']]); assert f['landing_index']>nominal
        if pt is not None:assert 0<=pt[0]<meta['width'] and 0<=pt[1]<meta['height']
    return out,selected,scans


def self_check():
    t=np.arange(91)/30.; u=(t-1.)/.6; q=np.where((u>0)&(u<1),4*u*(1-u),0.)
    a=scan(t,q)[0]['complete_quadratic']; assert (a['index'],a['landing_index'])==(30,48),a
    q=np.maximum(0,np.minimum((t-1.)/.2,(1.6-t)/.4)); a=scan(t,q)[0]['complete_linear']; assert (a['index'],a['apex_index'],a['landing_index'])==(30,36,48),a
    assert all(v is None or v['delta_bic']<=0 for v in scan(t,np.zeros(len(t)))[0].values())
    assert all(v is None or v['delta_bic']<=0 for v in scan(t,t)[0].values())
    assert all(v is None for v in scan(t,np.full(len(t),np.nan))[0].values())
    # Compare prefix-stat LS with explicit design matrix on an irregular subset.
    rng=np.random.default_rng(4); y=rng.normal(size=len(t)); y[::4]=np.nan;s=Stats(t,y); j,k=30,48;L,R=s.lo[j],s.hi[k];x=s.x[L:R];v=s.y[L:R];a,b=s.t[j],s.t[k];z=np.where((x>a)&(x<b),4*(x-a)*(b-x)/(b-a)**2,0.); A=np.column_stack((np.ones(len(x)),z)); beta=np.linalg.lstsq(A,v,rcond=None)[0]; d,h,off,rss=s.compare(L,R,s.parabola(s.r[j],s.l[k],a,b),4);assert np.allclose([h,off,rss],[beta[1],beta[0]+s.offset,np.sum((v-A@beta)**2)],atol=1e-9)


def summarize(rows):
    # Reuse the prior report schema without mutating its module constants.
    out=[]
    for kind in ('family','scenario'):
        for group in dict.fromkeys(r[kind] for r in rows):
            for m in METHODS:
                rr=[r for r in rows if r[kind]==group and r['method']==m]
                if not rr:continue
                q=dict(group_type=kind,group=group,method=m,cases=len(rr),distinct_shots=len({r['shot_id'] for r in rr}),raw_takeoff_fit_count=sum(r['raw_takeoff_fit'] for r in rr),keyframe_supported_count=sum(r['keyframe_reliability']=='supported' for r in rr),ground_point_outputs=sum(r['point_output'] for r in rr))
                for key in ('keyframe_error_s','keyframe_error_frames','ground_error_px'):
                    v=[r[key] for r in rr if r[key] is not None];q.update({key+'_count':len(v),key+'_mean':float(np.mean(v)) if v else None,key+'_median':float(np.median(v)) if v else None,key+'_max':float(np.max(v)) if v else None})
                out.append(q)
    return out


def run(data,poses,out,normal_only=False):
    if data['metadata']['source_video']!='session_01.mp4':raise ValueError('Development only')
    self_check();out.mkdir(parents=True,exist_ok=False);cal=base.calibrate(data);meta=data['metadata'];rows=[];details=[];start=perf_counter()
    for shot in data['shots']:
        sid=shot['info']['shot_id']; label=data['labels'][sid]; pose=poses[sid];normal=None;count=0
        for family,scenario,seed,s,p,foot in gen.scenarios(shot,pose,label,meta):
            if normal_only and family!='normal':continue
            tic=perf_counter();old,diag=gen.estimate(s,p,meta,cal,foot);baseline=old['soft_hard'];bt=perf_counter()-tic
            tic=perf_counter();dp,ds,dc=direct.direct(s,p,meta,foot);dt=perf_counter()-tic
            tic=perf_counter();pred,sel,scans=estimate(s,p,meta,foot);elapsed=perf_counter()-tic
            if family=='normal':normal=pred
            if scenario in ('all_ball_missing','anchor_missing','ball_release_gap'):assert pred==normal,(sid,scenario)
            rows.append(direct.row(sid,family,scenario,seed,'current_local',baseline,diag['soft_hard']['takeoff'].get(baseline['keyframe_method'].split('_change_point')[0]),label,bt,None))
            rows.append(direct.row(sid,family,scenario,seed,'direct_hard_bic',dp['direct_hard_bic'],ds['direct_hard_bic']['fit'],label,dt,sum(map(len,dc.values()))))
            for m,pr in pred.items():
                row=direct.row(sid,family,scenario,seed,m,pr,sel[m]['fit'],label,elapsed,sum(v[1][m] for v in scans.values()));row['positive_candidate_count']=sum(v[2][m] for v in scans.values());row['landing_frame_id']=None if 'landing_frame' not in sel[m] else sel[m]['landing_frame']['source_frame_id'];row['airborne_duration_s']=None if sel[m]['fit'] is None else sel[m]['fit']['airborne_duration_s'];rows.append(row)
            details.append(dict(shot_id=sid,family=family,scenario=scenario,replicate=seed,predictions=dict(current_local=baseline,direct_hard_bic=dp['direct_hard_bic'],**pred),selected=sel,signal_best={k:v[0] for k,v in scans.items()},candidate_counts={k:v[1] for k,v in scans.items()},positive_counts={k:v[2] for k,v in scans.items()},best_per_start={k:{m:sorted(fs,key=lambda f:-f['delta_bic']) if family=='normal' else sorted(fs,key=lambda f:-f['delta_bic'])[:5] for m,fs in v[3].items()} for k,v in scans.items()},new_shared_seconds=elapsed));count+=1
        print(f'Shot {sid:03d}: {count} scenarios passed; elapsed {perf_counter()-start:.1f}s',flush=True)
    summaries=summarize(rows);
    for row in rows:
        for key in ('positive_candidate_count','landing_frame_id','airborne_duration_s'):row.setdefault(key,None)
    ref.csv_write(out/'comparison.csv',summaries);ref.csv_write(out/'per_shot.csv',rows);base.write(out/'predictions.json',details)
    base.write(out/'comparison.json',dict(metadata=meta,provenance=data['provenance'],annotation_sha256=data['annotation_sha256'],calibration_for_baseline_only=cal,cases=len(details),prediction_count=len(rows),methods=summaries,elapsed_seconds=perf_counter()-start))
    for q in summaries:
        if q['group_type']=='family':print(q['group'],q['method'],'key MAE',q['keyframe_error_s_mean'],'point MAE',q['ground_error_px_mean'],'fits',q['raw_takeoff_fit_count'],flush=True)
    print(f'PASS: {len(details)} cases x {len(METHODS)} methods. {out}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--development-run',type=Path,required=True);p.add_argument('--development-cache',type=Path,required=True);p.add_argument('--development-annotations',type=Path);p.add_argument('--pose-cache',type=Path,required=True);p.add_argument('--output',type=Path);p.add_argument('--normal-only',action='store_true');args=p.parse_args()
    if base.read(args.development_run/'extraction_summary.json')['metadata']['source_video']!='session_01.mp4':p.error('Development only: session_01.mp4 required')
    data=base.load_inputs(args.development_run,args.development_cache,args.development_annotations);poses=base.load_pose_cache(args.pose_cache,data);out=args.output or Path(__file__).parent/'outputs'/'jump_cycle'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');run(data,poses,out,args.normal_only)
    base.write(out/'experiment.json',dict(source_video=data['metadata']['source_video'],pose_cache=str(args.pose_cache),pose_cache_sha256=hashlib.sha256(args.pose_cache.read_bytes()).hexdigest(),script_hashes={Path(m.__file__).name:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in (base,ref,prior,gen,direct)},experiment_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),methods=METHODS,normal_only=args.normal_only,context_seconds_each_side=CONTEXT,min_observations_ground_each_side=MIN,min_observations_airborne=MIN,triangle_min_observations_each_strict_side_of_apex=1,parameters=dict(constant=1,linear=2,grounded_rising=3,complete_linear=5,complete_quadratic=4),ranking='hard BIC against best constant/line within same support; largest delta within first eligible combined/bbox/ankle signal; earliest tie',scope='Development cache only; no release/ball/anchor for direct methods. All boundaries on source frame grid. Equal pre/post ground baseline, no duration threshold. Variable window BIC ranking heuristic, not a calibrated test. No landing ground truth. Gap diagnostics only. No inference or export. Weak/standing proxies are synthetic. Timings shared, not fair per-method benchmark.'))

if __name__=='__main__':main()
