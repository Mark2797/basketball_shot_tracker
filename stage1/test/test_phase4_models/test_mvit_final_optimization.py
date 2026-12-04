#!/usr/bin/env python3
"""Final rectangular MViTv2-S tests. Fixed threshold; no training or retuning.
Place alongside the existing Phase 4 test scripts. Person loss is an ROI
availability proxy, not a rerun of the detection/tracking pipeline.
"""
import argparse
import csv
import gc
import sys
import time
import traceback
from contextlib import closing
from datetime import datetime
from pathlib import Path
import numpy as np
import test_action_models as bench
from test_frame_level_actions import prepare_run
from test_selective_inference import skip_mask, scenarios, compare, compact
from test_mvit_extended_inputs import dynamic_forward, prepare_views

MODE = 'full-rect-160x288'
TH = .67


def write_csv(path, rows):
    if not rows: return
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader(); writer.writerows(rows)


def read_cache(args, original, timeline):
    if args.extended_run_dir is None:
        parent = Path(__file__).resolve().parent/'extended_input_outputs'/Path(args.video).stem
        runs = sorted(p for p in parent.glob('*') if all((p/n).is_file() for n in ('comparison.json','score_timelines.json','fixed_threshold_comparison.json',f'{MODE}_inference.json')))
        if not runs: raise FileNotFoundError('No complete extended run; use --extended-run-dir')
        args.extended_run_dir = runs[-1]
    p = args.extended_run_dir.resolve()
    report, saved, fixed, raw = [bench.read_json(p/n) for n in ('comparison.json','score_timelines.json','fixed_threshold_comparison.json',f'{MODE}_inference.json')]
    for obj in (report,fixed):
        if obj['metadata'] != bench.metadata: raise ValueError('Metadata mismatch')
        for key in ('timeline_sha256','tracking_sha256','annotations_sha256'):
            if obj['provenance'][key] != original['provenance'][key]: raise ValueError(f'Provenance mismatch: {key}')
    if saved['windows'] != bench.windows or report['ground_truth'] != bench.ground_truth or report['geometry_events'] != bench.geometry_events: raise ValueError('Window/annotation/geometry mismatch')
    rect,roi = [np.asarray(saved['scores'][k],float) for k in (MODE,'ROI-cached')]
    if not np.array_equal(roi,np.asarray(timeline['scores']['mvit-v2-s'],float),equal_nan=True): raise ValueError('ROI cache mismatch')
    if not np.array_equal(np.isfinite(roi),bench.common_mask) or rect.shape != roi.shape or not np.all(np.isfinite(rect)&(rect>=0)&(rect<=1)): raise ValueError('Invalid scores')
    if raw['smoke_test'] or raw['input_shape'] != [3,16,160,288] or not np.array_equal(rect,np.asarray(raw['scores'],float)): raise ValueError('Invalid raw cache')
    for name,s in ((MODE,rect),('ROI-cached',roi)):
        if fixed['models'][name]['selected_threshold'] != TH or bench.run_evaluation(s,bench.geometry_events,TH) != fixed['models'][name]['hybrid']: raise ValueError('Fixed evaluation regression: '+name)
    print('Extended benchmark:',p,flush=True)
    return rect,roi,raw


def selective(out,scores,prov):
    cases=list(scenarios()); bases={n:bench.run_evaluation(scores,g,TH) for n,_,g in cases}; rows=[]; details=[]
    for guard in (0.,.25,.5,.75,1.):
        trials=[]
        for name,family,g in cases:
            mask=skip_mask(g,guard)&np.isfinite(scores); filtered=scores.copy();filtered[mask]=np.nan
            r=bench.run_evaluation(filtered,g,TH); reg=compare(bases[name],r)
            t=dict(case=name,family=family,skipped=int(mask.sum()),inferred=int(np.isfinite(filtered).sum()),exhaustive=compact(bases[name]),selective=compact(r),regressions=reg,fp_change=r['fp']-bases[name]['fp'])
            if name=='normal':t.update(candidates=r['candidates'],skipped_window_ids=[w['window_id'] for w,m in zip(bench.windows,mask) if m])
            if name=='no_geometry':assert not mask.any() and r==bases[name]
            trials.append(t)
        n=trials[0];row=dict(guard_seconds=guard,skipped=n['skipped'],inferred=n['inferred'],saving_fraction=n['skipped']/len(scores),fp=n['selective']['fp'],strict_recall=n['selective']['strict_recall'],tolerant_recall=n['selective']['tolerant_recall'],full_coverage=n['selective']['full_coverage'])
        for k in n['regressions']:row[k+'_trials']=sum(bool(t['regressions'][k]) for t in trials)
        row['max_fp_increase']=max(t['fp_change'] for t in trials)
        row['passes']=all(row[k+'_trials']==0 for k in n['regressions']) and row['max_fp_increase']<=0
        rows.append(row);details.append(dict(summary=row,trials=trials));print('Selective:',row,flush=True)
    eligible=[r for r in rows if r['passes'] and r['skipped']>0];best=max(eligible,key=lambda r:r['skipped']) if eligible else None
    bench.save_json(out/'rectangular_selective.json',dict(provenance=prov,threshold=TH,num_cases=len(cases),selected=best,configurations=details,scope='cache-only, no measured selective latency'))
    write_csv(out/'rectangular_selective.csv',rows);return best


def person_failure(out,rect,roi,prov):
    observed=np.array([bench.tracking_frames[int(i)]['person'] is not None for i in bench.frame_ids],bool)
    sampled=np.array([w['frame_ids'] for w in bench.windows],int);assert np.array_equal(observed[sampled].any(1),bench.common_mask)
    trials=[]
    def evaluate(name,family,remaining,g,gname):
        available=remaining[sampled].any(1); a=bench.run_evaluation(np.where(available,roi,np.nan),g,TH);b=bench.run_evaluation(rect,g,TH)
        trials.append(dict(case=name,family=family,geometry_case=gname,roi_available=int(available.sum()),rect_available=len(rect),roi=compact(a),rect=compact(b),rect_vs_roi=compare(a,b)))
    evaluate('normal','normal',observed,bench.geometry_events,'normal')
    for g,gname in ((bench.geometry_events,'normal'),([], 'none')):evaluate('complete_'+gname,'complete_person_loss',np.zeros_like(observed),g,gname)
    valid=np.flatnonzero(observed)
    for ratio in (.25,.5,.75):
        for seed in bench.RANDOM_SEEDS:
            remaining=observed.copy();remaining[np.random.default_rng(seed+10000).choice(valid,round(len(valid)*ratio),replace=False)]=False
            g=bench.generate_geometry_events_from_distances(bench.randomly_remove_observations(bench.original_distances,.75,seed))
            for geom,gname in ((bench.geometry_events,'normal'),(g,'random75'),([], 'none')):evaluate(f'random_{ratio}_{seed}_{gname}',f'person_random_{ratio}',remaining,geom,gname)
    for shot in bench.ground_truth:
        mask=(bench.frame_times>=shot['start_time'])&(bench.frame_times<=shot['end_time']);remaining=observed&~mask
        d=bench.original_distances.copy();d[mask]=np.nan;g=bench.generate_geometry_events_from_distances(d)
        for geom,gname in ((bench.geometry_events,'normal'),(g,'targeted'),([], 'none')):evaluate(f"targeted_{shot['shot_id']}_{gname}",'person_targeted',remaining,geom,gname)
    groups={}
    for t in trials:groups.setdefault((t['family'],t['geometry_case']),[]).append(t)
    rows=[]
    for (family,gname),group in groups.items():
        r=dict(family=family,geometry_case=gname,trials=len(group),min_roi_available=min(t['roi_available'] for t in group))
        for mode in ('roi','rect'):
            for k in ('strict_recall','tolerant_recall','full_coverage','mean_coverage'):r[f'{mode}_worst_{k}']=min(t[mode][k] for t in group)
            for k in ('missing','fp'):r[f'{mode}_max_{k}']=max(t[mode][k] for t in group)
        rows.append(r)
    bench.save_json(out/'person_failure.json',dict(provenance=prov,threshold=TH,scope='availability proxy; retained ROI scores unchanged even if actual crops would change; geometry fixed except explicit masks',num_cases=len(trials),summary=rows,trials=trials));write_csv(out/'person_failure.csv',rows)
    print('Person failure cases:',len(trials),flush=True)


def clear_device(device):
    import torch
    gc.collect()
    if device=='mps':torch.mps.empty_cache()
    elif device.startswith('cuda'):torch.cuda.empty_cache()


def prepare_tensors(args,processor,indices):
    import cv2
    from stage1.video_processor import VideoProcessor
    bench.cv2=cv2;video=VideoProcessor(args.root/'data/raw'/args.video)
    if video.get_metadata()!=bench.metadata:raise ValueError('Video metadata mismatch')
    with closing(bench.iter_sampled_windows(video,[bench.windows[i] for i in indices])) as samples:
        for i,sample in zip(indices,samples):
            if sample['window_id']!=bench.windows[i]['window_id']:raise ValueError('Window mismatch')
            views=prepare_views(sample['images'],MODE,processor);x=views[0][1]
            assert len(views)==1 and tuple(x.shape)==(3,16,160,288)
            yield i,x


def forward_batch(model,items,device):
    import torch
    bench.sync(device);t0=time.perf_counter();x=torch.stack(items).to(device);bench.sync(device);t1=time.perf_counter()
    with torch.inference_mode():p=dynamic_forward(model,x).float().softmax(-1).cpu().numpy()
    bench.sync(device);t2=time.perf_counter()
    if p.shape!=(len(items),400) or not np.isfinite(p).all():raise ValueError('Invalid output')
    return p,t1-t0,t2-t1


def parity(s,r):
    diff=np.abs(s-r);flips=int(np.count_nonzero((s>=TH)!=(r>=TH)))
    return dict(max_abs_shooting_difference=float(diff.max()),mean_abs_shooting_difference=float(diff.mean()),threshold_flips=flips,passed=bool(np.allclose(s,r,rtol=1e-4,atol=1e-4) and flips==0))


def batch_test(args,out,rect,raw,selected,prov):
    import torch
    import torchvision
    from torchvision.models.video import mvit_v2_s,MViT_V2_S_Weights
    sys.path.insert(0,str(args.root));weights=MViT_V2_S_Weights.DEFAULT;processor=weights.transforms();model=mvit_v2_s(weights=weights).to(args.device).eval()
    shoot=next(i for i,n in enumerate(weights.meta['categories']) if n.strip().lower()=='shooting basketball')
    indices=np.unique(np.rint(np.linspace(0,len(rect)-1,min(args.sample_windows,len(rect)))).astype(int)).tolist()
    t=time.perf_counter();prepared=list(prepare_tensors(args,processor,indices));prep=time.perf_counter()-t
    assert [i for i,_ in prepared]==indices
    inputs=[x for _,x in prepared];rows=[];details={};reference=None
    report=dict(provenance=prov,device=args.device,torch=torch.__version__,torchvision=torchvision.__version__,sample_indices=indices,preprocess_decode_seconds=prep,results=rows,details=details,selected=None,scope='FP32 warmed synchronized transfer and forward; identical preprocessed tensors')
    for size in sorted(set(args.batch_sizes)|{1}):
        if size>len(inputs):continue
        stop=False
        try:
            clear_device(args.device)
            forward_batch(model,inputs[:size],args.device)
            repetitions=[];predictions=[]
            for _ in range(args.repeats):
                transfer=forward=0.;ps=[]
                for start in range(0,len(inputs),size):
                    p,a,b=forward_batch(model,inputs[start:start+size],args.device);transfer+=a;forward+=b;ps.append(p)
                predictions.append(np.concatenate(ps));repetitions.append(dict(transfer_seconds=transfer,forward_seconds=forward,total_seconds=transfer+forward))
            s=predictions[0][:,shoot]
            if size==1:reference=s.copy()
            agree=parity(s,reference);cache=parity(s,rect[indices]);repeat_pass=all(parity(p[:,shoot],s)['passed'] for p in predictions)
            median=float(np.median([r['total_seconds'] for r in repetitions]));row=dict(batch_size=size,status='ok',windows=len(inputs),median_seconds=median,windows_per_second=len(inputs)/median,**agree,cache_parity=cache['passed'],cache_max_difference=cache['max_abs_shooting_difference'],repeat_parity=repeat_pass,eligible=agree['passed'] and cache['passed'] and repeat_pass)
            details[str(size)]=dict(summary=row,repetitions=repetitions,scores=s.tolist(),cache_agreement=cache);rows.append(row);print('Batch:',row,flush=True)
        except Exception as exc:
            (out/f'batch_{size}_error.txt').write_text(traceback.format_exc(),encoding='utf-8');rows.append(dict(batch_size=size,status='error',eligible=False,error=str(exc)));print(f'Batch {size} failed: {exc}',flush=True);stop=size==1 or 'out of memory' in str(exc).lower()
        finally:clear_device(args.device)
        write_csv(out/'batch_benchmark.csv',rows);bench.save_json(out/'batch_benchmark.json',report)
        if stop:break
    eligible=[r for r in rows if r.get('eligible')];best=max(eligible,key=lambda r:r['windows_per_second']) if eligible else None
    if best:best=dict(best,speedup_vs_batch1=best['windows_per_second']/rows[0]['windows_per_second'])
    report['selected']=best;bench.save_json(out/'batch_benchmark.json',report);print('Selected batch:',best,flush=True)
    del inputs,prepared;clear_device(args.device)
    if not best or args.smoke_test or args.benchmark_only:return
    size=best['batch_size'];scores=np.full_like(rect,np.nan);items=[];ids=[];transfer=forward=0.;start=time.perf_counter()
    def flush():
        nonlocal transfer,forward
        p,a,b=forward_batch(model,items,args.device);scores[ids]=p[:,shoot];transfer+=a;forward+=b;items.clear();ids.clear()
    for i,x in prepare_tensors(args,processor,list(range(len(rect)))):
        items.append(x);ids.append(i)
        if len(items)==size:flush()
        if (i+1)%50==0:print(f'Full batch run {i+1}/{len(rect)}',flush=True)
    if items:flush()
    elapsed=time.perf_counter()-start;assert np.isfinite(scores).all()
    regressions=[]
    for name,_,g in scenarios():
        a=bench.run_evaluation(rect,g,TH);b=bench.run_evaluation(scores,g,TH);c=compare(a,b)
        if any(c.values()) or b['fp']>a['fp']:regressions.append(dict(case=name,regressions=c,fp_change=b['fp']-a['fp']))
    p=parity(scores,rect);sel=None
    if selected:
        mask=skip_mask(bench.geometry_events,selected['guard_seconds']);filtered=scores.copy();filtered[mask]=np.nan
        sel=dict(guard_seconds=selected['guard_seconds'],skipped=int(mask.sum()),evaluation=bench.run_evaluation(filtered,bench.geometry_events,TH),scope='simulation on fresh scores, not measured selective latency')
    result=dict(provenance=prov,batch_size=size,device=args.device,threshold=TH,scores=scores.tolist(),cache_parity=p,normal=bench.run_evaluation(scores,bench.geometry_events,TH),baseline=bench.run_evaluation(rect,bench.geometry_events,TH),regression_cases=regressions,validated=bool(p['passed'] and not regressions),full_runtime_seconds=elapsed,transfer_seconds=transfer,forward_seconds=forward,original_cached_runtime_seconds=raw['runtime_seconds'],selective=sel)
    bench.save_json(out/'full_batch_validation.json',result);print('Full validation:',result['validated'],p,'runtime',elapsed,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[3]);p.add_argument('--video',default='session_01.mp4');p.add_argument('--device',default='mps')
    for n in ('run-dir','extended-run-dir','timeline','tracking','annotations','output-dir'):p.add_argument('--'+n,type=Path)
    p.add_argument('--cache-only',action='store_true');p.add_argument('--benchmark-only',action='store_true');p.add_argument('--smoke-test',action='store_true');p.add_argument('--batch-sizes',nargs='+',type=int,default=[1,2,4,8,16]);p.add_argument('--sample-windows',type=int,default=64);p.add_argument('--repeats',type=int,default=2)
    args=p.parse_args()
    if min(args.batch_sizes)<1 or args.sample_windows<1 or args.repeats<1:p.error('Invalid batch configuration')
    if args.smoke_test:args.sample_windows=min(args.sample_windows,4);args.batch_sizes=[s for s in args.batch_sizes if s<=4];args.repeats=1
    original,timeline=prepare_run(args);rect,roi,raw=read_cache(args,original,timeline)
    out=args.output_dir or Path(__file__).resolve().parent/'final_optimization_outputs'/Path(args.video).stem/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True,exist_ok=False);print('Outputs:',out,flush=True)
    prov={**original['provenance'],'extended_run':str(args.extended_run_dir),'mode':MODE,'threshold':TH,'scope':'development-only'}
    try:
        selected=selective(out,rect,prov);person_failure(out,rect,roi,prov)
        if not args.cache_only:batch_test(args,out,rect,raw,selected,prov)
    except Exception:
        (out/'error.txt').write_text(traceback.format_exc(),encoding='utf-8');raise
    print('Saved:',out,flush=True)

if __name__=='__main__':main()
