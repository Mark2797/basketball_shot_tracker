#!/usr/bin/env python3
"""MViTv2-S spatial-input ablation; reuse the original sampled windows.

Compare cached person-centered ROI with official preprocessing of a full
frame (which still center-crops), and aspect-preserving full-frame letterbox
without any spatial crop. Evaluate both common ROI availability and full
availability. Report fixed original threshold as well as independently
selected development thresholds. No new model weights or training.
"""
import argparse
import sys
import time
import traceback
from contextlib import closing
from datetime import datetime
from pathlib import Path
import numpy as np
import test_action_models as bench
from test_frame_level_actions import prepare_run

MODES = ('full-center', 'full-letterbox', 'roi')
NAME = 'mvit-v2-s'


def preprocess(images, mode, processor):
    import torch
    from torchvision.transforms import functional as F
    from torchvision.transforms import InterpolationMode
    x = torch.from_numpy(np.ascontiguousarray(images)).permute(0,3,1,2)
    if mode != 'full-letterbox':
        # Original model transform: resize, center crop, normalize, C,T,H,W.
        return processor(x)
    # Fit the entire 16:9 frame inside 224x224; no center crop afterwards.
    # Use the official normalization, but a different spatial transform.
    h,w = x.shape[-2:]
    scale = min(224/h,224/w)
    rh,rw = max(1,round(h*scale)),max(1,round(w*scale))
    x = F.resize(x,[rh,rw],interpolation=InterpolationMode.BILINEAR,antialias=True)
    dh,dw=224-rh,224-rw
    x = F.pad(x,[dw//2,dh//2,dw-dw//2,dh-dh//2],fill=128)
    x = F.convert_image_dtype(x,torch.float32)
    x = F.normalize(x,processor.mean,processor.std)
    return x.permute(1,0,2,3).contiguous()


def infer_mode(args,out,mode,model,processor,labels):
    import torch
    import cv2
    bench.cv2 = cv2
    from stage1.video_processor import VideoProcessor
    video = VideoProcessor(args.root/'data/raw'/args.video)
    if video.get_metadata()!=bench.metadata:raise ValueError('Original video metadata mismatch')
    shoot = next(i for i,s in enumerate(labels) if s.strip().lower()=='shooting basketball')
    scores = np.full(len(bench.windows),np.nan)
    sampled = bench.windows[:3] if args.smoke_test else bench.windows
    predictions=[];model_seconds=0.;preprocess_seconds=0.;start=time.perf_counter()
    with closing(bench.iter_sampled_windows(video,sampled)) as samples:
        for i,sample in enumerate(samples):
            cached=bench.timeline_results[i]
            images=sample['images'];bbox=None;prediction=None
            if mode=='roi':
                roi=bench.create_temporal_roi(sample,bench.tracking_frames,padding_ratio=.5,min_person_coverage=0.)
                if roi['bbox']!=cached['roi_bbox'] or not np.isclose(roi['person_coverage'],cached['person_coverage']):
                    raise ValueError('ROI differs from original cache')
                images=roi['images'];bbox=roi['bbox']
            if images is not None:
                bench.sync(args.device);t0=time.perf_counter()
                with torch.inference_mode():
                    x=preprocess(images,mode,processor).unsqueeze(0).to(args.device)
                    if tuple(x.shape)!=(1,3,16,224,224):raise ValueError(f'Unexpected input shape: {tuple(x.shape)}')
                    bench.sync(args.device);preprocess_seconds+=time.perf_counter()-t0
                    t1=time.perf_counter()
                    probs=model(x).float().softmax(-1)[0].cpu().numpy()
                    bench.sync(args.device);model_seconds+=time.perf_counter()-t1
                if len(probs)!=len(labels) or not np.all(np.isfinite(probs)):raise ValueError('Invalid predictions')
                scores[i]=float(probs[shoot]);ranked=np.argsort(-probs)
                prediction=dict(shooting_score=float(scores[i]),shooting_rank=int(np.flatnonzero(ranked==shoot)[0]+1),top_predictions=[dict(label=labels[j],score=float(probs[j])) for j in ranked[:5]])
            predictions.append(dict(window_id=sample['window_id'],roi_bbox=bbox,prediction=prediction))
            if (i+1)%25==0 or i+1==len(sampled):print(f'{mode}: {i+1}/{len(sampled)} windows',flush=True)
    info=dict(model=NAME,mode=mode,device=args.device,smoke_test=args.smoke_test,num_inferred_windows=int(np.isfinite(scores).sum()),preprocess_seconds=preprocess_seconds,model_forward_seconds=model_seconds,inference_seconds=preprocess_seconds+model_seconds,runtime_seconds=time.perf_counter()-start,predictions=predictions)
    bench.save_json(out/f'{mode}_inference.json',info)
    if not args.smoke_test:
        expected=bench.common_mask if mode=='roi' else np.ones(len(scores),dtype=bool)
        if not np.array_equal(np.isfinite(scores),expected):raise ValueError('Unexpected prediction availability')
    return scores,info


def fixed_evaluation(scores,threshold):
    """Keep the original threshold; identical scenarios, no retuning."""
    normal=bench.run_evaluation(scores,bench.geometry_events,threshold)
    action=bench.run_evaluation(scores,[],threshold)
    random=[];targeted=[]
    for seed in bench.RANDOM_SEEDS:
        d=bench.randomly_remove_observations(bench.original_distances,.75,seed)
        random.append(dict(seed=seed,**bench.evaluate_model_configuration(scores,threshold,bench.generate_geometry_events_from_distances(d))))
    for shot in bench.ground_truth:
        d=bench.original_distances.copy();d[(bench.frame_times>=shot['start_time'])&(bench.frame_times<=shot['end_time'])]=np.nan
        targeted.append(dict(targeted_shot_id=shot['shot_id'],**bench.evaluate_model_configuration(scores,threshold,bench.generate_geometry_events_from_distances(d))))
    def summarize(trials):
        return dict(worst_strict_recall=min(r['strict_recall'] for r in trials),worst_tolerant_recall=min(r['tolerant_recall'] for r in trials),worst_full_coverage=min(r['full_coverage'] for r in trials),max_missing_clips=max(r['missing'] for r in trials),trials=trials)
    return dict(selected_threshold=threshold,action_only=action,hybrid=normal,geometry_loss_75_percent=summarize(random),targeted_failure=summarize(targeted),threshold_sweep=[])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[3]);p.add_argument('--video',default='session_01.mp4');p.add_argument('--device',default='mps')
    for name in ('run-dir','timeline','tracking','annotations','output-dir'):p.add_argument('--'+name,type=Path)
    p.add_argument('--modes',nargs='+',choices=MODES,default=['full-center','full-letterbox'])
    p.add_argument('--smoke-test',action='store_true',help='First three windows only; no full evaluation')
    args=p.parse_args();original,timeline=prepare_run(args)
    out=args.output_dir or Path(__file__).resolve().parent/'input_mode_outputs'/Path(args.video).stem/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True,exist_ok=False)
    print('Outputs:',out,flush=True)
    sys.path.insert(0,str(args.root))
    from torchvision.models.video import mvit_v2_s,MViT_V2_S_Weights
    weights=MViT_V2_S_Weights.DEFAULT;processor=weights.transforms();labels=weights.meta['categories']
    print('Official transform:',processor,flush=True)
    model=mvit_v2_s(weights=weights).to(args.device).eval()
    cached=np.asarray(timeline['scores'][NAME],dtype=float)
    if not np.array_equal(np.isfinite(cached),bench.common_mask):raise ValueError('Invalid cached ROI availability')
    threshold=original['models'][NAME]['selected_threshold']
    results={'Geometry-only':original['models']['Geometry-only'],'ROI-cached':original['models'][NAME]}
    score_series={'ROI-cached':cached};timing={'ROI-cached':original['timing'][NAME]};failures={};fixed={'ROI-cached':fixed_evaluation(cached,threshold)} if not args.smoke_test else {};regression={}
    for mode in dict.fromkeys(args.modes):
        try:
            scores,info=infer_mode(args,out,mode,model,processor,labels)
            if args.smoke_test:continue
            timing[mode]={k:v for k,v in info.items() if k!='predictions'}
            variants={mode:scores}
            if mode!='roi':variants[mode+'-common-mask']=np.where(bench.common_mask,scores,np.nan)
            else:
                delta=np.abs(scores[bench.common_mask]-cached[bench.common_mask]);regression=dict(mean_abs_score_difference=float(delta.mean()),max_abs_score_difference=float(delta.max()),threshold_decisions_changed=int(np.sum((scores[bench.common_mask]>=threshold)!=(cached[bench.common_mask]>=threshold))))
            for name,series in variants.items():
                results[name]=bench.compare_model(name,series);score_series[name]=series;fixed[name]=fixed_evaluation(series,threshold)
        except Exception:
            failures[mode]=traceback.format_exc();(out/f'{mode}_error.txt').write_text(failures[mode],encoding='utf-8');print(f'{mode} failed; see error log',flush=True)
    if args.smoke_test:
        print('Smoke test completed; failures:',list(failures));return int(bool(failures))
    provenance={**original['provenance'],'source_run':str(args.run_dir),'device':args.device,'input_modes':list(dict.fromkeys(args.modes)),'full_letterbox':'fit to 224 square, RGB 128 padding, official normalization, no crop','fixed_threshold':threshold,'roi_regression':regression}
    bench.write_reports(out,score_series,results,timing,failures,provenance)
    bench.save_json(out/'fixed_threshold_comparison.json',dict(metadata=bench.metadata,provenance=provenance,models=fixed,scope='development-only, no threshold retuning'))
    print('Fixed-threshold results:')
    for name,r in fixed.items():
        h=r['hybrid'];print(f"{name:26} {h['tp']} TP {h['fp']} FP {h['fn']} FN | worst random recall {r['geometry_loss_75_percent']['worst_tolerant_recall']:.2%}")
    print('Saved:',out);return int(bool(failures))


if __name__=='__main__':raise SystemExit(main())
