#!/usr/bin/env python3
"""Compare official SlowFast MViTv2-B K400 weights against cached MViTv2-S.

Uses Torchvision's MViT implementation with the official Base architecture
configuration, and an explicit, strict state-dict port (no remote code).
Requires the official checkpoint in models/; restricted loading stays on.
Run beside test_action_models.py and test_frame_level_actions.py.
"""
import os
os.environ['ULTRALYTICS_SAFE_LOAD'] = '1'
os.environ['TORCH_FORCE_WEIGHTS_ONLY_LOAD'] = '1'

import argparse
import re
import sys
import time
import traceback
from contextlib import closing
from datetime import datetime
from pathlib import Path

import numpy as np
import test_action_models as bench
from test_frame_level_actions import prepare_run

CHECKPOINT = 'MViTv2_B_32x3_k400_f304025456.pyth'
SOURCE = 'https://dl.fbaipublicfiles.com/pyslowfast/model_zoo/mvitv2/pysf_video_models/' + CHECKPOINT
CONFIG = 'https://github.com/facebookresearch/SlowFast/blob/main/configs/Kinetics/MVITv2_B_32x3.yaml'
NAME = 'mvit-v2-b'
NUM_FRAMES = 32


def build_base():
    """24 blocks; channel/head doubling and adaptive KV strides at 2,5,21."""
    from torchvision.models.video.mvit import MViT, MSBlockConfig
    blocks=[]
    channels, heads, kv_stride = 96, 1, 8
    for i in range(24):
        downsample = i in (2,5,21)
        out_channels = channels * (2 if downsample else 1)
        if downsample:
            heads *= 2
            kv_stride //= 2
        q_stride=2 if downsample else 1
        blocks.append(MSBlockConfig(num_heads=heads,input_channels=channels,output_channels=out_channels,
            kernel_q=[3,3,3],kernel_kv=[3,3,3],stride_q=[1,q_stride,q_stride],stride_kv=[1,kv_stride,kv_stride]))
        channels=out_channels
    return MViT(spatial_size=(224,224),temporal_size=32,block_setting=blocks,
                residual_pool=True,residual_with_cls_embed=False,rel_pos_embed=True,proj_after_attn=True,
                dropout=.5,attention_dropout=0.,stochastic_depth_prob=.3,num_classes=400,
                patch_embed_kernel=(3,7,7),patch_embed_stride=(2,4,4),patch_embed_padding=(1,3,3))


def translate_key(key):
    """SlowFast parameter names -> Torchvision MViT parameter names."""
    if key.startswith('module.'):
        key=key[len('module.'):]
    if key == 'cls_token':return 'pos_encoding.class_token'
    key=key.replace('patch_embed.proj.','conv_proj.').replace('head.projection.','head.1.')
    key=key.replace('.attn.proj.','.attn.project.0.')
    # Block-level residual projection (distinct from attention projection).
    key=re.sub(r'^blocks\.(\d+)\.proj\.',r'blocks.\1.project.',key)
    key=re.sub(r'\.attn\.pool_([qkv])\.',r'.attn.pool_\1.pool.',key)
    key=re.sub(r'\.attn\.norm_([qkv])\.',r'.attn.pool_\1.norm_act.0.',key)
    key=key.replace('.mlp.fc1.','.mlp.0.').replace('.mlp.fc2.','.mlp.3.')
    return key


def port_state_dict(model, source_state):
    """Fail on missing, unexpected, duplicate or wrong-shaped tensors."""
    import torch
    target=model.state_dict(); converted={}
    for key,value in source_state.items():
        dest=translate_key(key)
        if dest not in target:
            raise ValueError(f'Unexpected source key: {key} -> {dest}')
        if dest in converted or not torch.is_tensor(value):
            raise ValueError(f'Duplicate or non-tensor source parameter: {key}')
        if dest=='pos_encoding.class_token':
            if value.numel()!=target[dest].numel():raise ValueError('Invalid class token shape')
            value=value.reshape(target[dest].shape)
        if value.shape!=target[dest].shape:
            raise ValueError(f'Shape mismatch: {key}: {tuple(value.shape)} != {tuple(target[dest].shape)}')
        converted[dest]=value
    missing=set(target)-set(converted)
    if missing:raise ValueError(f'Missing parameters: {sorted(missing)}')
    model.load_state_dict(converted,strict=True)
    return len(converted)


def load_model(path, device):
    import torch
    if not path.is_file():raise FileNotFoundError(f'Download the official checkpoint first: {SOURCE}\nExpected path: {path}')
    # No pickle fallback, custom allowlisting or third-party package imports.
    payload=torch.load(path,map_location='cpu',weights_only=True)
    if not isinstance(payload,dict) or 'model_state' not in payload:
        raise ValueError('Expected the official SlowFast model_state checkpoint')
    model=build_base()
    loaded=port_state_dict(model,payload['model_state'])
    del payload
    params=sum(p.numel() for p in model.parameters())
    if not 50_000_000 <= params <= 52_000_000:raise ValueError(f'Unexpected Base parameter count: {params}')
    print(f'Strict checkpoint port: {loaded} tensors; {params:,} parameters',flush=True)
    return model.to(device).eval(),params,loaded


def base_windows():
    """32 distinct observed frames within the original 2-second windows."""
    result=[]
    for window in bench.windows:
        start,end=window['start_time'],window['end_time']
        targets=start+(np.arange(NUM_FRAMES)+.5)*(end-start)/NUM_FRAMES
        # Clamp to the last real frame strictly inside the window. The
        # midpoint of the final sampling bin may otherwise round past it.
        lo=int(np.searchsorted(bench.frame_times,start,side='left'))
        hi=int(np.searchsorted(bench.frame_times,end,side='left'))-1
        if hi-lo+1<NUM_FRAMES:
            raise ValueError('Not enough distinct real frames within window')
        ids=np.clip(np.searchsorted(bench.frame_times,targets,side='left'),lo,hi)
        if max(ids)>=len(bench.frame_times) or len(set(ids))!=NUM_FRAMES:
            raise ValueError('32 distinct sampled frames unavailable; no silent frame duplication')
        timestamps=bench.frame_times[ids]
        if np.any(timestamps<start) or np.any(timestamps>=end):raise ValueError('Sampled frame outside window')
        result.append({**window,'frame_ids':ids.tolist(),'timestamps':timestamps.tolist()})
    return result


def crop_cached_roi(images,bbox):
    """Reuse the exact original spatial ROI, including rectangular letterbox."""
    x1,y1,x2,y2=bbox
    cropped=np.ascontiguousarray(images[:,y1:y2,x1:x2,:])
    h,w=cropped.shape[1:3];side=max(h,w)
    if h<=0 or w<=0:raise ValueError('Empty cached ROI')
    dh,dw=side-h,side-w
    if dh or dw:cropped=np.pad(cropped,((0,0),(dh//2,dh-dh//2),(dw//2,dw-dw//2),(0,0)),mode='constant',constant_values=128)
    return cropped


def infer(args, out, model, sampled, params, loaded):
    import torch
    from torchvision.models.video import MViT_V2_S_Weights
    weights=MViT_V2_S_Weights.DEFAULT
    labels=weights.meta['categories']
    shoot=next(i for i,s in enumerate(labels) if s.strip().lower()=='shooting basketball')
    processor=weights.transforms() # Same 224 crop, 256 resize, normalization as Small.
    scores=np.full(len(bench.windows),np.nan);predictions=[];model_seconds=0.
    sys.path.insert(0,str(args.root))
    from stage1.video_processor import VideoProcessor
    import cv2
    bench.cv2=cv2
    video=VideoProcessor(args.root/'data/raw'/args.video)
    if video.get_metadata()!=bench.metadata:raise ValueError('Original video metadata mismatch')
    start=time.perf_counter()
    with closing(bench.iter_sampled_windows(video,sampled)) as samples:
        for i,sample in enumerate(samples):
            original=bench.timeline_results[i]
            bbox=original['roi_bbox']; pred=None
            if bbox is not None:
                images=crop_cached_roi(sample['images'],bbox)
                bench.sync(args.device);t0=time.perf_counter()
                with torch.inference_mode():
                    x=torch.from_numpy(images).permute(0,3,1,2)
                    x=processor(x).unsqueeze(0).to(args.device)
                    if tuple(x.shape)!=(1,3,32,224,224):raise ValueError(f'Wrong shape {tuple(x.shape)}')
                    probs=model(x).float().softmax(-1)[0].cpu().numpy()
                bench.sync(args.device);model_seconds+=time.perf_counter()-t0
                if len(probs)!=400 or not np.all(np.isfinite(probs)):raise ValueError('Invalid output probabilities')
                ranked=np.argsort(-probs);scores[i]=float(probs[shoot])
                pred=dict(shooting_score=float(scores[i]),shooting_rank=int(np.flatnonzero(ranked==shoot)[0]+1),
                          top_predictions=[dict(label=labels[j],score=float(probs[j])) for j in ranked[:5]])
            predictions.append({**{k:v for k,v in sample.items() if k!='images'},'roi_bbox':bbox,'prediction':pred})
            if (i+1)%25==0 or (i+1)==len(sampled):print(f'{NAME}: {i+1}/{len(sampled)} windows',flush=True)
    info=dict(model=NAME,source=SOURCE,official_config=CONFIG,checkpoint_sha256=bench.sha256(args.checkpoint),
        checkpoint=str(args.checkpoint),parameters=params,strict_loaded_tensors=loaded,device=args.device,
        num_frames_per_window=32,window_seconds=2.0,window_stride_seconds=.25,input='original_cached_spatial_roi',
        sampling='32 distinct real frames per original 2-second window; not original 32x3 training cadence',
        num_inferred_windows=int(np.isfinite(scores).sum()),inference_seconds=model_seconds,runtime_seconds=time.perf_counter()-start,
        predictions=predictions,smoke_test=args.smoke_test)
    bench.save_json(out/f'{NAME}_inference.json',info)
    if not args.smoke_test and not np.array_equal(np.isfinite(scores),bench.common_mask):raise ValueError('Base availability differs from Small ROI mask')
    return scores,info


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[3]);p.add_argument('--video',default='session_01.mp4');p.add_argument('--device',default='mps')
    for name in ('run-dir','timeline','tracking','annotations','output-dir','checkpoint'):p.add_argument('--'+name,type=Path)
    p.add_argument('--smoke-test',action='store_true',help='Check checkpoint and first three windows; do not evaluate full-video metrics')
    args=p.parse_args();args.checkpoint=args.checkpoint or Path(__file__).resolve().parent/'models'/CHECKPOINT
    original,timeline=prepare_run(args); sampled=base_windows()
    out=args.output_dir or Path(__file__).resolve().parent/'mvit_base_outputs'/Path(args.video).stem/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False);print('Outputs:',out,flush=True)
    try:
        model,params,loaded=load_model(args.checkpoint,args.device)
        scores,info=infer(args,out,model,sampled[:3] if args.smoke_test else sampled,params,loaded)
        if args.smoke_test:
            if not np.any(np.isfinite(scores)):raise ValueError('Smoke test found no valid ROI windows')
            print('Smoke test passed. No full-video evaluation performed.');return 0
        # Reuse exact existing Small and Geometry results; evaluate Base with same policy.
        results={n:original['models'][n] for n in ('Geometry-only','mvit-v2-s')}
        results[NAME]=bench.compare_model(NAME,scores)
        scores_by_model={'mvit-v2-s':np.asarray(timeline['scores']['mvit-v2-s'],dtype=float),NAME:scores}
        timing={'mvit-v2-s':original['timing']['mvit-v2-s'],NAME:{k:info[k] for k in ('num_inferred_windows','inference_seconds','runtime_seconds')}}
        provenance={**original['provenance'],'device':args.device,'source_run':str(args.run_dir),'base_checkpoint_sha256':info['checkpoint_sha256'],
            'base_sampling':'32 real frames in the original 2s window; same cached ROI; official training cadence differs'}
        bench.write_reports(out,scores_by_model,results,timing,{},provenance)
        return 0
    except Exception:
        (out/'error.txt').write_text(traceback.format_exc(),encoding='utf-8');raise


if __name__=='__main__':raise SystemExit(main())
