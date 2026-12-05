#!/usr/bin/env python3
"""Development-only pretrained pre-takeoff benchmark. No training or holdout access.
Run from the project root, with the existing Phase 5B dependencies.
Optional third-party repositories must be explicitly installed by the user.
"""
import argparse
import csv
import gc
import hashlib
import importlib.metadata
import json
import math
import re
import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import test_bic_generalization as gen
from test_bic_generalization import base, ref

MODELS = ('current_local', 'clip', 'qwen4b', 'qwen8b', 'contactvision', 'rempe', 'vit_lstm', 'jes')
CLIP_ID = 'openai/clip-vit-large-patch14'
QWEN_IDS = {f'qwen{x}b': f'mlx-community/Qwen3-VL-{x}B-Instruct-4bit' for x in (4,8)}
PROMPTS = [
    'A basketball player preparing to shoot, feet on the basketball court.',
    'A basketball player about to jump for a shot, toes still touching the court.',
    'A basketball player airborne during a jump shot, both feet off the court.',
    'A basketball player landing on the court after a jump shot.',
]
VLM_PROMPT = ('The images show one basketball shooting attempt in chronological order. '
              'Each panel has its actual clip frame ID above it. Find the last frame with at least one '
              'of the shooter\'s feet touching the court immediately before the shooting jump, not a '
              'step, a landing, or the ball release. If there is no jump, select a grounded frame '
              'during the shooting action. If you cannot tell, return unknown. '
              'Return only a JSON object {"frame_id": integer or null, "event": "jump" or "standing" or "unknown"}.')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def shot_name(shot):
    return f"shot_{shot['info']['shot_id']:03d}"


def frame_ids(shot):
    return [r['source_frame_id'] for r in shot['records']]


def decode(shot, meta):
    for i,f in enumerate_frames(shot, meta):
        yield i, f.to_ndarray(format='bgr24')


def enumerate_frames(shot, meta):
    import av
    origin = None
    n = 0
    with av.open(str(shot['clip'])) as con:
        for i,f in enumerate(con.decode(video=0)):
            if i >= len(shot['records']) or f.time is None or (f.width,f.height)!=(meta['width'],meta['height']):
                raise ValueError('Invalid clip frame count or dimensions')
            if origin is None: origin = float(f.time)
            if abs(float(f.time)-origin-shot['records'][i]['clip_timestamp'])>2e-6:
                raise ValueError('Clip timestamp mismatch')
            n += 1
            yield i,f
    if n != len(shot['records']): raise ValueError('Clip frame count mismatch')


def crop_bounds(shot, meta):
    # Fixed per-clip crop preserves relative movement and court context. No labels.
    boxes = [base.box(r['person']) for r in shot['records']]
    boxes = [b for b in boxes if b is not None]
    if not boxes: return (0,0,meta['width'],meta['height'])
    b = np.array(boxes); h = float(np.median(b[:,3]-b[:,1])); pad = .35*h
    return (max(0,int(np.floor(b[:,0].min()-pad))),max(0,int(np.floor(b[:,1].min()-pad))),
            min(meta['width'],int(np.ceil(b[:,2].max()+pad))),min(meta['height'],int(np.ceil(b[:,3].max()+pad))))


def images_for(shot, meta):
    from PIL import Image
    x1,y1,x2,y2 = crop_bounds(shot,meta)
    result=[]
    for _,bgr in decode(shot,meta):
        im=Image.fromarray(bgr[y1:y2,x1:x2,::-1].copy())
        im.thumbnail((640,640),Image.Resampling.LANCZOS)
        result.append(im)
    return result


def sheet(images, indices, path):
    from PIL import Image, ImageDraw
    # Four columns, labels are exact zero-based clip IDs. Never include GT.
    w,h=320,280; cols=4; rows=math.ceil(len(indices)/cols)
    panel=Image.new('RGB',(w*cols,h*rows),'white'); draw=ImageDraw.Draw(panel)
    for j,i in enumerate(indices):
        x=(j%cols)*w; y=(j//cols)*h
        im=images[i].copy(); im.thumbnail((w-8,h-26),Image.Resampling.LANCZOS)
        panel.paste(im,(x+(w-im.width)//2,y+22+(h-22-im.height)//2))
        draw.text((x+8,y+4),f'FRAME {i:04d}',fill='black')
    panel.save(path)


def parse_vlm(text, allowed):
    # No guessing from arbitrary digits, no snapping out-of-range outputs.
    for match in re.finditer(r'\{[^{}]*\}',text):
        try: v=json.loads(match.group())
        except json.JSONDecodeError: continue
        if not isinstance(v,dict): continue
        i=v.get('frame_id'); e=v.get('event')
        if e=='unknown' and i is None: return None,'unknown'
        if type(i) is int and i in allowed and e in ('jump','standing'): return i,e
    return None,'invalid_response'


def clip_select(probs):
    # Require a predicted preparing/pre-takeoff -> airborne boundary.
    # Rank by joint pre/air probability of the adjacent pair. This is a
    # classification heuristic, not a learned temporal detector.
    cls=np.argmax(probs,axis=1)
    candidates=[i for i in range(len(cls)-1) if cls[i] in (0,1) and cls[i+1]==2]
    if not candidates:return None,[]
    return max(candidates,key=lambda i: (float((probs[i,0]+probs[i,1])*probs[i+1,2]),-i)),candidates


def contact_select(labels):
    # A complete ground -> air -> ground run, longest first, earliest tie.
    # Unknown (-1) breaks runs; never silently interpret as airborne.
    a=np.asarray(labels); runs=[]; i=0
    while i<len(a):
        if a[i]!=0: i+=1; continue
        start=i
        while i<len(a) and a[i]==0:i+=1
        if start>0 and i<len(a) and a[start-1]==1 and a[i]==1:
            runs.append((start-1,i,i-start))
    return (max(runs,key=lambda r:(r[2],-r[0]))[0] if runs else None),runs


def contact_states(a,n):
    a=np.asarray(a)
    if a.shape!=(n,4) or not np.isfinite(a).all() or not np.isin(a,[0,1]).all():
        raise ValueError(f'Expected binary (T,4) contact labels, got {a.shape}')
    return np.any(a==1,axis=1).astype(int)


def coco_to_body25(kp,score):
    # COCO-WholeBody 133 includes 6 genuine foot landmarks (17..22).
    # BODY_25 ordering: nose, neck, R shoulder..., midhip, R hip..., L eye...
    kp=np.asarray(kp); score=np.asarray(score).reshape(-1)
    if kp.shape!=(133,2) or score.shape!=(133,):raise ValueError('Expected COCO-WholeBody 133 points')
    src=np.column_stack([kp,score]); src[~np.isfinite(src).all(axis=1)]=0
    src[src[:,2]<=0]=0
    out=np.zeros((25,3),np.float32)
    mapping={0:0,2:6,3:8,4:10,5:5,6:7,7:9,9:12,10:14,11:16,12:11,13:13,14:15,15:2,16:1,17:4,18:3,19:17,20:18,21:19,22:20,23:21,24:22}
    for j,k in mapping.items():out[j]=src[k]
    for j,k,l in [(1,5,6),(8,11,12)]:
        if min(src[k,2],src[l,2])>0:
            out[j,:2]=(src[k,:2]+src[l,:2])/2;out[j,2]=min(src[k,2],src[l,2])
    return out


def rtm_body25(shot,meta,model):
    # Select pose using tracked person center and keypoint-box overlap. No labels.
    result=[]
    for i,img in decode(shot,meta):
        b=base.box(shot['records'][i]['person']); out=np.zeros((25,3),np.float32)
        if b is not None:
            pad=.25*(b[3]-b[1]);x=max(0,int(b[0]-pad));y=max(0,int(b[1]-pad));x2=min(meta['width'],int(np.ceil(b[2]+pad)));y2=min(meta['height'],int(np.ceil(b[3]+pad)))
            if x2>x and y2>y:
                pts,scores=model(img[y:y2,x:x2]); choices=[]
                for p,s in zip(pts,scores):
                    p=np.asarray(p).copy(); s=np.asarray(s).reshape(-1)
                    if p.shape!=(133,2) or s.shape!=(133,):raise ValueError('RTMLib did not return COCO WholeBody')
                    p+=np.array([x,y]); good=(s[:17]>=.3)&np.isfinite(p[:17]).all(axis=1)
                    if good.sum()<3:continue
                    q=p[:17][good]; bb=np.r_[q.min(axis=0),q.max(axis=0)]
                    if np.any(bb[2:]<=bb[:2]):continue
                    overlap=base.iou(b,bb)
                    if overlap>=.3:choices.append((overlap,coco_to_body25(p,s)))
                if choices:out=max(choices,key=lambda v:v[0])[1]
        result.append(out)
    return np.stack(result)


def write_body_json(body,folder):
    folder.mkdir(parents=True,exist_ok=False)
    for i,p in enumerate(body):
        base.write(folder/f'{i:08d}_keypoints.json',{'version':1.3,'people':[{'pose_keypoints_2d':p.reshape(-1).astype(float).tolist()}]})


# Compatibility shim confined to the old repository subprocess; never edits the repo.
LEGACY_REMPE = "import numpy as np,sys,runpy; [setattr(np,k,v) for k,v in [('int',int),('float',float),('bool',bool)] if k not in vars(np)]; p=sys.argv[1]; sys.argv=sys.argv[1:]; sys.path.insert(0,'contact_learning'); runpy.run_path(p,run_name='__main__')"

def run_cmd(cmd,cwd,log):
    with open(log,'w') as f:
        subprocess.run([str(x) for x in cmd],cwd=cwd,stdout=f,stderr=subprocess.STDOUT,check=True)


def external_labels(path,shot,kind):
    # External model export: exact frame mapping required; never silently truncate.
    x=base.read(path)
    if x.get('source_frame_ids')!=frame_ids(shot):raise ValueError('External frame IDs mismatch')
    if x.get('model')!=kind:raise ValueError('External model identifier mismatch')
    if not isinstance(x.get('provenance'),dict) or not x['provenance']:raise ValueError('External provenance required')
    if kind=='vit_lstm':
        arr=np.asarray(x['labels']); n=len(shot['records'])
        if arr.shape!=(n,) or not np.isin(arr,[-1,0,1,2,3,4]).all():raise ValueError('Expected aligned ViT-LSTM classes -1..4')
        # Class 4 = sandpit, invalid for basketball, not a grounded label.
        state=np.where(arr==0,0,np.where(np.isin(arr,[1,2,3]),1,-1));i,runs=contact_select(state)
        return i,{'raw_labels':arr.tolist(),'runs':runs,'provenance':x['provenance']}
    # JES native event prediction must already be mapped to last grounded frame.
    i=x.get('clip_frame_id')
    if i is not None and (type(i) is not int or not 0<=i<len(shot['records'])):raise ValueError('Invalid JES frame')
    return i,{'provenance':x['provenance'],'native_events':x.get('native_events')}


def load_vit(weights,device):
    """Architecture described in fangevo/ViT-LSTM-Foot-Contact-Detection/main.py.
    Load full state dict strictly, no independent pretrained ViT download.
    The required 19-point layout/normalization and ankle crops are NOT inferred.
    """
    import torch
    from torch import nn
    import timm
    class Fusion(nn.Module):
        def __init__(self):
            super().__init__()
            self.attention=nn.Sequential(nn.Linear(1536,768),nn.Tanh(),nn.Linear(768,1),nn.Sigmoid())
            self.norm=nn.LayerNorm(768)
        def forward(self,v,p):
            w=self.attention(torch.cat([v,p],dim=-1))
            return self.norm(v*w+p*(1-w)+v)
    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.vit=timm.create_model('vit_base_patch16_224',pretrained=False)
            self.vit.head=nn.Identity()
            self.pose_proj=nn.Linear(38,768)
            self.fusion=Fusion()
            self.lstm=nn.LSTM(768,256,num_layers=2,dropout=.2,bidirectional=True,batch_first=True)
            self.layer_norm=nn.LayerNorm(512)
            self.classifier=nn.Linear(512,5)
        def sequence(self,features,poses):
            fused=self.fusion(features,self.pose_proj(poses))
            return self.classifier(self.layer_norm(self.lstm(fused)[0]))
    net=Network();net.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True)
    return net.to(device).eval()


def run_vit(model,folder,shot,device,batch):
    import torch
    from PIL import Image
    from torchvision import transforms
    info=base.read(folder/'manifest.json')
    if info.get('source_frame_ids')!=frame_ids(shot) or info.get('sidecar_sha256')!=shot['sidecar_sha256'] or not info.get('preprocessing'):
        raise ValueError('ViT input manifest mismatch or missing preprocessing details')
    poses=np.load(folder/'poses.npy',allow_pickle=False);n=len(shot['records'])
    if poses.shape!=(n,19,2) or not np.isfinite(poses).all():raise ValueError('Expected normalized native 19x2 input')
    files=[folder/'frames'/f'{j:08d}.png' for j in range(n)]
    if not all(p.is_file() for p in files):raise ValueError('Missing native ankle crop(s)')
    tf=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    with torch.inference_mode():
        features=[]
        for j in range(0,n,batch):
            imgs=[]
            for p in files[j:j+batch]:
                with Image.open(p) as im:imgs.append(tf(im.convert('RGB')))
            features.append(model.vit(torch.stack(imgs).to(device)))
        features=torch.cat(features).unsqueeze(0)
        pose=torch.as_tensor(poses,dtype=torch.float32,device=device).reshape(1,n,38)
        arr=model.sequence(features,pose).argmax(-1)[0].cpu().numpy()
    state=np.where(arr==0,0,np.where(np.isin(arr,[1,2,3]),1,-1));i,runs=contact_select(state)
    return i,{'raw_labels':arr.tolist(),'runs':runs,'preprocessing':info['preprocessing'],'poses_sha256':digest(folder/'poses.npy')}


def prediction(shot,pose,meta,i):
    if i is None:return {'keyframe':None,'ground_contact_point':None,'point_method':None}
    _,_,bp,pp=base.extract_features(shot,pose,meta)
    point=pp[i] if pp[i] is not None else bp[i]
    return {'keyframe':base.frame_ref(shot['records'][i]),'ground_contact_point':point,
            'point_method':'ankle_x_bbox_y' if pp[i] is not None else 'bbox_bottom_center' if point is not None else None}


def summary(rows,methods):
    results=[]
    for m in methods:
        r=[v for v in rows if v['method']==m]
        d={'method':m,'shots':len(r),'selected':sum(v['status']=='selected' for v in r),'unknown':sum(v['status']=='unknown' for v in r),'blocked':sum(v['status']=='blocked' for v in r),'errors':sum(v['status']=='error' for v in r),'within_2_frames':sum(v['frame_error'] is not None and v['frame_error']<=2 for v in r),'seconds':sum(v['seconds'] for v in r)}
        for k in ['frame_error','time_error_s','ground_error_px']:
            a=[v[k] for v in r if v[k] is not None];d[k+'_n']=len(a);d[k+'_mae']=float(np.mean(a)) if a else None;d[k+'_max']=float(max(a)) if a else None
        results.append(d)
    return results


def self_check():
    assert parse_vlm('{"frame_id": 3, "event":"jump"}',[3,4])==(3,'jump')
    assert parse_vlm('{"frame_id": 9, "event":"jump"}',[3,4])[0] is None
    assert parse_vlm('{"frame_id": null, "event":"unknown"}',[3])[0] is None
    assert contact_select([1,0,0,1,0,1])[0]==0
    assert contact_select([1,0,-1,0,1])[0] is None
    p=np.arange(266).reshape(133,2);s=np.ones(133);b=coco_to_body25(p,s)
    assert np.array_equal(b[19,:2],p[17]) and np.array_equal(b[24,:2],p[22])
    assert clip_select(np.array([[.1,.7,.1,.1],[.1,.1,.7,.1]]))[0]==0
    assert prediction is not None


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('development-run','development-cache','pose-cache'):ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--development-annotations',type=Path);ap.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS));ap.add_argument('--device',default='mps');ap.add_argument('--clip-batch',type=int,default=16)
    ap.add_argument('--contactvision-repo',type=Path);ap.add_argument('--rempe-repo',type=Path);ap.add_argument('--rempe-weights',type=Path)
    ap.add_argument('--vit-input-dir',type=Path);ap.add_argument('--vit-weights',type=Path);ap.add_argument('--external-labels',type=Path);ap.add_argument('--body25-dir',type=Path,help='Reuse this benchmark body25 cache directory');ap.add_argument('--output',type=Path);ap.add_argument('--limit',type=int);ap.add_argument('--self-test',action='store_true')
    args=ap.parse_args();self_check()
    if args.clip_batch<1 or (args.limit is not None and args.limit<1):ap.error('positive batch/limit required')
    if base.read(args.development_run/'extraction_summary.json')['metadata']['source_video']!='session_01.mp4':ap.error('Development only: session_01.mp4')
    data=base.load_inputs(args.development_run,args.development_cache,args.development_annotations); poses=base.load_pose_cache(args.pose_cache,data)
    meta=data['metadata']; shots=data['shots'][:args.limit]; cal=base.calibrate(data)
    out=(args.output or Path(__file__).parent/'outputs'/'pretrained_pretakeoff'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve();out.mkdir(parents=True,exist_ok=False)
    rows=[];details=[];models=list(dict.fromkeys(args.models)); body_dir=out/'body25';body_dir.mkdir()
    packages={}
    for p in ['torch','transformers','mlx-vlm','rtmlib','onnxruntime','av','Pillow','numpy']:
        try:packages[p]=importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:packages[p]=None
    repo_info={}
    for name,repo in [('contactvision',args.contactvision_repo),('rempe',args.rempe_repo)]:
        if repo:
            try:rev=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
            except Exception:rev=None
            repo_info[name]={'path':str(repo.resolve()),'git_commit':rev}
    base.write(out/'experiment.json',{'source_video':meta['source_video'],'methods':models,'metadata':meta,'annotation_sha256':data['annotation_sha256'],'pose_cache_sha256':digest(args.pose_cache),'provenance':data['provenance'],'script_hashes':{Path(m.__file__).name:digest(m.__file__) for m in (base,ref,gen,gen.prior)},'experiment_script_sha256':digest(__file__),'packages':packages,'repos':repo_info,'clip_model':CLIP_ID,'clip_prompts':PROMPTS,'qwen_models':QWEN_IDS,'vlm_prompt':VLM_PROMPT,'scope':'Normal development only; no release used by pretrained methods; unknowns not imputed. RTMWholeBody->BODY25 is a domain adaptation, not native OpenPose. External labels are unverified third-party outputs.'})
    def record(m,shot,pred,diag,seconds,status):
        label=data['labels'][shot['info']['shot_id']];k=pred['keyframe'];pt=pred['ground_contact_point'];gt=label['keyframe'];gp=label['ground_contact_point'];sid=shot['info']['shot_id']
        row=dict(method=m,shot_id=sid,status=status,frame_id=None if k is None else k['source_frame_id'],frame_error=None if k is None or gt is None else abs(k['source_frame_id']-gt['source_frame_id']),time_error_s=None if k is None or gt is None else abs(k['source_timestamp']-gt['source_timestamp']),ground_error_px=None if pt is None or gp is None else float(np.linalg.norm(np.array(pt)-gp)),seconds=seconds)
        rows.append(row);details.append(dict(method=m,shot_id=sid,status=status,prediction=pred,diagnostics=diag));base.write(out/'predictions.json',details);base.write(out/'comparison.json',summary(rows,models));ref.csv_write(out/'per_shot.csv',rows);ref.csv_write(out/'comparison.csv',summary(rows,models));print(f'{m} {sid}: {status} frame={row["frame_id"]} error={row["frame_error"]}',flush=True)
    def blank():return {'keyframe':None,'ground_contact_point':None,'point_method':None}
    rtm=None
    for m in models:
        model=processor=config=None; blocked=None
        try:
            if m=='clip':
                import torch
                from transformers import CLIPModel,CLIPProcessor
                model=CLIPModel.from_pretrained(CLIP_ID).to(args.device).eval();processor=CLIPProcessor.from_pretrained(CLIP_ID)
            elif m in QWEN_IDS:
                from mlx_vlm import load,generate
                from mlx_vlm.prompt_utils import apply_chat_template
                from mlx_vlm.utils import load_config
                model,processor=load(QWEN_IDS[m]);config=load_config(QWEN_IDS[m])
            elif m=='contactvision':
                if not args.contactvision_repo or not (args.contactvision_repo/'checkpoints/best_model.pth').is_file():blocked='ContactVision repository/checkpoint missing; see setup guide.'
            elif m=='rempe':
                if not args.rempe_repo or not args.rempe_weights or not args.rempe_weights.is_file():blocked='Rempe repository/weight missing; see setup guide.'
                elif (meta['width'],meta['height'])!=(1920,1080):blocked='Rempe upstream real-data defaults assume 1920x1080.'
            elif m=='vit_lstm' and args.vit_input_dir and args.vit_weights:
                model=load_vit(args.vit_weights,args.device)
            elif m in ('vit_lstm','jes') and not args.external_labels:blocked='Native pretrained adapter unavailable; provide frame-aligned external results (see guide).'
            if m in ('contactvision','rempe') and not blocked and not args.body25_dir and rtm is None:
                from rtmlib import Wholebody
                rtm=Wholebody(to_openpose=False,mode='balanced',backend='onnxruntime',device='cpu')
        except Exception as e:blocked=f'Model setup failed: {type(e).__name__}: {e}'
        for shot in shots:
            name=shot_name(shot);pose=poses[shot['info']['shot_id']];start=perf_counter();diag={};i=None
            if blocked:record(m,shot,blank(),{'reason':blocked},0,'blocked');continue
            try:
                work=out/m/name;work.mkdir(parents=True,exist_ok=False)
                if m=='current_local':
                    old,_=gen.estimate(shot,pose,meta,cal);pred=old['soft_hard'];record(m,shot,pred,{},perf_counter()-start,'selected');continue
                if m=='clip':
                    import torch
                    ims=images_for(shot,meta);all_probs=[]
                    with torch.inference_mode():
                        for j in range(0,len(ims),args.clip_batch):
                            inp=processor(text=PROMPTS,images=ims[j:j+args.clip_batch],return_tensors='pt',padding=True).to(args.device)
                            all_probs.extend(model(**inp).logits_per_image.softmax(dim=-1).cpu().numpy().tolist())
                    i,candidates=clip_select(np.asarray(all_probs));diag={'probabilities':all_probs,'candidates':candidates,'crop':crop_bounds(shot,meta)}
                elif m in QWEN_IDS:
                    ims=images_for(shot,meta);n=len(ims);stride=max(1,math.ceil(n/24));coarse=sorted(set(range(0,n,stride))|{n-1})
                    def ask(indices,tag):
                        p=work/f'{tag}.jpg';sheet(ims,indices,p)
                        prompt=apply_chat_template(processor,config,VLM_PROMPT,num_images=1)
                        answer=generate(model,processor,prompt,[str(p)],max_tokens=100,temperature=0.0,verbose=False)
                        text=answer.text if hasattr(answer,'text') else str(answer)
                        ix,event=parse_vlm(text,indices);return ix,event,text
                    j,event,raw=ask(coarse,'coarse');diag={'coarse_indices':coarse,'coarse_id':j,'coarse_event':event,'coarse_raw':raw,'crop':crop_bounds(shot,meta)}
                    if j is not None:
                        fine=list(range(max(0,j-stride),min(n,j+stride+1)));i,event,raw=ask(fine,'fine');diag.update(fine_indices=fine,fine_event=event,fine_raw=raw)
                elif m in ('contactvision','rempe'):
                    folder=(args.body25_dir or body_dir)/name;manifest=folder/'manifest.json';array=folder/'body25.npy'
                    if args.body25_dir or array.exists():
                        provenance=base.read(manifest)
                        if provenance['source_frame_ids']!=frame_ids(shot) or provenance['sidecar_sha256']!=shot['sidecar_sha256'] or provenance['body25_sha256']!=digest(array):raise ValueError('BODY25 provenance mismatch')
                        body=np.load(array,allow_pickle=False)
                    else:
                        body=rtm_body25(shot,meta,rtm);folder.mkdir(parents=True,exist_ok=False);np.save(array,body);base.write(manifest,{'source_frame_ids':frame_ids(shot),'sidecar_sha256':shot['sidecar_sha256'],'body25_sha256':digest(array),'pose_source':'RTMLib Wholebody balanced, CPU ONNX, mapped COCO133 -> BODY25'})
                    n=len(shot['records'])
                    if body.shape!=(n,25,3) or not np.isfinite(body).all():raise ValueError('Invalid BODY25 data')
                    if m=='contactvision':
                        repo=args.contactvision_repo.resolve();op=work/'openpose';write_body_json(body,op);processed=work/'processed.npy';labels=work/'contacts.npy'
                        run_cmd([sys.executable,'-m','scripts.preprocess','--input_dir',op,'--output_path',processed],repo,work/'preprocess.log')
                        run_cmd([sys.executable,'-m','scripts.inference','--input_path',processed,'--output_path',labels],repo,work/'inference.log')
                        weight=repo/'checkpoints/best_model.pth'
                    else:
                        repo=args.rempe_repo.resolve();root=work/'input';op=root/name/'openpose_result';write_body_json(body,op);result=work/'result';result.mkdir()
                        weight=args.rempe_weights.resolve();run_cmd([sys.executable,'-c',LEGACY_REMPE,'contact_learning/test.py','--data',root,'--out',result,'--weights-path',weight,'--full-video','--save-contacts','--real-data','--cpu'],repo/'src',work/'inference.log')
                        labels=result/'contact_results'/name/'foot_contacts.npy'
                    a=np.load(labels,allow_pickle=False);state=contact_states(a,n)
                    # A visible predicted contact can establish grounded. No-contact
                    # requires all four relevant landmarks, otherwise mark unknown.
                    order=[19,22,21,24] if m=='contactvision' else [21,19,24,22]
                    quality=body[:,order,2]>=.3
                    grounded=np.any((a==1)&quality,axis=1)
                    airborne=np.all(quality,axis=1)&np.all(a==0,axis=1)
                    state=np.where(grounded,1,np.where(airborne,0,-1))
                    i,runs=contact_select(state);diag={'raw_contacts':a.tolist(),'contact_states':state.tolist(),'runs':runs,'weight_sha256':digest(weight),'body25_sha256':digest(array)}
                elif m=='vit_lstm' and model is not None:
                    i,diag=run_vit(model,args.vit_input_dir/name,shot,args.device,args.clip_batch);diag['weight_sha256']=digest(args.vit_weights)
                else:
                    path=args.external_labels/m/(name+'.json')
                    if not path.is_file():record(m,shot,blank(),{'reason':f'Missing {path}'},0,'blocked');continue
                    i,diag=external_labels(path,shot,m)
                pred=prediction(shot,pose,meta,i);record(m,shot,pred,diag,perf_counter()-start,'selected' if i is not None else 'unknown')
            except Exception as e:
                record(m,shot,blank(),{'error':f'{type(e).__name__}: {e}','traceback':traceback.format_exc()},perf_counter()-start,'error')
        del model,processor,config;gc.collect()
        if m=='clip':
            try:
                import torch
                if torch.backends.mps.is_available():torch.mps.empty_cache()
            except Exception:pass
        elif m in QWEN_IDS:
            try:
                import mlx.core as mx
                mx.clear_cache()
            except Exception:pass
    print('Finished. Inspect status and coverage, not only conditional MAE:',out,flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['--self-test']:
        self_check();print('Synthetic logic tests passed.')
    else:main()
