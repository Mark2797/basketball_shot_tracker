"""Final development-only Phase 4 / Phase 5 ablation.
Place beside test_phase4_simplified.py. No production edits, no held-out access.
Reuses original tracking/action caches and validated baseline Phase 5 artifacts;
recomputes Phase 5A/B for fixed_moderate and hoop_moderate, once per session.
"""
from __future__ import annotations
import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

import test_phase4_simplified as bench

ROOT = Path(__file__).resolve().parents[3]
DEV = ('session_01', 'session_01-2', 'session_02', 'session_02-2')
METHODS = {'baseline': (False, True), 'fixed_moderate': (True,),
           'hoop_moderate': (False, True)}
SPECS = {s.name:s for s in bench.SPECS if s.name in METHODS}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def guard(sessions):
    require(bool(sessions) and len(set(sessions)) == len(sessions)
            and set(sessions) <= set(DEV), 'Holdout or unknown session blocked')


def contained(root, path):
    root, path = root.resolve(), path.resolve()
    require(path.is_relative_to(root), f'Path escapes allowed root: {path}')
    return path


def load_manual(path, tracked, gt):
    """Use source IDs/times, never clip-local IDs from older extractions."""
    if not path.is_file():
        return {}, 'missing'
    d = bench.load(path)
    require(d['metadata'] == tracked['metadata'], 'Manual metadata mismatch')
    result = {}
    for a in d['annotations']:
        if a.get('status') != 'selected':
            continue
        for name in ('release', 'keyframe'):
            r = a.get(name)
            if r is None:
                continue
            i = r['source_frame_id']
            require(type(i) is int and 0 <= i < len(tracked['frames']), 'Invalid manual source ID')
            f = tracked['frames'][i]
            require(f['frame_id'] == i and abs(f['timestamp'] - r['source_timestamp']) <= 2e-6,
                    'Manual timestamp mismatch')
        r = a.get('release') or a.get('keyframe')
        require(r is not None, 'Selected manual annotation without timestamp')
        t = r['source_timestamp']
        # The earlier logs are rounded to seconds. Match the manual release
        # to a unique ground-truth interval, allowing 0.5 seconds at boundaries.
        matches = [j+1 for j,(start,end) in enumerate(gt) if start-.5 <= t <= end+.5]
        require(len(matches)==1 and matches[0] not in result,
                'Ambiguous manual annotation / log association')
        point = a.get('ground_contact_point')
        require(point is None or (len(point)==2 and all(math.isfinite(v) for v in point)),
                'Invalid manual ground point')
        result[matches[0]] = a
    return result, 'metadata and source IDs/timestamps verified; original clip-local provenance not reused'


def summarize(manifest, gt, manual):
    shots = manifest['shots']
    cs = [dict(s, event_id=s['shot_id']) for s in shots]
    strict = bench.matching(cs,gt,0.)
    tolerant = bench.matching(cs,gt,.5)
    release_cs = [dict(c,peak_time=c['release']['source_timestamp']) for c in cs]
    release = bench.matching(release_cs,gt,.5)
    rows = []
    paired = {p['annotation_id']:p['candidate_id'] for p in tolerant['pairs']}
    by_id = {s['shot_id']:s for s in shots}
    for annotation_id,a in sorted(manual.items()):
        sid=paired.get(annotation_id)
        s=by_id.get(sid)
        row=dict(annotation_id=annotation_id,shot_id=sid,original_shot_id=s.get('original_shot_id') if s else None,
                 candidate_id=s['candidate_id'] if s else None,matched=s is not None,
                 localization_status=s['localization_status'] if s else None)
        for name in ('release','keyframe'):
            r=a.get(name)
            if r is None or s is None:
                row[name+'_error_frames']=None; row[name+'_error_ms']=None; row[name+'_in_clip']=None
            else:
                row[name+'_error_frames']=abs(s[name]['source_frame_id']-r['source_frame_id'])
                row[name+'_error_ms']=1000*abs(s[name]['source_timestamp']-r['source_timestamp'])
                row[name+'_in_clip']=s['first_source_frame_id']<=r['source_frame_id']<=s['last_source_frame_id']
        p,q=a.get('ground_contact_point'),s.get('ground_contact_point') if s else None
        row['ground_error_px']=math.dist(p,q) if p is not None and q is not None else None
        rows.append(row)
    summary=dict(candidates=len(shots),ground_truth=len(gt),full_coverage=sum(any(c['clip_start_time']<=a and c['clip_end_time']>=b for c in cs) for a,b in gt),
                 distinct_full_coverage=bench.matching(cs,gt,0,True)['tp'],manual_labels=len(manual),manual_matched=sum(r['matched'] for r in rows),
                 localized=manifest['summary']['localized'],uncertain=manifest['summary']['uncertain'],unavailable=manifest['summary']['unavailable'],
                 suppressed=manifest['deduplication']['suppressed_count'],clip_seconds=sum(s['clip_end_time']-s['clip_start_time'] for s in shots))
    for prefix,match in [('strict',strict),('tolerant',tolerant),('release_tolerant',release)]:
        summary.update({prefix+'_'+k:v for k,v in match.items() if k!='pairs'})
    for name in ('release_error_frames','release_error_ms','keyframe_error_frames','keyframe_error_ms','ground_error_px'):
        values=[r[name] for r in rows if r[name] is not None]
        summary[name+'_count']=len(values)
        summary[name+'_mean']=sum(values)/len(values) if values else None
        summary[name+'_max']=max(values) if values else None
    return summary,rows


def aggregate(rows, errors):
    result=[]
    for method, flags in METHODS.items():
        for flag in flags:
            selected=[r for r in rows if r['method']==method and r['nms']==flag]
            if not selected: continue
            es=[r for r in errors if r['method']==method and r['nms']==flag]
            d=dict(method=method,nms=flag,sessions=len(selected))
            for k in ('ground_truth','candidates','full_coverage','distinct_full_coverage','manual_labels','manual_matched','localized','uncertain','unavailable','suppressed','clip_seconds','phase4_seconds','export_seconds'):
                d[k]=sum(r[k] for r in selected)
            for k in ('extraction_seconds','keyframe_seconds'):
                values=[r[k] for r in selected]
                d[k]=sum(values) if all(v is not None for v in values) else None
            d['baseline_cache_reused_sessions']=sum(r['baseline_cache_reused'] for r in selected)
            for prefix in ('strict','tolerant','release_tolerant'):
                tp,fp,fn=(sum(r[prefix+'_'+k] for r in selected) for k in ('tp','fp','fn'))
                d.update({prefix+'_tp':tp,prefix+'_fp':fp,prefix+'_fn':fn,prefix+'_precision':tp/(tp+fp) if tp+fp else None,
                          prefix+'_recall':tp/(tp+fn) if tp+fn else None,prefix+'_f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None})
            for k in ('release_error_frames','release_error_ms','keyframe_error_frames','keyframe_error_ms','ground_error_px'):
                vals=[r[k] for r in es if r[k] is not None]
                d[k+'_count']=len(vals);d[k+'_mean']=sum(vals)/len(vals) if vals else None;d[k+'_max']=max(vals) if vals else None
            result.append(d)
    return result


def candidate_payload(sd, tracked, action, method):
    spec=SPECS[method]
    obs=bench.observations(sd,tracked,action)
    replay=bench.replay(sd,obs,spec)
    # Use the real production detector with exactly the benchmark threshold.
    # Its distance units remain diagonal-normalized; the radius is adaptive.
    detector=sd.ShotDetector(shooting_threshold=spec.action_threshold,
        geometry_distance_threshold=replay['effective_diagonal_threshold'],
        geometry_max_gap_seconds=spec.gap,association_margin=spec.association,
        max_action_gap_seconds=spec.action_gap)
    result=detector.process_detections(tracked,action)
    require(bench.signature(result['candidates'])==bench.signature(replay['candidates']),
            'Production detector / simplified replay disagreement')
    result['experiment_configuration']=dict(method=method,normalization_requested=spec.normalization,
        normalization_used=replay['normalization_used'],hoop_scale_px=replay['hoop_scale_px'],
        effective_diagonal_threshold=replay['effective_diagonal_threshold'])
    return result


def run(args):
    sessions=tuple(args.sessions or DEV)
    guard(sessions)  # before imports or file reads
    root=args.project_root.resolve();sys.path.insert(0,str(root))
    from stage1_pipeline import shot_detector as sd
    from stage1_pipeline import shot_extractor as ex
    from stage1_pipeline import shot_frame_estimator as kf
    from stage1_pipeline import stage1_exporter as exp
    from stage1_pipeline import shot_deduplicator as nms
    from stage1_pipeline.video_processor import VideoProcessor
    source=(root/args.source_root).resolve();raw=(root/'data/raw').resolve();ann=(root/'data/annotations').resolve()
    models=(args.model_dir or root/'tracker_pipeline/models').resolve()
    dest=(args.output_dir or root/'outputs_phase4_ablation'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve()
    require(not dest.exists() and all(not dest.is_relative_to(p) and not p.is_relative_to(dest) for p in (source,raw,ann,models)), 'Choose a new, separate output directory')
    reference=(args.benchmark_dir or root/'stage1/test/test_phase4/outputs/phase4_simplified/20261205_134455_770318').resolve()
    expected=bench.load(reference/'experiment.json')
    require(set(expected['sessions'])==set(DEV), 'Benchmark must contain exactly the four development sessions')
    expected_ids={r['session']:r for r in expected['identities']}
    require(set(expected_ids)==set(DEV), 'Benchmark identity list mismatch')
    from dataclasses import asdict
    expected_specs={r['name']:r for r in expected['configs']}
    require(all(expected_specs.get(name)==asdict(spec) for name,spec in SPECS.items()),'Benchmark configuration mismatch')
    report_dir=dest/'reports';report_dir.mkdir(parents=True,exist_ok=False)
    pose_path=models/'yolo11m-pose.pt';pose_hash=bench.digest(pose_path)
    modules={Path(m.__file__).name:bench.digest(Path(m.__file__)) for m in (sd,ex,kf,exp,nms)}
    require(expected['detector_sha256']==modules['shot_detector.py'] and expected['script_sha256']==bench.digest(Path(bench.__file__)), 'Benchmark code version mismatch')
    report=dict(benchmark_experiment_sha256=bench.digest(reference/'experiment.json'),status='running',sessions=list(sessions),methods={k:list(v) for k,v in METHODS.items()},
        module_sha256=modules,pose_model_sha256=pose_hash,script_sha256=bench.digest(Path(__file__)),
        benchmark_script_sha256=bench.digest(Path(bench.__file__)),device_requested=args.device,identities=[],runs=[])
    rows=[];errors=[];manifests=[]
    def save_progress():
        exp.atomic_json(report_dir/'experiment.json',report)
        if rows: bench.csv_out(report_dir/'comparison.csv',rows);bench.csv_out(report_dir/'aggregate.csv',aggregate(rows,errors))
        if errors: bench.csv_out(report_dir/'keyframe_errors.csv',errors)
        exp.atomic_json(report_dir/'manifests.json',manifests)
    save_progress()
    estimator=kf.ShotFrameEstimator(model_dir=models,device=args.device)
    try:
        for session in sessions:
            guard((session,))
            src=contained(source,source/session);mid=contained(src,src/'stage1_intermediate')
            previous=exp.validate_stage1_output(contained(src,src/'stage1_output'))
            old_run=bench.load(contained(mid,mid/'run.json'))
            tracked,action,old=(bench.load(contained(mid,mid/(name+'.json'))) for name in ('tracked_detections','action_timeline','shot_candidates'))
            md=tracked['metadata'];require(md['source_video']==session+'.mp4' and md==action['metadata']==old['metadata']==previous['metadata']==old_run['metadata'], 'Source metadata mismatch')
            video_path=contained(raw,raw/(session+'.mp4'));source_hash=bench.digest(video_path)
            require(old_run['status']=='completed' and source_hash==previous['source_sha256']==old_run['source_sha256'], 'Source hash/run mismatch')
            video=VideoProcessor(video_path);require(video.get_metadata()==md,'Decoded video metadata mismatch')
            label_path=contained(ann,ann/(session+'.mp4_log.xlsx'));gt=bench.gt_read(label_path,md['duration_seconds'])
            manual_path=contained(ann,ann/(session+'.mp4_keyframes.json'));manual,manual_status=load_manual(manual_path,tracked,gt)
            report['identities'].append(dict(session=session,metadata=md,source_sha256=source_hash,source_hash_verified=True,
                inputs={name:bench.digest(mid/(name+'.json')) for name in ('tracked_detections','action_timeline','shot_candidates')},
                annotation_sha256=bench.digest(label_path),manual_annotation_sha256=bench.digest(manual_path) if manual_path.is_file() else None,manual_status=manual_status,ground_truth=len(gt)))
            identity=report['identities'][-1]
            reference_id=expected_ids[session]
            require(all(identity[k]==reference_id[k] for k in ('metadata','source_sha256','inputs','annotation_sha256','manual_annotation_sha256')),'Inputs or labels changed since simplified benchmark: '+session)
            for method,flags in METHODS.items():
                print(f'[{session}] {method}',flush=True)
                work=dest/session/method;work.mkdir(parents=True,exist_ok=False)
                t=perf_counter();candidates=candidate_payload(sd,tracked,action,method);phase4_seconds=perf_counter()-t
                if method=='baseline':
                    require(bench.signature(candidates['candidates'])==bench.signature(old['candidates']), 'Baseline candidate mismatch')
                expected_candidates=bench.load(reference/'normal_candidates'/session/(method+'.json'))
                require(bench.signature(candidates['candidates'])==bench.signature(expected_candidates['candidates']), 'Latest benchmark candidate mismatch: '+session+'/'+method)
                exp.atomic_json(work/'shot_candidates.json',candidates)
                diagnostic=report_dir/'diagnostics'/session/method
                diagnostic.mkdir(parents=True,exist_ok=False)
                exp.atomic_json(diagnostic/'shot_candidates.json',candidates)
                cache_ok=False
                if method=='baseline' and not args.recompute_baseline:
                    old_modules=old_run.get('module_sha256',{})
                    cache_ok=all(old_modules.get(name)==modules[name] for name in ('shot_extractor.py','shot_frame_estimator.py')) and old_run.get('model_sha256',{}).get('yolo11m-pose.pt')==pose_hash
                    if cache_ok:
                        # Checks exact original extraction/sidecar provenance and estimator configuration.
                        extraction=contained(mid,mid/'extraction');keyframes=contained(mid,mid/'keyframes')
                        _,_,provenance=kf.load_session(extraction,tracked,candidates,action)
                        summary=bench.load(keyframes/'keyframe_summary.json')
                        require(summary['provenance']==provenance and summary['configuration']['pose_model_sha256']==pose_hash,'Baseline cache provenance mismatch')
                if cache_ok:
                    extract_seconds=old_run.get('stages',{}).get('shot_extraction',{}).get('elapsed_seconds')
                    key_seconds=old_run.get('stages',{}).get('keyframe_estimation',{}).get('elapsed_seconds')
                    print('  reusing validated baseline extraction/keyframes',flush=True)
                else:
                    extraction=work/'extraction';keyframes=work/'keyframes'
                    t=perf_counter();ex.ShotExtractor().process_video(video_path,tracked,candidates,extraction);extract_seconds=perf_counter()-t
                    print(f'  extraction complete: {extract_seconds:.2f}s; estimating keyframes',flush=True)
                    t=perf_counter();estimator.process_session(extraction,tracked,candidates,action,keyframes);key_seconds=perf_counter()-t
                exp.atomic_json(diagnostic/'keyframe_summary.json',bench.load(keyframes/'keyframe_summary.json'))
                require(bench.digest(video_path)==source_hash,'Raw source changed during experiment')
                report['runs'].append(dict(session=session,method=method,candidates=len(candidates['candidates']),phase4_seconds=phase4_seconds,
                    extraction_seconds=extract_seconds,keyframe_seconds=key_seconds,baseline_cache_reused=cache_ok,
                    timing_note='historical extraction/keyframe timings' if cache_ok else 'measured this run',configuration=candidates['experiment_configuration']))
                for flag in flags:
                    output=work/('nms_on' if flag else 'nms_off')/'stage1_output'
                    t=perf_counter();m=exp.Stage1Exporter().export_session(video,tracked,candidates,action,extraction,keyframes,output,
                        source_sha256=source_hash,reference_frame_id=previous['reference_frame']['source_frame_id'],deduplicate=flag)
                    elapsed=perf_counter()-t
                    exp.validate_stage1_output(output)
                    metrics,err=summarize(m,gt,manual)
                    row=dict(session=session,method=method,nms=flag,phase4_seconds=phase4_seconds,extraction_seconds=extract_seconds,keyframe_seconds=key_seconds,
                             baseline_cache_reused=cache_ok,export_seconds=elapsed,**metrics)
                    rows.append(row);errors.extend(dict(session=session,method=method,nms=flag,**e) for e in err)
                    # Report only compact JSON; the images and clips stay on the Mac.
                    manifests.append(dict(session=session,method=method,nms=flag,manifest=m))
                    print(f"  NMS {'on' if flag else 'off'}: {metrics['tolerant_tp']} TP, {metrics['tolerant_fp']} FP, {metrics['tolerant_fn']} FN; {metrics['full_coverage']}/{len(gt)} coverage",flush=True)
                    save_progress()
        report['status']='completed';save_progress()
    except (Exception,KeyboardInterrupt) as exc:
        report.update(status='failed',error=f'{type(exc).__name__}: {exc}');save_progress();raise
    print(f'Reports: {report_dir}',flush=True)


def self_test():
    guard(DEV)
    for s in ('session_03','session_03-2','../session_01'):
        try: guard((s,))
        except ValueError: pass
        else: raise AssertionError('Holdout bypass')
    def shot(sid,t,release,key):
        return dict(shot_id=sid,original_shot_id=sid,candidate_id=sid,peak_time=t,clip_start_time=0.,clip_end_time=4.,first_source_frame_id=0,last_source_frame_id=119,
                    release=dict(source_timestamp=release,source_frame_id=round(30*release)),keyframe=dict(source_timestamp=key,source_frame_id=round(30*key)),
                    ground_contact_point=[3.,4.],localization_status='estimated')
    m=dict(shots=[shot(1,2.,1.,.9),shot(2,2.2,1.,.9)],summary=dict(localized=2,uncertain=0,unavailable=0),deduplication=dict(suppressed_count=0))
    manual={1:dict(release=dict(source_timestamp=1.,source_frame_id=30),keyframe=dict(source_timestamp=.8,source_frame_id=24),ground_contact_point=[0.,0.])}
    r,e=summarize(m,[(.5,3.)],manual)
    assert (r['tolerant_tp'],r['tolerant_fp'],r['tolerant_fn'])==(1,1,0)
    assert r['manual_matched']==1 and r['ground_error_px_mean']==5 and r['keyframe_error_frames_mean']==3
    r0,e0=summarize(dict(shots=[],summary=dict(localized=0,uncertain=0,unavailable=0),deduplication=dict(suppressed_count=0)),[(.5,3.)],manual)
    assert r0['manual_matched']==0 and r0['tolerant_fn']==1 and r0['ground_error_px_mean'] is None
    a=aggregate([dict(r,method='baseline',nms=False,phase4_seconds=0.,export_seconds=0.,extraction_seconds=0.,keyframe_seconds=0.,baseline_cache_reused=False)],[dict(e[0],method='baseline',nms=False)])
    assert a[0]['ground_error_px_mean']==5 and a[0]['tolerant_tp']==1
    print('Self-tests passed: holdout guard, one-to-one matching, manual error metrics, missed shots and aggregate.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root',type=Path,default=ROOT);p.add_argument('--source-root',type=Path,default=Path('outputs'))
    p.add_argument('--benchmark-dir',type=Path,help='Completed four-session simplified experiment directory');p.add_argument('--output-dir',type=Path);p.add_argument('--model-dir',type=Path);p.add_argument('--device',default='mps')
    p.add_argument('--sessions',nargs='+',choices=DEV);p.add_argument('--recompute-baseline',action='store_true');p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if args.self_test: self_test()
    else: run(args)

if __name__=='__main__':main()
