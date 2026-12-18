"""Phase 5D: portable Stage 1 pipeline and self-contained Stage 2 handoff.

Run with python -m <package>.stage1_exporter --input VIDEO --output NEW_DIR.
No development tests, labels, or caches are imported by this module.
"""
import argparse
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile
from time import perf_counter

from .shot_extractor import load_json, save_json, TIMESTAMP_TOLERANCE
from .shot_frame_estimator import DEFAULT_MODEL_DIR, load_session, frame_ref
from .shot_deduplicator import deduplicate_shots

SCHEMA_VERSION = '1.0'
INTERMEDIATE_DIRNAME = 'stage1_intermediate'
OUTPUT_DIRNAME = 'stage1_output'
MODEL_FILES = ('yolo11m.pt', 'basketball_yolov8.pt', 'yolo11m-pose.pt')
MODULE_FILES = ('video_processor.py', 'object_detector.py', 'object_tracker.py',
                'action_recognizer.py', 'shot_detector.py', 'shot_extractor.py',
                'shot_frame_estimator.py', 'shot_deduplicator.py', 'stage1_exporter.py')


def sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def resolve_asset(root, relative):
    root = Path(root).resolve()
    p = Path(relative)
    if p.is_absolute() or '..' in p.parts or not p.parts:
        raise ValueError(f'Expected a contained relative path: {relative}')
    resolved = (root / p).resolve()
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError(f'Missing or external artifact: {relative}')
    return resolved


def atomic_json(path, payload):
    path = Path(path)
    with tempfile.TemporaryDirectory(prefix='.json-', dir=path.parent) as tmp:
        temp = Path(tmp) / 'record.json'
        save_json(temp, payload)
        temp.replace(path)


def validate_image(path, meta):
    import cv2
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.shape != (meta['height'], meta['width'], 3):
        raise ValueError(f'Invalid image dimensions or PNG: {path}')


def reference_frame(video, tracked, frame_id, path):
    import cv2
    if type(frame_id) is not int or not 0 <= frame_id < len(tracked['frames']):
        raise ValueError('Reference source frame ID is outside the video')
    expected = tracked['frames'][frame_id]
    with closing(video.frames()) as frames:
        for f in frames:
            if f['frame_id'] == frame_id:
                if (expected['frame_id'] != frame_id or
                        abs(expected['timestamp'] - f['timestamp']) > TIMESTAMP_TOLERANCE):
                    raise ValueError('Reference timestamp differs from tracking timeline')
                if not cv2.imwrite(str(path), f['image']):
                    raise OSError(f'Cannot write reference PNG: {path}')
                validate_image(path, tracked['metadata'])
                return dict(path='reference_frame.png', source_frame_id=frame_id,
                            source_timestamp=f['timestamp'])
    raise ValueError('Reference frame was not decoded')


def copy_asset(src_root, src_relative, dst_root, dst_relative):
    src = resolve_asset(src_root, src_relative)
    dst = dst_root / dst_relative
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return dst


def validate_stage1_output(root):
    """Validate a Stage 1 handoff without original video, models, or intermediates.

    Checks file inventory, hashes, frame identities, metadata and image sizes.
    Does not rerun inference or independently decode the copied MP4 files.
    """
    root = Path(root).resolve()
    manifest = load_json(root / 'stage1_manifest.json')
    if manifest['schema_version'] != SCHEMA_VERSION:
        raise ValueError('Unsupported manifest schema')
    meta = manifest['metadata']
    paths = set()
    def asset(rel):
        p = resolve_asset(root, rel)
        if rel in paths:
            raise ValueError(f'Duplicate manifest artifact: {rel}')
        paths.add(rel)
        return p
    ref = manifest['reference_frame']
    validate_image(asset(ref['path']), meta)
    if (type(ref['source_frame_id']) is not int or ref['source_frame_id'] < 0 or
            not math.isfinite(ref['source_timestamp']) or ref['source_timestamp'] < 0):
        raise ValueError('Invalid reference frame identity')
    ids, cids = set(), set()
    localized = 0
    for s in manifest['shots']:
        sid, cid = s['shot_id'], s['candidate_id']
        if type(sid) is not int or sid < 1 or sid in ids or cid in cids:
            raise ValueError('Duplicate or invalid shot identity')
        ids.add(sid); cids.add(cid)
        clip = asset(s['clip_path'])
        if clip.stat().st_size == 0:
            raise ValueError('Empty clip')
        side = load_json(asset(s['frames_path']))
        key = load_json(asset(s['keyframes_path']))
        records = side['frames']
        if (side['shot_id'] != sid or key['shot_id'] != sid or key['candidate_id'] != cid
                or not records or len(records) != s['clip_frame_count']):
            raise ValueError(f'Invalid shot metadata: {sid}')
        if (records[0]['source_frame_id'] != s['first_source_frame_id'] or
                records[-1]['source_frame_id'] != s['last_source_frame_id']):
            raise ValueError(f'Source frame bounds mismatch: {sid}')
        for i, r in enumerate(records):
            if (r['clip_frame_id'] != i or r['source_frame_id'] != s['first_source_frame_id'] + i or
                    not math.isfinite(r['source_timestamp']) or not math.isfinite(r['clip_timestamp']) or
                    abs(r['clip_timestamp'] - (r['source_timestamp']-records[0]['source_timestamp'])) > TIMESTAMP_TOLERANCE or
                    (i and r['source_timestamp'] <= records[i-1]['source_timestamp'])):
                raise ValueError(f'Invalid sidecar timing: {sid}, frame {i}')
        for event, path_key in [('release','release_frame_path'), ('keyframe','shot_frame_path')]:
            r = s[event]
            i = r['clip_frame_id']
            if (not 0 <= i < len(records) or frame_ref(records[i]) != r or key[event] != r
                    or key[path_key] != s[path_key]):
                raise ValueError(f'Inconsistent keyframe: {sid}, {event}')
            validate_image(asset(s[path_key]), meta)
        if 'original_shot_id' in s and key.get('original_shot_id') != s['original_shot_id']:
            raise ValueError(f'Original shot identity mismatch: {sid}')
        for k in ('keyframes_path','ground_contact_point','release_reliability','keyframe_reliability',
                  'localization_status','release_method','keyframe_method','point_method'):
            if key[k] != s[k]:
                raise ValueError(f'Keyframe metadata mismatch: {sid}, {k}')
        point = s['ground_contact_point']
        if point is not None:
            if len(point) != 2 or not all(math.isfinite(v) for v in point):
                raise ValueError(f'Invalid ground point: {sid}')
            localized += 1
    if ids != set(range(1, len(ids)+1)):
        raise ValueError('Shot IDs must be consecutive')
    if manifest['summary']['shots'] != len(ids) or manifest['summary']['localized'] != localized:
        raise ValueError('Manifest counts disagree')
    if 'deduplication' in manifest:
        d = manifest['deduplication']
        retained, suppressed = d['retained'], d['suppressed']
        expected = [dict(original_shot_id=s['original_shot_id'], candidate_id=s['candidate_id'], shot_id=s['shot_id']) for s in manifest['shots']]
        if retained != expected or d['retained_count'] != len(retained) or d['suppressed_count'] != len(suppressed) or d['original_count'] != len(retained)+len(suppressed):
            raise ValueError('Deduplication counts or retained mapping disagree')
        old_ids = {r['original_shot_id']:r for r in retained}
        removed_ids = {r['shot_id'] for r in suppressed}
        all_candidates = [r['candidate_id'] for r in retained+suppressed]
        if len(old_ids)!=len(retained) or len(removed_ids)!=len(suppressed) or removed_ids & set(old_ids) or len(set(all_candidates))!=len(all_candidates):
            raise ValueError('Invalid deduplication identity partition')
        for r in suppressed:
            keeper = old_ids.get(r['kept_shot_id'])
            if keeper is None or keeper['shot_id'] != r['kept_exported_shot_id'] or keeper['candidate_id'] != r['kept_candidate_id']:
                raise ValueError('Invalid suppression keeper mapping')
        if not d['enabled'] and suppressed:
            raise ValueError('Disabled NMS has suppressions')
    hashes = manifest['artifact_sha256']
    if set(hashes) != paths:
        raise ValueError('Manifest hash inventory differs from assets')
    for p, digest in hashes.items():
        if sha256(resolve_asset(root,p)) != digest:
            raise ValueError(f'Artifact hash mismatch: {p}')
    return manifest


# Backward-compatible name for callers of the earlier exporter.
validate_stage2 = validate_stage1_output


class Stage1Exporter:
    """Apply Phase 5C NMS and export a self-contained, relocatable directory."""
    def export_session(self, video, tracked, shot_candidates, action_timeline,
                       extraction_dir, keyframes_dir, output_dir, *,
                       source_sha256, reference_frame_id=0, deduplicate=True):
        output_dir = Path(output_dir).resolve()
        extraction_dir = Path(extraction_dir).resolve()
        keyframes_dir = Path(keyframes_dir).resolve()
        if output_dir.exists():
            raise FileExistsError(output_dir)
        meta, shots, provenance = load_session(extraction_dir, tracked, shot_candidates, action_timeline)
        if video.get_metadata() != meta:
            raise ValueError('Source metadata mismatch')
        summary = load_json(keyframes_dir/'keyframe_summary.json')
        if summary['metadata'] != meta or summary['provenance'] != provenance:
            raise ValueError('Keyframe summary does not belong to these extracted clips')
        results = {r['shot_id']: r for r in summary['shots']}
        if len(results) != len(summary['shots']) or set(results) != {s['info']['shot_id'] for s in shots}:
            raise ValueError('Missing or duplicate keyframe results')
        # Validate all original results, including candidates that NMS will suppress.
        nms_rows = []
        for shot in shots:
            info = shot['info']; sid = info['shot_id']; result = results[sid]
            if result['candidate_id'] != info['candidate_id']:
                raise ValueError(f'Candidate mismatch: {sid}')
            if load_json(resolve_asset(keyframes_dir,result['keyframes_path'])) != result:
                raise ValueError(f'Individual keyframe record differs: {sid}')
            for event in ('release','keyframe'):
                idx = result[event]['clip_frame_id']
                if not 0 <= idx < len(shot['records']) or frame_ref(shot['records'][idx]) != result[event]:
                    raise ValueError(f'Invalid {event} frame identity: {sid}')
            nms_rows.append(dict(info, **{k:result[k] for k in (
                'release','keyframe','ground_contact_point','release_method','keyframe_method',
                'release_reliability','keyframe_reliability','raw_release_fit','raw_takeoff_fit')}))
        selected, nms_report = deduplicate_shots(nms_rows, enabled=deduplicate)
        by_id = {s['info']['shot_id']:s for s in shots}
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.stage1-output-', dir=output_dir.parent) as tmp:
            root = Path(tmp)/'result'
            (root/'shots').mkdir(parents=True)
            ref = reference_frame(video, tracked, reference_frame_id, root/'reference_frame.png')
            exported = []
            assets = ['reference_frame.png']
            for final_id, original_id in enumerate(selected, 1):
                shot = by_id[original_id]
                info = shot['info']; result = results[original_id]
                folder = f'shots/shot_{final_id:03d}'
                row = dict(info, shot_id=final_id, original_shot_id=original_id)
                for k, name, srcroot, record in [
                        ('clip_path','clip.mp4',extraction_dir,info),
                        ('frames_path','frames.json',extraction_dir,info),
                        ('release_frame_path','release_frame.png',keyframes_dir,result),
                        ('shot_frame_path','shot_frame.png',keyframes_dir,result)]:
                    rel = f'{folder}/{name}'
                    copy_asset(srcroot, record[k], root, rel)
                    # Preserve exact sidecar bytes when IDs did not change (manual label provenance).
                    if k == 'frames_path' and final_id != original_id:
                        side = load_json(root/rel)
                        side['shot_id'] = final_id
                        save_json(root/rel, side)
                    row[k] = rel; assets.append(rel)
                # Rebase paths in the individual keyframe JSON as well.
                key = dict(result, shot_id=final_id, original_shot_id=original_id)
                for k in ('release_frame_path','shot_frame_path'):
                    key[k] = row[k]
                key['keyframes_path'] = f'{folder}/keyframes.json'
                save_json(root/key['keyframes_path'], key)
                assets.append(key['keyframes_path'])
                for k in ('release','keyframe','keyframes_path','ground_contact_point','release_method',
                          'keyframe_method','point_method','release_reliability','keyframe_reliability','localization_status'):
                    row[k] = key[k]
                row['shot_detection_verification'] = shot['candidate'].get('verification')
                exported.append(row)
            manifest = dict(schema_version=SCHEMA_VERSION, metadata=meta,
                            source_sha256=source_sha256, reference_frame=ref,
                            coordinate_system=dict(origin='top_left', x='right', y='down', units='pixels',
                                                   width=meta['width'], height=meta['height']),
                            path_base='directory containing stage1_manifest.json',
                            configuration=dict(shot_detection=shot_candidates.get('configuration', {}),
                                               extraction=load_json(extraction_dir/'extraction_summary.json')['configuration'],
                                               keyframes=summary['configuration'],
                                               deduplication={k:v for k,v in nms_report.items() if k not in ('retained','suppressed')}),
                            deduplication=nms_report,
                            summary=dict(shots=len(exported), localized=sum(s['ground_contact_point'] is not None for s in exported),
                                         uncertain=sum(s['localization_status']=='uncertain' for s in exported),
                                         unavailable=sum(s['localization_status']=='unavailable' for s in exported)),
                            shots=exported, artifact_sha256={p:sha256(root/p) for p in assets})
            save_json(root/'stage1_manifest.json', manifest)
            validate_stage1_output(root)
            if output_dir.exists():
                raise FileExistsError(output_dir)
            root.rename(output_dir)
        return manifest


def run_pipeline(input_path, output_dir, *, model_dir=None, device=None, reference_frame_id=0, deduplicate=True):
    """Execute the frozen Stage 1 algorithms on one complete source video."""
    from .video_processor import VideoProcessor
    from .object_detector import ObjectDetector
    from .object_tracker import ObjectTracker
    from .action_recognizer import ActionRecognizer
    from .shot_detector import ShotDetector
    from .shot_extractor import ShotExtractor
    from .shot_frame_estimator import ShotFrameEstimator
    src = Path(input_path).expanduser().resolve()
    out = Path(output_dir).expanduser().resolve()
    models = (Path(model_dir).expanduser().resolve() if model_dir is not None else
              DEFAULT_MODEL_DIR)
    if not src.is_file():
        raise FileNotFoundError(src)
    if out.exists():
        raise FileExistsError(f'Choose a new output directory: {out}')
    for name in MODEL_FILES:
        if not (models/name).is_file():
            raise FileNotFoundError(models/name)
    if type(reference_frame_id) is not int or reference_frame_id < 0:
        raise ValueError('Reference frame ID must be a nonnegative integer')
    video = VideoProcessor(src)
    meta = video.get_metadata()
    # Hash the original before inference; recheck before final publication.
    source_digest = sha256(src)
    out.mkdir(parents=True, exist_ok=False)
    mid = out/INTERMEDIATE_DIRNAME; mid.mkdir()
    status_path = mid/'run.json'
    report = dict(schema_version=SCHEMA_VERSION, status='running', metadata=meta,
                  source_sha256=source_digest, requested_device=device,
                  reference_frame_id=reference_frame_id, model_sha256={}, module_sha256={}, stages={})
    started = perf_counter()
    current = 'initialization'
    atomic_json(status_path, report)
    def step(name, fn):
        nonlocal current
        current = name
        print(f'[Stage 1] {name}', flush=True)
        t = perf_counter()
        value = fn()
        report['stages'][name] = dict(status='completed', elapsed_seconds=perf_counter()-t)
        atomic_json(status_path, report)
        return value
    def cache(name, fn, filename):
        def work():
            value = fn(); atomic_json(mid/filename,value); return value
        return step(name, work)
    try:
        report['model_sha256'] = {n:sha256(models/n) for n in MODEL_FILES}
        report['module_sha256'] = {n:sha256(Path(__file__).resolve().parent/n) for n in MODULE_FILES}
        detector = ObjectDetector(models, device=device)
        raw = cache('object_detection', lambda: detector.process_video(video, progress_every=100), 'raw_detections.json')
        report['resolved_device'] = detector.device
        del detector
        tracked = cache('object_tracking', lambda: ObjectTracker().process_detections(raw), 'tracked_detections.json')
        del raw
        if reference_frame_id >= len(tracked['frames']):
            raise ValueError('Reference frame ID exceeds decoded frame count')
        recognizer = ActionRecognizer(device=report['resolved_device'], batch_size=1)
        actions = cache('action_recognition', lambda: recognizer.process_video(video, tracked), 'action_timeline.json')
        del recognizer
        candidates = cache('shot_detection', lambda: ShotDetector().process_detections(tracked, actions), 'shot_candidates.json')
        step('shot_extraction', lambda: ShotExtractor().process_video(src, tracked, candidates, mid/'extraction'))
        estimator = ShotFrameEstimator(model_dir=models, device=report['resolved_device'])
        step('keyframe_estimation', lambda: estimator.process_session(mid/'extraction', tracked, candidates, actions, mid/'keyframes'))
        del estimator
        def export():
            if sha256(src) != source_digest:
                raise ValueError('Source changed during processing')
            return Stage1Exporter().export_session(video, tracked, candidates, actions, mid/'extraction',
                                                    mid/'keyframes', out/OUTPUT_DIRNAME, source_sha256=source_digest,
                                                    reference_frame_id=reference_frame_id, deduplicate=deduplicate)
        manifest = step('shot_deduplication_and_export', export)
        atomic_json(mid/'deduplication_summary.json', manifest['deduplication'])
        report.update(status='completed', summary=manifest['summary'],
                      deduplication_summary='deduplication_summary.json', stage1_manifest=f'{OUTPUT_DIRNAME}/stage1_manifest.json',
                      elapsed_seconds=perf_counter()-started)
        atomic_json(status_path, report)
        return manifest
    except (Exception, KeyboardInterrupt) as exc:
        report.update(status='failed', failed_stage=current, error=f'{type(exc).__name__}: {exc}', elapsed_seconds=perf_counter()-started)
        atomic_json(status_path, report)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, help='Source video file')
    parser.add_argument('--output', type=Path, help='New output directory (must not exist)')
    parser.add_argument('--model-dir', type=Path, help='Directory with three YOLO checkpoints; default: tracker_pipeline/models')
    parser.add_argument('--device', help='mps, cuda, cpu, etc.; default: automatic')
    parser.add_argument('--no-deduplication', action='store_true', help='Disable Phase 5C for baseline ablation')
    parser.add_argument('--reference-frame-id', type=int, default=0, help='Zero-based source frame for court calibration')
    parser.add_argument('--validate-stage1-output', '--validate-stage2', dest='validate_stage1_output', type=Path,
                        help='Validate an existing/moved stage1_output directory only')
    args = parser.parse_args()
    if args.validate_stage1_output is not None:
        if args.input is not None or args.output is not None:
            parser.error('--validate-stage1-output cannot be combined with --input/--output')
        result = validate_stage1_output(args.validate_stage1_output)
    else:
        if args.input is None or args.output is None:
            parser.error('--input and --output are required')
        result = run_pipeline(args.input,args.output,model_dir=args.model_dir,device=args.device,
                              reference_frame_id=args.reference_frame_id, deduplicate=not args.no_deduplication)
    print(json.dumps(result['summary'],indent=2))


if __name__ == '__main__':
    main()
