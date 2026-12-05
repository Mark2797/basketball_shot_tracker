"""Re-export ONLY the three development sessions from existing Phase 4/5B caches.

Run from the project root. Never reads labels or held-out sessions. Original
outputs remain untouched. No model inference; only reference frame decoding,
validation, NMS, and copying of selected artifacts.
"""
import argparse
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from stage1_pipeline.stage1_exporter import Stage1Exporter, validate_stage1_output, sha256, atomic_json
from stage1_pipeline.shot_extractor import load_json
from stage1_pipeline.video_processor import VideoProcessor

DEV = ('session_01', 'session_01-2', 'session_02')


def run_session(session, source_root, target_root):
    if session not in DEV:
        raise ValueError(f'Holdout or unknown session blocked: {session}')
    original = source_root/session
    dest = target_root/session
    mid = original/'stage1_intermediate'
    old = validate_stage1_output(original/'stage1_output')
    if old['metadata']['source_video'] != session+'.mp4':
        raise ValueError(f'Source name mismatch: {session}')
    raw = ROOT/'data/raw'/old['metadata']['source_video']
    digest = sha256(raw)
    report = load_json(mid/'run.json')
    if digest != old['source_sha256'] or digest != report['source_sha256'] or report['status'] != 'completed' or report['metadata'] != old['metadata']:
        raise ValueError(f'Baseline run or source hash mismatch: {session}')
    tracked, candidates, actions = (load_json(mid/name) for name in ('tracked_detections.json','shot_candidates.json','action_timeline.json'))
    t = perf_counter()
    dest.mkdir(parents=True, exist_ok=False)
    result_mid = dest/'stage1_intermediate'; result_mid.mkdir()
    status = dict(status='running', mode='cached_phase5c_5d_reexport', metadata=old['metadata'], source_sha256=digest, original_run_sha256=sha256(mid/'run.json'), original_manifest_sha256=sha256(original/'stage1_output/stage1_manifest.json'), source_cache_root=str(mid.resolve()))
    atomic_json(result_mid/'run.json', status)
    try:
        m = Stage1Exporter().export_session(VideoProcessor(raw), tracked, candidates, actions, mid/'extraction', mid/'keyframes', dest/'stage1_output', source_sha256=digest, reference_frame_id=old['reference_frame']['source_frame_id'])
        atomic_json(result_mid/'deduplication_summary.json',m['deduplication'])
        status.update(status='completed',summary=m['summary'],elapsed_seconds=perf_counter()-t,baseline_runtime_seconds=report.get('elapsed_seconds'))
        atomic_json(result_mid/'run.json',status)
        print(f"{session}: {m['deduplication']['original_count']} -> {m['summary']['shots']} candidates; validated",flush=True)
    except (Exception, KeyboardInterrupt) as exc:
        status.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        atomic_json(result_mid/'run.json',status)
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root',type=Path,default=ROOT/'outputs')
    parser.add_argument('--target-root',type=Path,default=ROOT/'outputs_phase5_nms')
    args=parser.parse_args()
    source,target=args.source_root.resolve(),args.target_root.resolve()
    if target==source or target.is_relative_to(source) or source.is_relative_to(target):
        parser.error('Source and target must be separate directories')
    if target.exists():
        parser.error('Choose a new target root; existing outputs will not be overwritten')
    for session in DEV:
        run_session(session,source,target)

if __name__=='__main__': main()
