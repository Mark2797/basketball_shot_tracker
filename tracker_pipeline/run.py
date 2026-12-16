"""Analyze a fixed-camera basketball video and render its shot report."""
import argparse
import json
import sys
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

# Support both an extracted folder (python run.py) and python -m tracker_pipeline.run.
if not __package__:
    folder = Path(__file__).resolve().parent
    sys.path.insert(0, str(folder.parent))
    __package__ = folder.name

from .config import MODELS, MODEL_HASHES, camera_profile


@contextmanager
def stage(record, index, name, number):
    from .stage1.stage1_exporter import atomic_json

    print(f"[{number}/6] {name.replace('_', ' ').capitalize()}...", flush=True)
    record["phase"] = name
    step = record["stages"][name] = {"status": "running"}
    atomic_json(index, record)
    start = perf_counter()
    try:
        yield
    except (Exception, KeyboardInterrupt):
        step["status"] = "failed"
        raise
    else:
        step["status"] = "completed"
    finally:
        step["elapsed_seconds"] = perf_counter() - start
        atomic_json(index, record)


def run_pipeline(video, output="outputs", device="auto"):
    from .stage1.stage1_exporter import atomic_json, run_pipeline as track
    from .stage1.video_processor import VideoProcessor
    from .stage2.auto_court import project_reference
    from .stage2.make_miss import predict_handoff
    from .stage2.outcome_report import export_report
    from .utils.models import prepare_models
    from .visualization.renderer import render_video

    video = Path(video).expanduser().resolve()
    if not video.is_file() or video.stem in ("", ".", ".."):
        raise ValueError(f"Invalid video path: {video}")
    metadata = VideoProcessor(video).get_metadata()
    session = video.stem
    root = Path(output).expanduser().resolve() / session
    try:
        root.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise FileExistsError(f"Session already exists: {root}. Choose another --output directory.") from None

    index = root / "run.json"
    final = root / "final"
    work = root / "intermediate"
    stage1 = work / "stage1"
    handoff = stage1 / "shot_detection"
    tracking = stage1 / "tracking"
    calibration = work / "stage2" / "court_calibration"
    outcomes = work / "stage2" / "make_miss" / "shot_outcomes.json"
    camera = camera_profile(session)
    record = dict(schema_version="1.0", session=session, metadata=metadata, status="running",
                  configuration=dict(camera=camera, reference_frame_id=0, requested_device=device,
                                     classifier="two_class_vote", calibration="fixed_view_automatic_court_lines"),
                  stages={}, artifacts={})
    started = perf_counter()
    try:
        with stage(record, index, "verify_models", 1):
            prepare_models()
            record["model_sha256"] = MODEL_HASHES
            record["versions"] = {p: version(p) for p in ("torch", "torchvision", "ultralytics", "numpy",
                                                           "opencv-python", "av", "pillow")}
        with stage(record, index, "track_and_detect_shots", 2):
            manifest = track(video, stage1, model_dir=MODELS, device=None if device == "auto" else device)
            record.update(source_sha256=manifest["source_sha256"], shot_count=len(manifest["shots"]),
                          device=json.loads((tracking / "run.json").read_bytes())["resolved_device"])
        with stage(record, index, "calibrate_court", 3):
            projection = project_reference(handoff, calibration, session=session, camera=camera)
            status = json.loads(projection.read_bytes())["calibration_status"]
            record["calibration_status"] = status
            print(f"{camera} | {status}", flush=True)
        with stage(record, index, "classify_shots", 4):
            predict_handoff(handoff, outcomes, tracking / "raw_detections.json", session=session)
        with stage(record, index, "export_results", 5):
            report = export_report(projection, final, outcomes)
            record["summary"] = report["summary"]
            record["artifacts"] = {f.name: f.relative_to(root).as_posix() for f in final.iterdir()}
        with stage(record, index, "render_video", 6):
            render_video(video, stage1, projection, work / "visualization", model_dir=MODELS,
                         device=record["device"], outcomes_path=outcomes, movie_dir=final)
            record["artifacts"]["basketball.mp4"] = "final/basketball.mp4"
        record.update(status="completed", phase="complete")
    except (Exception, KeyboardInterrupt) as error:
        record.update(status="cancelled" if isinstance(error, KeyboardInterrupt) else "failed",
                      error=f"{type(error).__name__}: {error}")
        raise
    finally:
        record["elapsed_seconds"] = perf_counter() - started
        atomic_json(index, record)
    return index


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--video", required=True, type=Path, help="Input video. Use a -2 filename suffix for camera 2.")
    parser.add_argument("--output", default=Path("outputs"), type=Path, help="Output root (default: ./outputs)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto", help="Device (default: auto)")
    args = parser.parse_args(argv)
    try:
        index = run_pipeline(**vars(args))
    except KeyboardInterrupt:
        parser.exit(130, "Cancelled. Existing files have been preserved.\n")
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        parser.exit(1, f"Error: {error}\n")
    data = json.loads(index.read_bytes())
    summary = data["summary"]
    rate = "N/A" if summary["fg_percent"] is None else f"{summary['fg_percent']}%"
    print(f"{data['session']} | {data['device']} | {data['calibration_status']}")
    print(f"Attempts {summary['attempts']} | Made {summary['make']} | Missed {summary['miss']} | FG {rate}")
    print(f"Results saved to {index.parent / 'final'}")


if __name__ == "__main__":
    main()
