"""Render a synchronized progress report from completed video analysis."""

import argparse
import json
from pathlib import Path

from . import RUN_INDEX, run_asset, timestamp


def render_progress(run_dir, *, video=None, output=None, start=0, end=None, skip_pose=False,
                    model_dir=None, device=None):
    from progress_report.basketball_visualization.renderer import render_video

    root = Path(run_dir).expanduser().resolve()
    index = json.loads((root / RUN_INDEX).read_bytes())
    if index.get("schema_version") != "1.0" or index.get("session") != root.name:
        raise ValueError("Expected a pipeline run index for this session directory")
    success = index.get("latest_success") or {}
    if not success.get("projection"):
        if index.get("status") == "no_shots":
            raise ValueError("The run has no retained shots. Its empty half-court report is available in the run index.")
        raise ValueError("The pipeline has no successful court projection. Finish analysis with video_pipeline.run --resume.")
    projection = run_asset(root, success["projection"])
    outcomes = run_asset(root, success.get("outcomes") or index["outcomes"])
    source = Path(video if video is not None else index["source_video"]).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Source video not found: {source}. Supply its location with --video.")
    destination = Path(output if output is not None else root / "progress_report" / timestamp()).expanduser().resolve()
    model_dir = model_dir if model_dir is not None else index.get("model_dir")
    return render_video(source, root, projection, destination, start, end, replay_pose=not skip_pose,
                        model_dir=model_dir, device=device, outcomes_path=outcomes)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Directory containing pipeline_run.json")
    parser.add_argument("--video", type=Path, help="Original video at a new path")
    parser.add_argument("--output", type=Path, help="New directory for the MP4 and previews")
    parser.add_argument("--start", type=float, default=0, help="Inclusive source time in seconds")
    parser.add_argument("--end", type=float, help="Exclusive source time in seconds")
    parser.add_argument("--skip-pose", action="store_true", help="Render saved fits without replaying pose inference")
    parser.add_argument("--model-dir", type=Path, help="Directory containing the original pose checkpoint")
    parser.add_argument("--device", help="Pose replay device, for example mps, cuda, or cpu")
    try:
        directory = render_progress(**vars(parser.parse_args(argv)))
        print(directory / "basketball.mp4")
        print(directory / "preview_contact_sheet.jpg")
        print(directory / "run.json")
    except KeyboardInterrupt:
        parser.exit(130, "Progress report cancelled.\n")
    except (ValueError, OSError, RuntimeError, ImportError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
