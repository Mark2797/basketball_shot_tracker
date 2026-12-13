"""Orchestrate existing production stages without changing their algorithms."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    modes = result.add_subparsers(dest="mode", required=True)
    for mode in ("existing", "new"):
        p = modes.add_parser(mode)
        p.add_argument("--video", type=Path, required=True)
        p.add_argument("--session", type=Path, required=True,
                       help="Existing session, or a new session directory for new mode")
        p.add_argument("--output", type=Path, help="New visualization directory; must not exist")
        p.add_argument("--start", type=float, default=0)
        p.add_argument("--end", type=float, default=None)
        p.add_argument("--layout", choices=("dashboard", "tracking"), default="dashboard",
                       help="Default: video, court and four Stage 1 evidence charts")
        p.add_argument("--device", help="Device for Stage 1 / dashboard pose replay")
        p.add_argument("--model-dir", type=Path)
        p.add_argument("--skip-pose", action="store_true",
                       help="Skip dashboard pose replay; pose-based charts retain saved fits only")
        if mode == "existing":
            p.add_argument("--projection", type=Path, required=True)
        else:
            p.add_argument("--reference-frame-id", type=int, default=0)
            calibration = p.add_mutually_exclusive_group()
            calibration.add_argument("--annotation", type=Path)
            calibration.add_argument("--reuse-h", type=Path,
                                     help="Explicit source projection from the same camera group")
    return result


def execute(args):
    from .renderer import render_video, validate_range

    validate_range(args.start, args.end)
    args.video = args.video.expanduser().resolve()
    args.session = args.session.expanduser().resolve()
    if not args.video.is_file():
        raise FileNotFoundError(args.video)
    run = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = (args.output.expanduser().resolve() if args.output else
              Path(__file__).resolve().parents[1] / "outputs" / args.session.name / run)
    if output.exists():
        raise FileExistsError(f"Choose a new visualization directory: {output}")
    if args.mode == "new":
        # The production exporter requires a non-existing session directory.
        from stage1_pipeline.stage1_exporter import run_pipeline
        manifest = run_pipeline(args.video, args.session, model_dir=args.model_dir,
                                device=args.device, reference_frame_id=args.reference_frame_id)
        if not manifest["shots"]:
            print(f"No retained shots. Stage 1 results preserved at {args.session}; "
                  "Stage 2 and rendering were skipped.")
            return None
        from stage2.court_model import annotate, project
        handoff = args.session / "stage1_output"
        annotation = args.annotation
        from stage2.artifacts import stage2_output_dir
        destination = stage2_output_dir(args.session.name) / "runs" / run
        try:
            if annotation is None and args.reuse_h is None:
                annotation = args.session / "court_calibration" / f"{run}.json"
                annotate(handoff, annotation)
            project(handoff, annotation, destination, reuse_projection=args.reuse_h)
        except (Exception, KeyboardInterrupt):
            print(f"Stage 1 results preserved at {args.session}. Fix/complete court calibration "
                  "with stage2.court_model, then use existing mode with its projection JSON.",
                  file=sys.stderr)
            raise
        projection = destination / "court_projection.json"
    else:
        projection = args.projection
    return render_video(args.video, args.session, projection, output, args.start, args.end,
                        layout=args.layout, replay_pose=not args.skip_pose,
                        model_dir=args.model_dir, device=args.device)


def main():
    p = parser()
    args = p.parse_args()
    try:
        output = execute(args)
        if output:
            print(f"Synchronized video: {output / 'basketball.mp4'}")
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        p.exit(1, f"Error: {exc}\n")
    except KeyboardInterrupt:
        p.exit(130, "Cancelled; completed stage artifacts have been preserved.\n")
