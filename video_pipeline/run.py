"""Analyze one fixed-camera video and export its half-court shot report."""

import argparse
import fcntl
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory, mkdtemp

from . import RUN_INDEX, timestamp


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_pipeline(video, output=None, *, camera=None, annotation=None, resume=False,
                 reference_frame_id=0, model_dir=None, device=None, classifier="legacy"):
    import cv2

    from stage1_pipeline.stage1_exporter import atomic_json, run_pipeline as run_stage1, sha256, validate_stage1_output
    from stage2.auto_court import SEARCH_BANDS, project_reference
    from stage2.constraint_comparison import project_saved_c
    from stage2.court_model import annotate, project
    from stage2.make_miss import predict_handoff
    from stage2.outcome_report import export_empty_report, export_report, read_document, read_outcomes, shot_index

    if classifier not in ("legacy", "abstain"):
        raise ValueError("Choose legacy or abstain for the outcome classifier")

    video = Path(video).expanduser().resolve()
    if not video.is_file():
        raise FileNotFoundError(f"Source video does not exist: {video}")
    if camera is not None and (camera not in SEARCH_BANDS or annotation is not None):
        raise ValueError("Choose camera_1, camera_2, or a manual annotation")
    if annotation is not None:
        annotation = Path(annotation).expanduser().resolve()
        if not annotation.is_file():
            raise FileNotFoundError(f"Calibration annotation does not exist: {annotation}")
    if resume and output is None:
        raise ValueError("--resume requires the previous --output directory")
    if resume and reference_frame_id != 0:
        raise ValueError("--reference-frame-id applies only to new Stage 1 runs")
    root = Path(output if output is not None else Path("outputs") / f"{video.stem}_{timestamp()}").expanduser().resolve()
    if root == (PROJECT_ROOT / "final_output").resolve():
        root = root / video.stem
    handoff = root / "stage1_output"
    manifest_path = handoff / "stage1_manifest.json"
    middle = root / "stage1_intermediate"
    stage1_status = middle / "run.json"
    index = root / RUN_INDEX
    state = {"schema_version": "1.0", "session": root.name, "source_video": str(video),
             "status": "running", "phase": "stage1"}
    model_dir = Path(model_dir).expanduser().resolve() if model_dir is not None else None
    if not resume:
        if root.exists():
            raise FileExistsError(f"Choose a new output directory or use --resume: {root}")
        try:
            run_stage1(video, root, model_dir=model_dir, device=device, reference_frame_id=reference_frame_id)
        except (Exception, KeyboardInterrupt) as error:
            if stage1_status.is_file() and not isinstance(error, FileExistsError):
                state.update(status="cancelled" if isinstance(error, KeyboardInterrupt) else "failed",
                             stage1_run=stage1_status.relative_to(root).as_posix(), error=str(error))
                atomic_json(index, state)
            raise
    if not stage1_status.is_file() or not manifest_path.is_file():
        raise ValueError(f"Expected a completed Stage 1 run in {root}")

    with (root / ".pipeline.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"A pipeline resume is already running in {root}") from error
        manifest, manifest_hash = read_document(manifest_path)
        stage1 = json.loads(stage1_status.read_bytes())
        source_hash = manifest["source_sha256"]
        if stage1.get("status") != "completed" or stage1.get("source_sha256") != source_hash:
            raise ValueError("Expected a completed Stage 1 run for this manifest")
        if resume:
            if sha256(video) != source_hash:
                raise ValueError("Source video does not match the completed Stage 1 run")
            if validate_stage1_output(handoff) != manifest or sha256(manifest_path) != manifest_hash:
                raise ValueError("The Stage 1 manifest changed during validation")
        previous = json.loads(index.read_bytes()) if index.is_file() else {}
        if previous and (previous.get("schema_version") != "1.0" or previous.get("source_sha256") != source_hash or
                         previous.get("source_manifest_sha256") != manifest_hash):
            raise ValueError("Existing pipeline index does not match the Stage 1 handoff")
        if model_dir is None:
            model_dir = previous.get("model_dir")

        state.update(source_sha256=source_hash, source_manifest_sha256=manifest_hash,
                     stage1_manifest=manifest_path.relative_to(root).as_posix(),
                     stage1_run=stage1_status.relative_to(root).as_posix(), shot_count=len(manifest["shots"]),
                     model_dir=str(model_dir) if model_dir else None, latest_success=previous.get("latest_success"))
        stage2 = root / "stage2"
        legacy = classifier == "legacy"
        outcomes_path = stage2 / ("shot_outcomes_legacy.json" if legacy else "shot_outcomes.json")
        raw = middle / "raw_detections.json"
        attempt = None
        try:
            state["phase"] = "prediction"
            atomic_json(index, state)
            if outcomes_path.exists():
                outcomes, _ = read_outcomes(outcomes_path, root.name, manifest_hash)
                if list(shot_index(outcomes, "outcomes")) != list(shot_index(manifest, "Stage 1 manifest")):
                    raise ValueError("Existing outcomes do not match the Stage 1 shot IDs")
            else:
                predict_handoff(handoff, outcomes_path, raw if raw.is_file() else None, legacy=legacy)
            state["outcomes"] = outcomes_path.relative_to(root).as_posix()
            runs = stage2 / "runs"
            runs.mkdir(parents=True, exist_ok=True)
            attempt = Path(mkdtemp(prefix=timestamp() + "_", dir=runs))
            state["attempt"] = attempt.relative_to(root).as_posix()
            projection_path = None

            if manifest["shots"]:
                state["phase"] = "calibration"
                atomic_json(index, state)
                destination = attempt / "projection"
                if camera is not None:
                    if not project_reference(handoff, destination, camera=camera, outcomes_path=outcomes_path):
                        raise ValueError(f"Automatic court calibration failed. See {destination / 'line_validation.json'}")
                elif annotation is not None:
                    project(handoff, annotation, destination, outcomes_path=outcomes_path)
                elif not project_saved_c(handoff, manifest, destination, project_root=PROJECT_ROOT,
                                         outcomes_path=outcomes_path):
                    annotation = attempt / "court_annotation.json"
                    annotate(handoff, annotation)
                    project(handoff, annotation, destination, outcomes_path=outcomes_path)
                projection_path = destination / "court_projection.json"
                diagnostics = destination / "line_validation.json"
                if diagnostics.is_file():
                    state["calibration_diagnostics"] = diagnostics.relative_to(root).as_posix()

            state["phase"] = "report"
            atomic_json(index, state)
            report_dir = attempt / "report"
            if projection_path is None:
                report_index = export_empty_report(manifest_path, outcomes_path, report_dir, root.name)
            else:
                report_index = export_report(projection_path, report_dir, outcomes_path)
            results = json.loads(report_index.read_bytes())
            artifacts = {name: (report_dir / path).relative_to(root).as_posix()
                         for name, path in results["artifacts"].items()}
            final_chart = PROJECT_ROOT / "final_output" / root.name / "court_outcomes.png"
            final_chart.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=".chart-", dir=final_chart.parent) as temp:
                pending_chart = Path(temp) / final_chart.name
                copyfile(root / artifacts["chart"], pending_chart)
                pending_chart.replace(final_chart)
            state.update(status="completed" if projection_path else "no_shots", phase="complete",
                         latest_success={"projection": projection_path.relative_to(root).as_posix() if projection_path else None,
                                         "report": report_index.relative_to(root).as_posix(),
                                         "outcomes": state["outcomes"],
                                         "classifier": classifier,
                                         "calibration_status": results["calibration_status"],
                                         "final_chart": final_chart.relative_to(PROJECT_ROOT).as_posix(),
                                         **artifacts})
            atomic_json(index, state)
        except (Exception, KeyboardInterrupt) as error:
            state.update(status="cancelled" if isinstance(error, KeyboardInterrupt) else "failed", error=str(error))
            if attempt is not None:
                diagnostics = attempt / "projection" / "line_validation.json"
                if diagnostics.is_file():
                    state["calibration_diagnostics"] = diagnostics.relative_to(root).as_posix()
            atomic_json(index, state)
            if isinstance(error, cv2.error):
                raise ValueError(str(error)) from error
            raise
    return index


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True, help="Original single-camera video")
    parser.add_argument("--output", type=Path,
                        help="Session directory, or final_output to name the session after the video")
    calibration = parser.add_mutually_exclusive_group()
    calibration.add_argument("--camera", choices=("camera_1", "camera_2"), help="Automatic calibration for a known gym view")
    calibration.add_argument("--annotation", type=Path, help="Saved manual calibration for the session")
    parser.add_argument("--resume", action="store_true", help="Reuse a completed Stage 1 handoff and rerun Stage 2")
    parser.add_argument("--classifier", choices=("legacy", "abstain"), default="legacy",
                        help="Use legacy Make/Miss voting (default) or allow Unknown with abstain")
    parser.add_argument("--reference-frame-id", type=int, default=0, help="Zero-based calibration source frame for a new run")
    parser.add_argument("--model-dir", type=Path, help="Directory containing the Stage 1 YOLO checkpoints")
    parser.add_argument("--device", help="Stage 1 execution device, for example mps, cuda, or cpu")
    args = parser.parse_args(argv)
    try:
        index = run_pipeline(**vars(args))
        result = json.loads(index.read_bytes())
        print(f"{result['session']}: {result['status']} ({result['latest_success']['calibration_status']})")
        print(PROJECT_ROOT / result["latest_success"]["final_chart"])
        print(index)
    except KeyboardInterrupt:
        parser.exit(130, "Cancelled. Completed artifacts are preserved.\n")
    except (ValueError, OSError, RuntimeError, ImportError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
