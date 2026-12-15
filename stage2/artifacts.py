"""Versioned Stage 2 artifacts and non-destructive outcome initialization."""

import hashlib
import json
import os
from pathlib import Path


def stage2_output_dir(session):
    """Return the centralized Stage 2 output directory for a session name."""
    return Path(__file__).resolve().parent / "stage_2_outputs" / Path(session).name


def write_new(path, payload):
    path = Path(path)
    encoded = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(encoded)


def relative_path(path, directory):
    return Path(os.path.relpath(Path(path).resolve(), Path(directory).resolve())).as_posix()


def source_provenance(handoff, manifest, destination):
    path = Path(handoff) / "stage1_manifest.json"
    # Hash exactly the bytes used to load this manifest, not the source video.
    content = path.read_bytes()
    if json.loads(content) != manifest:
        raise ValueError("Stage 1 manifest changed while projection was running")
    return {"source_manifest_sha256": hashlib.sha256(content).hexdigest(),
            "source_manifest_path": relative_path(path, destination),
            "source_assets_path_base": "source_manifest_directory",
            "source_video_sha256": manifest.get("source_sha256")}


def default_outcomes_path(destination):
    destination = Path(destination)
    output_root = destination.parent.parent if destination.parent.name == "runs" else destination.parent
    return output_root / "shot_outcomes.json"


def outcome_document(path, handoff, manifest, session, manifest_sha256):
    """Build the shared outcome schema for all retained candidates."""
    path = Path(path)
    ids = [shot["shot_id"] for shot in manifest["shots"]]
    if len(set(ids)) != len(ids):
        raise ValueError("Stage 1 shot IDs must be unique")
    return {"schema_version": "1.0", "session": session,
            "source_manifest_sha256": manifest_sha256,
            "source_manifest_path": relative_path(Path(handoff) / "stage1_manifest.json", path.parent),
            "source_assets_path_base": "source_manifest_directory",
            "shots": [{"shot_id": s["shot_id"],
                       "original_shot_id": s.get("original_shot_id"),
                       "candidate_id": s.get("candidate_id"),
                       "attempt_status": "unreviewed",
                       "outcome": {"label": "unknown", "method": None,
                                   "confidence": None, "evidence": []}}
                      for s in manifest["shots"]]}


def ensure_outcomes(path, handoff, manifest, session, manifest_sha256):
    """Initialize all retained candidates once; never reset existing decisions."""
    path = Path(path)
    payload = outcome_document(path, handoff, manifest, session, manifest_sha256)
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if (existing.get("schema_version") != "1.0" or existing.get("session") != session
                or existing.get("source_manifest_sha256") != manifest_sha256
                or [s.get("shot_id") for s in existing.get("shots", [])] !=
                [s["shot_id"] for s in payload["shots"]]):
            raise ValueError("Existing outcomes belong to different Stage 1 data; choose a new --outcomes path")
        # Do not rewrite the file, including any evidence or manual decisions.
        return path
    write_new(path, payload)
    return path


def shot_source(shot):
    """Small references for later outcome analysis; never copy frame tracks."""
    return {"original_shot_id": shot.get("original_shot_id"),
            "candidate_id": shot.get("candidate_id"),
            "release": shot.get("release"), "keyframe": shot.get("keyframe"),
            "point_method": shot.get("point_method"),
            "source_assets": {key: shot.get(key) for key in
                              ("clip_path", "frames_path", "keyframes_path",
                               "release_frame_path", "shot_frame_path")}}


def write_run_index(destination, report, outcomes_path, *, line_validation=False, link_directory=None):
    """A single entry point for finding the chart, positions and outcomes."""
    destination = Path(destination)
    artifacts = {"projection": "court_projection.json", "coordinates": "shot_locations.csv",
                 "chart": "court_chart.png", "source_overlay": "source_overlay.png",
                 "floor_overlay": "court_lines_overlay.png",
                 "calibration": "calibration.json",
                 "outcomes": relative_path(outcomes_path, link_directory or destination)}
    if report["distortion_model"] is not None:
        artifacts["undistorted_reference"] = "undistorted_reference.png"
    if line_validation:
        artifacts["line_validation"] = "line_validation.json"
        artifacts["line_validation_overlay"] = "line_validation_overlay.png"
    write_new(destination / "run.json", {
        "schema_version": "1.0", "session": report["session"],
        "source_manifest_sha256": report["source_manifest_sha256"],
        "source_manifest_path": report["source_manifest_path"],
        "variant": report["variant"], "calibration_status": report["calibration_status"],
        "shot_count": len(report["shots"]), "artifacts": artifacts})
