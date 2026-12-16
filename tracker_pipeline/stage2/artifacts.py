"""Versioned Stage 2 artifacts and non-destructive outcome initialization."""

import hashlib
import json
import os
from pathlib import Path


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
