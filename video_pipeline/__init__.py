"""Single-video analysis and progress report entry points."""

from datetime import datetime, timezone
from pathlib import Path


RUN_INDEX = "pipeline_run.json"


def timestamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")


def run_asset(root, relative):
    relative = Path(relative)
    asset = (root / relative).resolve()
    if relative.is_absolute() or not asset.is_relative_to(root) or not asset.is_file():
        raise ValueError(f"Missing or invalid pipeline artifact: {relative}")
    return asset
