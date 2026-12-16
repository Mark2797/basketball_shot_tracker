"""Verify bundled checkpoints and cache the action model locally on first use."""
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..config import MODEL_HASHES, MODELS, MViT_FILE


def prepare_models():
    import torch
    from torchvision.models.video import MViT_V2_S_Weights

    target = MODELS / MViT_FILE
    if not target.exists():
        cache = torch.hub.get_dir()
        cached = Path(cache) / "checkpoints" / MViT_FILE
        url = cached.as_uri() if cached.is_file() else MViT_V2_S_Weights.KINETICS400_V1.url
        with NamedTemporaryFile(dir=MODELS, suffix=".partial", delete=False) as tmp:
            pending = Path(tmp.name)
        try:
            torch.hub.download_url_to_file(url, str(pending), hash_prefix=MODEL_HASHES[MViT_FILE])
            pending.replace(target)
        finally:
            pending.unlink(missing_ok=True)
    for name, expected in MODEL_HASHES.items():
        with (MODELS / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Model checksum mismatch: {name}")
