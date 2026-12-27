"""EMBEDDING: BGE-M3 turns a text into 1,024 numbers (a vector). Similar meaning → similar vectors.

The vectors are normalised (length 1), so the cosine similarity of two vectors is their dot product.
The model runs on this computer (Mac GPU if available). It is stored in .cache/huggingface; if it is not there yet,
the first call downloads it (about 2 GB).
"""
from __future__ import annotations

import os
from pathlib import Path

from system import config


def _downloaded() -> bool:
    folder = "models--" + config.EMBEDDING_MODEL.replace("/", "--")
    return (Path(os.environ["HF_HOME"]) / "hub" / folder / "snapshots" / config.EMBEDDING_REVISION).exists()


def load_model():
    """Load BGE-M3 (exact revision) on the Mac's GPU (MPS) if available, otherwise on the CPU."""
    import torch
    import transformers
    from sentence_transformers import SentenceTransformer

    transformers.utils.logging.disable_progress_bar()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    return SentenceTransformer(config.EMBEDDING_MODEL, revision=config.EMBEDDING_REVISION, device=device,
                               local_files_only=_downloaded())


def embed(model, texts: list[str]):
    """Texts → vectors (one row of 1,024 numbers per text), each of length 1."""
    return model.encode(texts, normalize_embeddings=True)
