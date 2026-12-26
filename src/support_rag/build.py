"""Prepare everything the service needs: python -m support_rag.build

Downloads the data and the embedding model, builds the catalog database, and
indexes it. Steps whose output already exists are skipped. Embedding 42,994
products takes a few minutes on a laptop, the rest takes seconds.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import urllib.request
from pathlib import Path

from . import catalog, wands
from .evidence import EvidencePicker
from .search import Embedder, ProductSearch

log = logging.getLogger("support_rag.build")

EMBEDDER_URL = (
    "https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
)
EMBEDDER_FILES = {
    "onnx/model.onnx": "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
}


def fetch(url: str, path: Path, sha256: str) -> None:
    """Download a file unless it is there already, and refuse one that changed."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        urllib.request.urlretrieve(url, partial)
        partial.rename(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        raise ValueError(f"{path} does not match the pinned hash, delete it and retry")


def build(data: Path) -> None:
    for name, sha256 in wands.SHA256.items():
        fetch(f"{wands.BASE_URL}/{name}", data / "raw" / name, sha256)
    for name, sha256 in EMBEDDER_FILES.items():
        fetch(f"{EMBEDDER_URL}/{name}", data / "models" / "embedder" / Path(name).name, sha256)
    log.info("downloads ready")

    db_path = data / "catalog.db"
    if not db_path.exists():
        catalog.build(data / "raw", db_path)
    log.info("catalog ready")

    embedder = Embedder(data / "models" / "embedder")
    if not (data / "spec_names.npz").exists():
        EvidencePicker.build(embedder, db_path, data / "spec_names.npz")
    log.info("spec names ready")
    if not (data / "index").exists():
        ProductSearch.build(embedder, db_path, data / "index")
    log.info("search index ready")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    build(parser.parse_args().data)


if __name__ == "__main__":
    main()
