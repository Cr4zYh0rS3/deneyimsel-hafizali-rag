"""THE VECTOR DATABASE: ChromaDB, stored as files in db/ inside this folder.

A collection is a table of records. Each record has an id, a document (text), an embedding (vector) and metadata.
Collections use cosine distance: ChromaDB returns distance = 1 − cosine similarity.
"""
from __future__ import annotations

import chromadb

from system import config

DB_PATH = config.DB_PATH


def open_db(path=None) -> chromadb.ClientAPI:
    """Open the database folder (ChromaDB creates it if it does not exist yet)."""
    return chromadb.PersistentClient(path=str(path or DB_PATH))


def get_collection(client, name: str, create: bool = False):
    """An existing collection, or a new empty one (create=True)."""
    if create:
        return client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})
    try:
        return client.get_collection(name)
    except Exception:
        names = [c.name for c in client.list_collections()]
        raise SystemExit(f"No collection {name!r} in {DB_PATH} (existing: {names or 'none'}). "
                         f"Build it first: python -m system build-db")
