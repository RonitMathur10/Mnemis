"""MongoDB connection, collections and index setup (regular + Atlas Vector Search)."""
from __future__ import annotations

import time
from functools import lru_cache

from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.database import Database
from pymongo.errors import OperationFailure
from pymongo.operations import SearchIndexModel

from mnemis.config import get_settings

VECTOR_INDEX = "vector_index"

# collection -> (embedding path, filter paths)
VECTOR_COLLECTIONS: dict[str, tuple[str, list[str]]] = {
    "episodes": ("embedding", ["client_id", "timestamp", "event_type", "outcome"]),
    "facts": ("embedding", ["client_id", "is_active", "memory_type"]),
    "procedures": ("trigger_embedding", ["status"]),
}


@lru_cache
def get_client() -> MongoClient:
    return MongoClient(get_settings().mongodb_uri, tz_aware=True)


def get_db(name: str | None = None) -> Database:
    return get_client()[name or get_settings().mongodb_db]


def vector_index_definition(path: str, filters: list[str], dims: int) -> dict:
    fields: list[dict] = [{"type": "vector", "path": path, "numDimensions": dims, "similarity": "cosine"}]
    fields += [{"type": "filter", "path": f} for f in filters]
    return {"fields": fields}


def ensure_vector_index(db: Database, collection: str, path: str, filters: list[str],
                        dims: int | None = None, wait: float = 120.0) -> None:
    dims = dims or get_settings().embed_dim
    coll = db[collection]
    if collection not in db.list_collection_names():
        db.create_collection(collection)
    existing = {ix["name"]: ix for ix in coll.list_search_indexes()}
    definition = vector_index_definition(path, filters, dims)
    if VECTOR_INDEX in existing:
        current = existing[VECTOR_INDEX].get("latestDefinition", {})
        if current.get("fields") != definition["fields"]:
            coll.update_search_index(VECTOR_INDEX, definition)
    else:
        coll.create_search_index(SearchIndexModel(definition=definition, name=VECTOR_INDEX, type="vectorSearch"))
    wait_for_search_index(db, collection, wait)


def wait_for_search_index(db: Database, collection: str, timeout: float = 120.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        for ix in db[collection].list_search_indexes(VECTOR_INDEX):
            if ix.get("queryable") and ix.get("status") in (None, "READY"):
                return
        time.sleep(1.0)
    raise TimeoutError(f"vector index on {collection} not ready after {timeout}s")


def ensure_indexes(db: Database | None = None, vector: bool = True) -> None:
    db = db if db is not None else get_db()
    db.episodes.create_index([("client_id", ASCENDING), ("timestamp", DESCENDING)])
    db.episodes.create_index([("outcome", ASCENDING), ("event_type", ASCENDING)])
    db.facts.create_index([("client_id", ASCENDING), ("key", ASCENDING), ("is_active", ASCENDING)])
    db.facts.create_index([("client_id", ASCENDING), ("memory_type", ASCENDING)])
    db.fact_relations.create_index([("from_id", ASCENDING)])
    db.fact_relations.create_index([("to_id", ASCENDING)])
    db.contradictions.create_index([("client_id", ASCENDING), ("resolved", ASCENDING)])
    db.procedures.create_index([("status", ASCENDING)])
    db.procedure_executions.create_index([("procedure_id", ASCENDING), ("timestamp", DESCENDING)])
    db.procedure_executions.create_index([("episode_id", ASCENDING), ("procedure_id", ASCENDING)], unique=True)
    db.clients.create_index([("client_id", ASCENDING)], unique=True)
    db.eval_runs.create_index([("eval", ASCENDING), ("created_at", DESCENDING)])
    if vector:
        for coll, (path, filters) in VECTOR_COLLECTIONS.items():
            ensure_vector_index(db, coll, path, filters)


def ping(timeout_ms: int = 2000) -> bool:
    try:
        with MongoClient(get_settings().mongodb_uri, serverSelectionTimeoutMS=timeout_ms) as c:
            c.admin.command("ping")
        return True
    except Exception:  # noqa: BLE001
        return False


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Create collections and indexes")
    ap.add_argument("--db", default=None)
    args = ap.parse_args()
    try:
        ensure_indexes(get_db(args.db))
    except OperationFailure as e:
        raise SystemExit(f"Index setup failed (is this an Atlas / atlas-local deployment?): {e}")
    print("indexes ready")
