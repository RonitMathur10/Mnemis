"""Build the client-records vector index: LlamaIndex + VoyageAI embeddings + MongoDB Atlas Vector Search.

    python -m mnemis.retrieval.index                                  # default model, chunk 512
    python -m mnemis.retrieval.index --model voyage-3.5 --chunk-size 256
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.mongodb import MongoDBAtlasVectorSearch

from mnemis.config import get_settings
from mnemis.db import get_client, get_db, wait_for_search_index
from mnemis.embeddings import get_embedder

DIMS = {"voyage-finance-2": 1024, "voyage-3.5": 1024, "voyage-3.5-lite": 1024, "voyage-3-large": 1024}
DEFAULT_CHUNK = 512


def collection_name(model: str | None = None, chunk_size: int = DEFAULT_CHUNK) -> str:
    model = model or get_settings().embed_model
    if model == get_settings().embed_model and chunk_size == DEFAULT_CHUNK:
        return "client_records"
    return f"client_records__{re.sub(r'[^a-z0-9]+', '_', model.lower())}__c{chunk_size}"


def get_vector_store(model: str | None = None, chunk_size: int = DEFAULT_CHUNK, db_name: str | None = None
                     ) -> MongoDBAtlasVectorSearch:
    return MongoDBAtlasVectorSearch(mongodb_client=get_client(), db_name=db_name or get_settings().mongodb_db,
                                    collection_name=collection_name(model, chunk_size), vector_index_name="vector_index")


def load_records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def build(records: list[dict], model: str | None = None, chunk_size: int = DEFAULT_CHUNK,
          db_name: str | None = None, reset: bool = False, batch: int = 500) -> int:
    model = model or get_settings().embed_model
    store = get_vector_store(model, chunk_size, db_name)
    db = get_db(db_name)
    cname = collection_name(model, chunk_size)
    if reset:
        db[cname].delete_many({})
    done = set(db[cname].distinct("metadata.record_id"))
    todo = [r for r in records if r["record_id"] not in done]
    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=min(64, chunk_size // 8))
    embed = get_embedder(model)
    storage = StorageContext.from_defaults(vector_store=store)
    for i in range(0, len(todo), batch):
        docs = [Document(text=r["text"], doc_id=r["record_id"],
                         metadata={"record_id": r["record_id"], "client_id": r["client_id"],
                                   "record_type": r["record_type"], "date": r["date"]},
                         excluded_embed_metadata_keys=["record_id", "client_id"],
                         excluded_llm_metadata_keys=["record_id"])
                for r in todo[i : i + batch]]
        VectorStoreIndex.from_documents(docs, storage_context=storage, embed_model=embed,
                                        transformations=[splitter], show_progress=False)
        print(f"  indexed {min(i + batch, len(todo))}/{len(todo)} records into {cname}")
    existing = [ix["name"] for ix in db[cname].list_search_indexes()]
    if "vector_index" not in existing:
        store.create_vector_search_index(dimensions=DIMS.get(model, get_settings().embed_dim), path="embedding",
                                         similarity="cosine", filters=["metadata.client_id", "metadata.record_type"])
    wait_for_search_index(db, cname, timeout=600)
    time.sleep(2)  # let the freshly-built index catch up with the last inserts
    return len(todo)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default=str(get_settings().generated_dir / "client_records.jsonl"))
    ap.add_argument("--model", default=None)
    ap.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK)
    ap.add_argument("--db", default=None)
    ap.add_argument("--reset", action="store_true")
    a = ap.parse_args()
    n = build(load_records(Path(a.records)), a.model, a.chunk_size, a.db, a.reset)
    print(f"done: {n} new records -> {collection_name(a.model, a.chunk_size)}")
