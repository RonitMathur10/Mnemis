"""Client-record retrieval: vector search (optional client filter) -> Voyage rerank -> top-k unique records."""
from __future__ import annotations

from functools import lru_cache

from llama_index.core import VectorStoreIndex
from llama_index.core.schema import NodeWithScore, QueryBundle
from llama_index.core.vector_stores import FilterOperator, MetadataFilter, MetadataFilters
from llama_index.postprocessor.voyageai_rerank import VoyageAIRerank

from mnemis.config import get_settings
from mnemis.embeddings import get_embedder
from mnemis.retrieval.index import DEFAULT_CHUNK, get_vector_store


class RecordRetriever:
    def __init__(self, model: str | None = None, chunk_size: int = DEFAULT_CHUNK, db_name: str | None = None,
                 rerank: bool = True, candidates: int = 40, rerank_model: str | None = None):
        s = get_settings()
        self.index = VectorStoreIndex.from_vector_store(get_vector_store(model, chunk_size, db_name),
                                                        embed_model=get_embedder(model))
        self.candidates = candidates
        self.reranker = (VoyageAIRerank(model=rerank_model or s.rerank_model, api_key=s.voyage_api_key or None,
                                        top_n=candidates) if rerank else None)

    def retrieve(self, query: str, k: int = 5, client_id: str | None = None,
                 record_types: list[str] | None = None) -> list[dict]:
        flts = []
        if client_id:
            flts.append(MetadataFilter(key="client_id", value=client_id))
        if record_types:
            flts.append(MetadataFilter(key="record_type", value=record_types, operator=FilterOperator.IN))
        retriever = self.index.as_retriever(similarity_top_k=self.candidates if self.reranker else k * 3,
                                            filters=MetadataFilters(filters=flts) if flts else None)
        nodes: list[NodeWithScore] = retriever.retrieve(query)
        if self.reranker and nodes:
            nodes = self.reranker.postprocess_nodes(nodes, query_bundle=QueryBundle(query))
        out, seen = [], set()
        for n in nodes:  # several chunks may come from one record: keep the best per record
            rid = n.node.metadata["record_id"]
            if rid in seen:
                continue
            seen.add(rid)
            out.append({"record_id": rid, "client_id": n.node.metadata.get("client_id"),
                        "record_type": n.node.metadata.get("record_type"), "date": n.node.metadata.get("date"),
                        "score": float(n.score or 0), "text": n.node.get_content()})
            if len(out) == k:
                break
        return out


@lru_cache
def default_retriever() -> RecordRetriever:
    return RecordRetriever()
