"""VoyageAI embeddings (through LlamaIndex) and reranking."""
from __future__ import annotations

from functools import lru_cache

import voyageai
from llama_index.embeddings.voyageai import VoyageEmbedding

from mnemis.config import get_settings


@lru_cache
def get_embedder(model: str | None = None) -> VoyageEmbedding:
    s = get_settings()
    return VoyageEmbedding(model_name=model or s.embed_model, voyage_api_key=s.voyage_api_key or None,
                           embed_batch_size=64)


def embed_documents(texts: list[str], model: str | None = None) -> list[list[float]]:
    return get_embedder(model).get_text_embedding_batch(texts) if texts else []


def embed_document(text: str, model: str | None = None) -> list[float]:
    return get_embedder(model).get_text_embedding(text)


def embed_query(text: str, model: str | None = None) -> list[float]:
    return get_embedder(model).get_query_embedding(text)


@lru_cache
def _voyage_client() -> voyageai.Client:
    return voyageai.Client(api_key=get_settings().voyage_api_key or None)


def rerank(query: str, documents: list[str], top_n: int, model: str | None = None) -> list[tuple[int, float]]:
    """Return [(original_index, relevance_score)] best-first."""
    if not documents:
        return []
    res = _voyage_client().rerank(query, documents, model=model or get_settings().rerank_model,
                                  top_k=min(top_n, len(documents)))
    return [(r.index, r.relevance_score) for r in res.results]
