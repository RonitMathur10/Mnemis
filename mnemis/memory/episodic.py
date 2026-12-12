"""Tier 1 -- Episodic memory: timestamped events with decay-weighted vector retrieval."""
from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from bson import ObjectId
from pymongo.database import Database

from mnemis.db import VECTOR_INDEX
from mnemis.embeddings import embed_document, embed_documents, embed_query
from mnemis.memory import decay
from mnemis.memory.extraction import EpisodeAnalysis
from mnemis.memory.types import MARKET, Outcome

PUBLIC_FIELDS = {"embedding": 0, "situation_embedding": 0}


def _now() -> datetime:
    return datetime.now(UTC)


def episode_embedding_text(summary: str, transcript: str, situation: str = "") -> str:
    return f"{summary}\nSituation: {situation}\n\n{transcript[:4000]}"


class EpisodicMemory:
    def __init__(self, db: Database):
        self.db = db
        self.coll = db.episodes

    # ---- write -------------------------------------------------------------------------
    def record(self, *, client_id: str | None, event_type: str, transcript: str, analysis: EpisodeAnalysis,
               timestamp: datetime | None = None, outcome: str = Outcome.PENDING,
               extra: dict[str, Any] | None = None) -> str:
        doc = {
            "client_id": client_id or MARKET,
            "event_type": event_type,
            "timestamp": timestamp or _now(),
            "transcript": transcript,
            "summary": analysis.summary,
            "importance": analysis.importance,
            "emotional_valence": analysis.emotional_valence,
            "tags": [t.lower() for t in analysis.tags],
            "situation": analysis.situation,
            "actions": analysis.actions,
            "outcome": str(outcome),
            "access_count": 0,
            "last_accessed": None,
            "embedding": embed_document(episode_embedding_text(analysis.summary, transcript, analysis.situation)),
            # Used by procedural learning to cluster "what situation was this" and "what did we do".
            "situation_embedding": embed_documents([analysis.situation])[0] if analysis.situation else None,
            **(extra or {}),
        }
        return str(self.coll.insert_one(doc).inserted_id)

    def set_outcome(self, episode_id: str, outcome: str) -> None:
        self.coll.update_one({"_id": ObjectId(episode_id)}, {"$set": {"outcome": str(outcome)}})

    # ---- read --------------------------------------------------------------------------
    def search(self, client_id: str, query: str, k: int = 5, *, use_decay: bool = True,
               decay_mode: str | None = None, decay_days: float | None = None,
               since: datetime | None = None, until: datetime | None = None,
               include_market: bool = True, now: datetime | None = None,
               num_candidates: int | None = None, track_access: bool = True) -> list[dict]:
        """Vector search over this client's events; ranks by similarity * e^(-days_old/tau)."""
        now = now or _now()
        ids = [client_id, MARKET] if include_market else [client_id]
        flt: dict[str, Any] = {"client_id": {"$in": ids}}
        if since or until:
            flt["timestamp"] = {k_: v for k_, v in (("$gte", since), ("$lte", until)) if v}
        # Over-fetch so decay can promote recent-but-slightly-less-similar events.
        fetch = k * 4 if use_decay else k
        pipeline: list[dict] = [
            {"$vectorSearch": {"index": VECTOR_INDEX, "path": "embedding", "queryVector": embed_query(query),
                               "numCandidates": num_candidates or max(100, fetch * 10), "limit": fetch,
                               "filter": flt}},
            {"$project": PUBLIC_FIELDS},
            {"$addFields": {"similarity": {"$meta": "vectorSearchScore"}}},
        ]
        if use_decay:
            pipeline += decay.mongo_decay_stages(now, decay.tau(decay_mode, decay_days))
            pipeline += [{"$sort": {"adjusted_score": -1}}, {"$limit": k}]
        else:
            pipeline += [{"$addFields": {"adjusted_score": "$similarity"}}]
        hits = list(self.coll.aggregate(pipeline))
        if track_access and hits:
            self.coll.update_many({"_id": {"$in": [h["_id"] for h in hits]}},
                                  {"$inc": {"access_count": 1}, "$set": {"last_accessed": _now()}})
        return [self._public(h) for h in hits]

    def events_between(self, client_id: str, start: datetime | None, end: datetime | None,
                       event_type: str | None = None) -> list[dict]:
        q: dict[str, Any] = {"client_id": client_id}
        if start or end:
            q["timestamp"] = {k_: v for k_, v in (("$gte", start), ("$lte", end)) if v}
        if event_type:
            q["event_type"] = event_type
        return [self._public(d) for d in self.coll.find(q, PUBLIC_FIELDS).sort("timestamp", 1)]

    def events_since(self, client_id: str, window: str, now: datetime | None = None) -> list[dict]:
        """Temporal query, e.g. window='3m' or 'last 3 months'."""
        rng = decay.parse_window(window, now or _now())
        if rng is None:
            raise ValueError(f"cannot parse time window {window!r}")
        return self.events_between(client_id, *rng)

    def timeline(self, client_id: str) -> list[dict]:
        """Full chronological history (summaries only)."""
        cur = self.coll.find({"client_id": client_id},
                             {"timestamp": 1, "event_type": 1, "summary": 1, "outcome": 1, "tags": 1,
                              "importance": 1, "emotional_valence": 1}).sort("timestamp", 1)
        return [self._public(d) for d in cur]

    def get(self, episode_id: str) -> dict | None:
        d = self.coll.find_one({"_id": ObjectId(episode_id)}, PUBLIC_FIELDS)
        return self._public(d) if d else None

    @staticmethod
    def _public(d: dict) -> dict:
        d = dict(d)
        d["id"] = str(d.pop("_id"))
        return d
