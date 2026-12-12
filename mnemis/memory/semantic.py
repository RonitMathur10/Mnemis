"""Tier 2 -- Semantic memory: versioned client facts, knowledge graph, contradiction detection."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from bson import ObjectId
from pymongo.database import Database

from mnemis.db import VECTOR_INDEX
from mnemis.embeddings import embed_document, embed_query
from mnemis.memory import consistency
from mnemis.memory.extraction import describe_fact
from mnemis.memory.types import RelationType

PUBLIC = {"embedding": 0}


def normalize_value(v: Any) -> Any:
    if isinstance(v, str):
        return " ".join(v.strip().lower().replace("_", " ").replace("-", " ").split())
    if isinstance(v, list):
        return sorted(normalize_value(x) for x in v)
    return v


@dataclass
class UpsertResult:
    fact_id: str
    action: str  # created | updated | unchanged | historical
    previous_id: str | None = None
    contradictions: list[dict] = field(default_factory=list)
    relations: list[dict] = field(default_factory=list)


class SemanticMemory:
    def __init__(self, db: Database):
        self.db = db
        self.facts = db.facts
        self.relations = db.fact_relations
        self.contradictions = db.contradictions

    # ---- write -------------------------------------------------------------------------
    def upsert_fact(self, *, client_id: str, memory_type: str, key: str, value: Any,
                    description: str | None = None, confidence: float = 0.8,
                    source_episode_ids: list[str] | None = None, valid_from: datetime | None = None,
                    analyze: bool = True, candidate_k: int = 6) -> UpsertResult:
        """Insert or version a fact. A changed value archives the active version (is_active=False)
        and links the new version via previous_version_id. Facts older than the active version
        (out-of-order replay) are stored as archived history instead of overriding."""
        valid_from = valid_from or datetime.now(UTC)
        description = description or describe_fact(memory_type, key, value)
        sources = source_episode_ids or []
        active = self.facts.find_one({"client_id": client_id, "key": key, "is_active": True})

        if active and normalize_value(active["value"]) == normalize_value(value):
            self.facts.update_one({"_id": active["_id"]}, {
                "$set": {"confidence": max(active.get("confidence", 0), confidence),
                         "last_confirmed": valid_from},
                "$addToSet": {"source_episode_ids": {"$each": sources}},
            })
            return UpsertResult(str(active["_id"]), "unchanged")

        doc = {
            "client_id": client_id, "memory_type": memory_type, "key": key, "value": value,
            "description": description, "confidence": confidence, "source_episode_ids": sources,
            "valid_from": valid_from, "valid_to": None, "is_active": True, "version": 1,
            "previous_version_id": None, "created_at": datetime.now(UTC),
            "embedding": embed_document(description),
        }

        if active and active["valid_from"] > valid_from:
            # Older information arriving late: keep as history, don't override the newer active fact.
            doc.update(is_active=False, valid_to=active["valid_from"], version=0)
            fid = self.facts.insert_one(doc).inserted_id
            return UpsertResult(str(fid), "historical", previous_id=str(active["_id"]))

        if active:
            self.facts.update_one({"_id": active["_id"]}, {"$set": {"is_active": False, "valid_to": valid_from}})
            doc.update(version=active.get("version", 1) + 1, previous_version_id=active["_id"])
        fid = self.facts.insert_one(doc).inserted_id
        result = UpsertResult(str(fid), "updated" if active else "created",
                              previous_id=str(active["_id"]) if active else None)
        if active:
            self._add_relation(fid, active["_id"], RelationType.SUPERSEDES, 1.0, "new version")
            # Contradictions pointing at the archived version are no longer live.
            self.contradictions.update_many({"fact_ids": active["_id"], "resolved": False},
                                            {"$set": {"resolved": True, "resolution": "superseded"}})
        if analyze:
            self._analyze(client_id, fid, doc, result, candidate_k)
        return result

    def _analyze(self, client_id: str, fid: ObjectId, doc: dict, result: UpsertResult, k: int) -> None:
        """Relationship detection + consistency check against the most similar active facts."""
        cands = [c for c in self.search(client_id, doc["description"], k=k + 1) if c["id"] != str(fid)][:k]
        if not cands:
            return
        res = consistency.check({**doc, "id": str(fid)}, cands)
        for j in res.judgements:
            if j.relation == "none":
                continue
            other = ObjectId(j.candidate_id)
            self._add_relation(fid, other, j.relation, j.confidence, j.explanation)
            result.relations.append({"to": j.candidate_id, "type": j.relation})
            if j.relation == RelationType.CONFLICTS_WITH:
                c = {"client_id": client_id, "fact_ids": [fid, other], "explanation": j.explanation,
                     "confidence": j.confidence, "resolved": False, "created_at": datetime.now(UTC)}
                self.contradictions.insert_one(c)
                result.contradictions.append({"with": j.candidate_id, "explanation": j.explanation})

    def _add_relation(self, a: ObjectId, b: ObjectId, rtype: str, conf: float, why: str) -> None:
        self.relations.update_one({"from_id": a, "to_id": b, "type": str(rtype)},
                                  {"$set": {"confidence": conf, "explanation": why}}, upsert=True)

    # ---- read --------------------------------------------------------------------------
    def search(self, client_id: str, query: str, k: int = 10, *, active_only: bool = True,
               memory_types: list[str] | None = None) -> list[dict]:
        flt: dict[str, Any] = {"client_id": client_id}
        if active_only:
            flt["is_active"] = True
        if memory_types:
            flt["memory_type"] = {"$in": memory_types}
        pipeline = [
            {"$vectorSearch": {"index": VECTOR_INDEX, "path": "embedding", "queryVector": embed_query(query),
                               "numCandidates": max(100, k * 10), "limit": k, "filter": flt}},
            {"$project": PUBLIC},
            {"$addFields": {"similarity": {"$meta": "vectorSearchScore"}}},
        ]
        return [self._public(d) for d in self.facts.aggregate(pipeline)]

    def active_facts(self, client_id: str, memory_types: list[str] | None = None) -> list[dict]:
        q: dict[str, Any] = {"client_id": client_id, "is_active": True}
        if memory_types:
            q["memory_type"] = {"$in": memory_types}
        return [self._public(d) for d in self.facts.find(q, PUBLIC).sort([("memory_type", 1), ("key", 1)])]

    def fact_history(self, client_id: str, key: str) -> list[dict]:
        """All versions of a fact, newest first (active + archived)."""
        cur = self.facts.find({"client_id": client_id, "key": key}, PUBLIC).sort("valid_from", -1)
        return [self._public(d) for d in cur]

    def history_for_fact(self, fact_id: str) -> list[dict]:
        f = self.facts.find_one({"_id": ObjectId(fact_id)}, {"client_id": 1, "key": 1})
        return self.fact_history(f["client_id"], f["key"]) if f else []

    def related_facts(self, fact_id: str, depth: int = 1, include_archived: bool = False) -> list[dict]:
        """Traverse the knowledge graph (both directions) with $graphLookup."""
        start = ObjectId(fact_id)
        out = list(self.relations.aggregate([
            {"$match": {"$or": [{"from_id": start}, {"to_id": start}]}},
            {"$limit": 1},
            {"$graphLookup": {"from": "fact_relations", "startWith": start, "connectFromField": "to_id",
                              "connectToField": "from_id", "as": "out_edges", "maxDepth": max(depth - 1, 0)}},
            {"$graphLookup": {"from": "fact_relations", "startWith": start, "connectFromField": "from_id",
                              "connectToField": "to_id", "as": "in_edges", "maxDepth": max(depth - 1, 0)}},
        ]))
        if not out:
            return []
        edges = out[0]["out_edges"] + out[0]["in_edges"]
        ids = {e["to_id"] for e in edges} | {e["from_id"] for e in edges}
        ids.discard(start)
        q: dict[str, Any] = {"_id": {"$in": list(ids)}}
        if not include_archived:
            q["is_active"] = True
        facts = {d["_id"]: self._public(d) for d in self.facts.find(q, PUBLIC)}
        for e in edges:
            other = e["to_id"] if e["from_id"] == start else e["from_id"] if e["to_id"] == start else None
            if other in facts:
                facts[other].setdefault("relations", []).append(e["type"])
        return list(facts.values())

    def open_contradictions(self, client_id: str) -> list[dict]:
        out = []
        for c in self.contradictions.find({"client_id": client_id, "resolved": False}):
            facts = [self._public(f) for f in self.facts.find({"_id": {"$in": c["fact_ids"]}}, PUBLIC)]
            out.append({"id": str(c["_id"]), "explanation": c["explanation"],
                        "confidence": c["confidence"], "facts": facts})
        return out

    def keys_for(self, client_id: str) -> list[str]:
        return self.facts.distinct("key", {"client_id": client_id, "is_active": True})

    @staticmethod
    def _public(d: dict) -> dict:
        d = dict(d)
        d["id"] = str(d.pop("_id"))
        if d.get("previous_version_id"):
            d["previous_version_id"] = str(d["previous_version_id"])
        return d
