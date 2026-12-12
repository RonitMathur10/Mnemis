"""Integration tests against a live Atlas-local MongoDB (docker compose up -d), using deterministic fake
embeddings and no LLM calls. Skipped automatically when MongoDB isn't reachable."""
import hashlib
import re
import time
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from mnemis import db as dbmod
from mnemis.memory import consistency, episodic, procedural, semantic
from mnemis.memory.extraction import EpisodeAnalysis
from mnemis.memory.types import ProcedureStatus

pytestmark = pytest.mark.skipif(not dbmod.ping(), reason="MongoDB (atlas-local) not reachable")
DIM = 1024
NOW = datetime(2025, 9, 1, tzinfo=UTC)


def fake_vec(text: str) -> list[float]:
    v = np.zeros(DIM)
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1
    n = np.linalg.norm(v)
    return (v / n if n else v + 1 / np.sqrt(DIM)).tolist()


@pytest.fixture(scope="module")
def db():
    mp = pytest.MonkeyPatch()
    for mod in (episodic, semantic, procedural):
        for name in ("embed_document", "embed_query"):
            if hasattr(mod, name):
                mp.setattr(mod, name, fake_vec)
        if hasattr(mod, "embed_documents"):
            mp.setattr(mod, "embed_documents", lambda xs: [fake_vec(x) for x in xs])
    mp.setattr(consistency, "check", lambda new, cands: consistency.ConsistencyResult(judgements=[]))
    d = dbmod.get_db("mnemis_test")
    for c in d.list_collection_names():
        d[c].delete_many({})
    dbmod.ensure_indexes(d)
    yield d
    mp.undo()


def _wait_indexed(coll, n, timeout=30):
    """Atlas search indexes are eventually consistent; poll until n docs are searchable."""
    end = time.time() + timeout
    while time.time() < end:
        try:
            got = list(coll.aggregate([{"$vectorSearch": {"index": "vector_index", "path": "embedding",
                                                           "queryVector": fake_vec("x"), "numCandidates": 500,
                                                           "limit": 500}}, {"$count": "n"}]))
            if got and got[0]["n"] >= n:
                return
        except Exception:  # noqa: BLE001
            pass
        time.sleep(1)


def an(summary, situation="", actions=None):
    return EpisodeAnalysis(summary=summary, importance=0.5, emotional_valence=0.0, tags=["t"],
                           situation=situation, actions=actions or [], facts=[])


def test_episodic_decay_prefers_recent(db):
    em = episodic.EpisodicMemory(db)
    old = em.record(client_id="T1", event_type="rebalance", transcript="rebalance portfolio equities bonds",
                    analysis=an("rebalance portfolio equities bonds"), timestamp=NOW - timedelta(days=300))
    new = em.record(client_id="T1", event_type="rebalance", transcript="rebalance portfolio equities",
                    analysis=an("rebalance portfolio equities"), timestamp=NOW - timedelta(days=5))
    em.record(client_id="T2", event_type="rebalance", transcript="rebalance portfolio equities bonds",
              analysis=an("rebalance portfolio equities bonds"), timestamp=NOW)
    _wait_indexed(db.episodes, 3)
    q = "rebalance portfolio equities bonds"
    raw = em.search("T1", q, 2, use_decay=False, now=NOW)
    decayed = em.search("T1", q, 2, use_decay=True, now=NOW)
    assert {r["client_id"] for r in raw + decayed} == {"T1"}  # client filter
    assert raw[0]["id"] == old  # pure similarity prefers the old, exact match
    assert decayed[0]["id"] == new  # decay promotes the recent one
    assert decayed[0]["adjusted_score"] < decayed[0]["similarity"] + 1e-9
    assert [e["id"] for e in em.events_since("T1", "3m", now=NOW)] == [new]
    assert [e["id"] for e in em.timeline("T1")] == [old, new]
    assert db.episodes.find_one({"_id": __import__("bson").ObjectId(new)})["access_count"] >= 1


def test_semantic_versioning_and_graph(db):
    sm = semantic.SemanticMemory(db)
    a = sm.upsert_fact(client_id="T1", memory_type="risk_profile", key="risk_tolerance", value="conservative",
                       valid_from=NOW - timedelta(days=200))
    assert a.action == "created"
    assert sm.upsert_fact(client_id="T1", memory_type="risk_profile", key="risk_tolerance", value=" Conservative",
                          valid_from=NOW - timedelta(days=150)).action == "unchanged"
    b = sm.upsert_fact(client_id="T1", memory_type="risk_profile", key="risk_tolerance", value="moderate",
                       valid_from=NOW - timedelta(days=30))
    assert b.action == "updated" and b.previous_id == a.fact_id
    late = sm.upsert_fact(client_id="T1", memory_type="risk_profile", key="risk_tolerance", value="aggressive",
                          valid_from=NOW - timedelta(days=400))
    assert late.action == "historical"
    hist = sm.fact_history("T1", "risk_tolerance")
    assert [h["value"] for h in hist] == ["moderate", "conservative", "aggressive"]
    assert [h["is_active"] for h in hist] == [True, False, False]
    assert hist[0]["version"] == 2 and hist[0]["previous_version_id"] == a.fact_id
    _wait_indexed(db.facts, 3)
    active = sm.search("T1", "risk tolerance", 5)
    assert [f["value"] for f in active] == ["moderate"]
    assert "conservative" in [f["value"] for f in sm.search("T1", "risk tolerance", 5, active_only=False)]
    rel = sm.related_facts(b.fact_id, include_archived=True)
    assert any(r["id"] == a.fact_id and "supersedes" in r["relations"] for r in rel)


def test_procedural_lifecycle_and_suggest(db):
    pm = procedural.ProceduralMemory(db, procedural.ProcedureRules(proven_min_successes=3, proven_min_rate=0.7,
                                                                   refine_after_failures=99))
    pid = db.procedures.insert_one({
        "name": "Calm volatility", "trigger_description": "client anxious after market drop",
        "trigger_embedding": fake_vec("client anxious after market drop"), "steps": ["educate", "call", "review"],
        "steps_embedding": fake_vec("educate call review"), "status": "candidate", "version": 1,
        "success_count": 0, "attempt_count": 0, "failures_since_refine": 0, "confidence": 0.5,
        "source_episode_ids": [], "history": []}).inserted_id
    for i in range(3):
        assert pm.record_execution(str(pid), "T1", f"ep{i}", "success")
    assert not pm.record_execution(str(pid), "T1", "ep0", "success")  # idempotent per episode
    p = pm.get(str(pid))
    assert p["status"] == ProcedureStatus.PROVEN and p["success_count"] == 3 and p["confidence"] == 0.8
    time.sleep(3)  # let the procedures vector index pick up the new document
    sug = pm.suggest("my client is anxious after the market drop", k=1, min_similarity=0.0)
    assert sug and sug[0]["id"] == str(pid)
