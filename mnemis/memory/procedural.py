"""Tier 3 -- Procedural memory: strategies learned from episodic outcomes.

Learning loop:
 1. Extract  -- cluster successful episodes by the situation that triggered them
 2. Generalize -- LLM turns a cluster's situations + actions into trigger + ordered steps (candidate)
 3. Test     -- matching past/new episodes that followed the steps are logged as executions
 4. Refine   -- after repeated failures the LLM rewrites the steps (new version, old kept in history)
 5. Confidence -- Beta posterior mean; status candidate -> testing -> proven / retired
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
from bson import ObjectId
from pydantic import BaseModel, Field
from pymongo.database import Database
from pymongo.errors import DuplicateKeyError

from mnemis.db import VECTOR_INDEX
from mnemis.embeddings import embed_document, embed_documents, embed_query
from mnemis.llm import llm_json
from mnemis.memory.types import Outcome, ProcedureStatus


# ---- pure helpers (unit tested) ----------------------------------------------------------
@dataclass(frozen=True)
class ProcedureRules:
    proven_min_successes: int = 15
    proven_min_rate: float = 0.70
    retire_min_attempts: int = 10
    retire_max_rate: float = 0.40
    refine_after_failures: int = 5
    refine_below_rate: float = 0.60


def beta_confidence(successes: int, attempts: int) -> float:
    """Posterior mean of a Beta(1,1) prior: (s+1)/(n+2)."""
    return (successes + 1) / (attempts + 2)


def next_status(successes: int, attempts: int, rules: ProcedureRules = ProcedureRules()) -> ProcedureStatus:
    if attempts == 0:
        return ProcedureStatus.CANDIDATE
    rate = successes / attempts
    if attempts >= rules.retire_min_attempts and rate < rules.retire_max_rate:
        return ProcedureStatus.RETIRED
    if successes >= rules.proven_min_successes and rate >= rules.proven_min_rate:
        return ProcedureStatus.PROVEN
    return ProcedureStatus.TESTING


def should_refine(failures_since_refine: int, successes: int, attempts: int,
                  rules: ProcedureRules = ProcedureRules()) -> bool:
    return (failures_since_refine >= rules.refine_after_failures and attempts > 0
            and successes / attempts < rules.refine_below_rate)


def _unit(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(n == 0, 1, n)


def greedy_cluster(vectors: list[list[float]], threshold: float) -> list[list[int]]:
    """Leader clustering by cosine similarity: each item joins the first centroid >= threshold."""
    if not vectors:
        return []
    m = _unit(np.asarray(vectors, dtype=float))
    clusters: list[list[int]] = []
    centroids: list[np.ndarray] = []
    for i, v in enumerate(m):
        if centroids:
            sims = np.asarray(centroids) @ v
            j = int(np.argmax(sims))
            if sims[j] >= threshold:
                clusters[j].append(i)
                c = m[clusters[j]].mean(axis=0)
                centroids[j] = c / (np.linalg.norm(c) or 1)
                continue
        clusters.append([i])
        centroids.append(v)
    return sorted(clusters, key=len, reverse=True)


def combine(a: list[float], b: list[float]) -> list[float]:
    """Concatenate two unit-normalized vectors; cosine of combined vectors = mean of the two cosines."""
    ua, ub = (np.asarray(x, float) / (np.linalg.norm(x) or 1) for x in (a, b))
    return (np.concatenate([ua, ub]) / np.sqrt(2)).tolist()


def best_match(vec: list[float], triggers: dict[str, list[float]]) -> tuple[str | None, float]:
    """The procedure whose trigger is most similar to `vec`."""
    if not triggers:
        return None, 0.0
    pid = max(triggers, key=lambda k: cosine(vec, triggers[k]))
    return pid, cosine(vec, triggers[pid])


def cosine(a: list[float], b: list[float]) -> float:
    a_, b_ = np.asarray(a, float), np.asarray(b, float)
    return float(a_ @ b_ / ((np.linalg.norm(a_) * np.linalg.norm(b_)) or 1))


# ---- LLM schemas -------------------------------------------------------------------------
class ProcedureDraft(BaseModel):
    name: str = Field(description="short title")
    trigger_description: str = Field(description="one sentence describing the situation this applies to")
    steps: list[str] = Field(description="ordered, short imperative steps")
    applicable_segments: list[str] = Field(default_factory=list, description="client segments it suits, if any")


GEN_SYSTEM = (
    "You distill reusable advisor playbooks from records of successful client interactions. "
    "Find what the advisor consistently did that worked and generalize it. Keep 3-6 steps, ordered."
)
REFINE_SYSTEM = (
    "You improve an advisor playbook. You get the current steps, cases where following them failed, "
    "and cases that succeeded. Rewrite the steps to keep what works and fix what failed."
)


# ---- memory tier -------------------------------------------------------------------------
class ProceduralMemory:
    def __init__(self, db: Database, rules: ProcedureRules = ProcedureRules()):
        self.db = db
        self.procs = db.procedures
        self.execs = db.procedure_executions
        self.episodes = db.episodes
        self.rules = rules

    # 1 + 2: extract and generalize
    def learn(self, *, min_cluster: int = 5, cluster_threshold: float = 0.80,
              match_threshold: float = 0.55, follow_threshold: float = 0.80,
              dedupe_threshold: float = 0.90, max_examples: int = 12) -> list[dict]:
        eps = list(self.episodes.find(
            {"outcome": Outcome.SUCCESS, "situation_embedding": {"$ne": None}, "actions.0": {"$exists": True}},
            {"situation": 1, "actions": 1, "situation_embedding": 1, "client_id": 1}))
        # Cluster on situation AND what the advisor did: situations alone blur together
        # ("I'm worried..." job loss vs. market anxiety); the actions separate the strategies.
        action_vecs = embed_documents([" -> ".join(e["actions"]) for e in eps])
        clusters = greedy_cluster([combine(e["situation_embedding"], a) for e, a in zip(eps, action_vecs)],
                                  cluster_threshold)
        created = []
        existing = list(self.procs.find({}, {"trigger_embedding": 1, "name": 1}))
        for idx in clusters:
            if len(idx) < min_cluster:
                break
            members = [eps[i] for i in idx]
            examples = "\n".join(
                f"- Situation: {e['situation']}\n  Actions: {' -> '.join(e['actions'])}" for e in members[:max_examples])
            draft = llm_json(f"{len(members)} successful cases:\n{examples}", ProcedureDraft, system=GEN_SYSTEM)
            trig = embed_document(draft.trigger_description)
            dup = next((p for p in existing if cosine(p["trigger_embedding"], trig) >= dedupe_threshold), None)
            if dup:
                self.procs.update_one({"_id": dup["_id"]},
                                      {"$addToSet": {"source_episode_ids": {"$each": [str(e["_id"]) for e in members]}}})
                continue
            doc = {
                "name": draft.name, "trigger_description": draft.trigger_description, "trigger_embedding": trig,
                "steps": draft.steps, "steps_embedding": embed_document(" -> ".join(draft.steps)),
                "applicable_segments": draft.applicable_segments, "status": ProcedureStatus.CANDIDATE.value,
                "version": 1, "success_count": 0, "attempt_count": 0, "failures_since_refine": 0,
                "confidence": beta_confidence(0, 0), "source_episode_ids": [str(e["_id"]) for e in members],
                "history": [], "created_at": datetime.now(UTC),
            }
            pid = self.procs.insert_one(doc).inserted_id
            existing.append({"_id": pid, "trigger_embedding": trig, "name": draft.name})
            created.append(str(pid))
        # 3: test against history once all procedures exist (each episode is matched to its best procedure)
        for pid in created:
            self.backfill(pid, match_threshold=match_threshold, follow_threshold=follow_threshold)
        return [self.get(pid) for pid in created]

    def backfill(self, procedure_id: str, *, match_threshold: float = 0.55, follow_threshold: float = 0.80) -> int:
        """Log past episodes as executions of this procedure: the episode's situation must match this procedure
        better than any other live procedure (and clear `match_threshold`), and its actions must follow the steps."""
        p = self.procs.find_one({"_id": ObjectId(procedure_id)})
        triggers = {str(x["_id"]): x["trigger_embedding"] for x in self.procs.find(
            {"status": {"$ne": ProcedureStatus.RETIRED.value}}, {"trigger_embedding": 1})}
        cands = list(self.episodes.find(
            {"outcome": {"$in": [Outcome.SUCCESS, Outcome.FAILURE]}, "situation_embedding": {"$ne": None},
             "actions.0": {"$exists": True}},
            {"situation_embedding": 1, "actions": 1, "outcome": 1, "client_id": 1, "timestamp": 1}))
        matched = []
        for e in cands:
            best, sim = best_match(e["situation_embedding"], triggers)
            if best == procedure_id and sim >= match_threshold:
                matched.append(e)
        if not matched:
            return 0
        action_vecs = embed_documents([" -> ".join(e["actions"]) for e in matched])
        n = 0
        for e, av in sorted(zip(matched, action_vecs), key=lambda x: x[0]["timestamp"]):
            if cosine(av, p["steps_embedding"]) >= follow_threshold:
                if self.record_execution(procedure_id, e["client_id"], str(e["_id"]), e["outcome"],
                                         timestamp=e["timestamp"], allow_refine=False):
                    n += 1
        return n

    # 3 + 4 + 5: executions, refinement, confidence/status
    def record_execution(self, procedure_id: str, client_id: str, episode_id: str | None, outcome: str,
                         timestamp: datetime | None = None, allow_refine: bool = True) -> bool:
        pid = ObjectId(procedure_id)
        client = self.db.clients.find_one({"client_id": client_id}, {"segment": 1}) or {}
        try:
            self.execs.insert_one({"procedure_id": pid, "client_id": client_id, "episode_id": episode_id,
                                   "segment": client.get("segment"), "outcome": str(outcome),
                                   "timestamp": timestamp or datetime.now(UTC)})
        except DuplicateKeyError:
            return False
        if outcome not in (Outcome.SUCCESS, Outcome.FAILURE):
            return True
        win = outcome == Outcome.SUCCESS
        p = self.procs.find_one_and_update(
            {"_id": pid},
            {"$inc": {"attempt_count": 1, "success_count": int(win), "failures_since_refine": int(not win)}},
            return_document=True)
        s, n = p["success_count"], p["attempt_count"]
        self.procs.update_one({"_id": pid}, {"$set": {"confidence": beta_confidence(s, n),
                                                       "status": next_status(s, n, self.rules).value}})
        if allow_refine and should_refine(p["failures_since_refine"], s, n, self.rules):
            self.refine(procedure_id)
        return True

    def refine(self, procedure_id: str, max_examples: int = 8) -> dict:
        pid = ObjectId(procedure_id)
        p = self.procs.find_one({"_id": pid})
        ex = list(self.execs.find({"procedure_id": pid, "episode_id": {"$ne": None}}).sort("timestamp", -1).limit(60))
        eps = {str(e["_id"]): e for e in self.episodes.find(
            {"_id": {"$in": [ObjectId(x["episode_id"]) for x in ex]}}, {"situation": 1, "actions": 1, "summary": 1})}
        fmt = lambda xs: "\n".join(f"- {eps[x['episode_id']]['summary']}" for x in xs if x["episode_id"] in eps)  # noqa: E731
        fails = [x for x in ex if x["outcome"] == Outcome.FAILURE][:max_examples]
        wins = [x for x in ex if x["outcome"] == Outcome.SUCCESS][:max_examples]
        prompt = (f"Playbook: {p['name']}\nTrigger: {p['trigger_description']}\nSteps:\n"
                  + "\n".join(f"{i + 1}. {s}" for i, s in enumerate(p["steps"]))
                  + f"\n\nFailed cases:\n{fmt(fails)}\n\nSuccessful cases:\n{fmt(wins)}")
        draft = llm_json(prompt, ProcedureDraft, system=REFINE_SYSTEM)
        snapshot = {k: p[k] for k in ("version", "steps", "success_count", "attempt_count", "status")}
        snapshot["retired_at"] = datetime.now(UTC)
        self.procs.update_one({"_id": pid}, {
            "$push": {"history": snapshot},
            "$set": {"steps": draft.steps, "steps_embedding": embed_document(" -> ".join(draft.steps)),
                     "version": p["version"] + 1, "success_count": 0, "attempt_count": 0,
                     "failures_since_refine": 0, "confidence": beta_confidence(0, 0),
                     "status": ProcedureStatus.TESTING.value},
        })
        return self.get(procedure_id)

    # recommendations
    def suggest(self, situation: str, k: int = 3, segment: str | None = None,
                min_similarity: float = 0.55) -> list[dict]:
        pipeline = [
            {"$vectorSearch": {"index": VECTOR_INDEX, "path": "trigger_embedding", "queryVector": embed_query(situation),
                               "numCandidates": 100, "limit": k * 3,
                               "filter": {"status": {"$in": [ProcedureStatus.CANDIDATE.value, ProcedureStatus.TESTING.value,
                                                             ProcedureStatus.PROVEN.value]}}}},
            {"$project": {"trigger_embedding": 0, "steps_embedding": 0, "history": 0}},
            {"$addFields": {"similarity": {"$meta": "vectorSearchScore"}}},
        ]
        out = []
        for p in self.procs.aggregate(pipeline):
            if p["similarity"] < min_similarity:
                continue
            p = self._public(p)
            p["score"] = p["similarity"] * p["confidence"]
            p["segment_success_rates"] = self.segment_rates(p["id"])
            if segment and segment in p["segment_success_rates"]:
                p["score"] *= 0.5 + p["segment_success_rates"][segment]["rate"]
            out.append(p)
        return sorted(out, key=lambda x: x["score"], reverse=True)[:k]

    def segment_rates(self, procedure_id: str) -> dict[str, dict[str, Any]]:
        rows = self.execs.aggregate([
            {"$match": {"procedure_id": ObjectId(procedure_id), "outcome": {"$in": ["success", "failure"]}}},
            {"$group": {"_id": "$segment", "n": {"$sum": 1}, "s": {"$sum": {"$cond": [{"$eq": ["$outcome", "success"]}, 1, 0]}}}},
        ])
        return {str(r["_id"]): {"attempts": r["n"], "rate": r["s"] / r["n"]} for r in rows}

    def list(self, status: str | None = None) -> list[dict]:
        q = {"status": status} if status else {}
        return [self._public(p) for p in self.procs.find(q, {"trigger_embedding": 0, "steps_embedding": 0})
                .sort("confidence", -1)]

    def get(self, procedure_id: str) -> dict | None:
        p = self.procs.find_one({"_id": ObjectId(procedure_id)}, {"trigger_embedding": 0, "steps_embedding": 0})
        return self._public(p) if p else None

    @staticmethod
    def _public(d: dict) -> dict:
        d = dict(d)
        d["id"] = str(d.pop("_id"))
        return d
