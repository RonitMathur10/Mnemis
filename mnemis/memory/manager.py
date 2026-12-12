"""MemoryManager: the single entry point agents use to read/write the 3-tier memory."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime

from pymongo.database import Database

from mnemis.db import get_db
from mnemis.embeddings import rerank
from mnemis.memory.episodic import EpisodicMemory
from mnemis.memory.extraction import EpisodeAnalysis, analyze_episode
from mnemis.memory.procedural import ProceduralMemory
from mnemis.memory.semantic import SemanticMemory
from mnemis.memory.types import MARKET, Outcome, RecallConfig


def _d(ts) -> str:
    return ts.strftime("%Y-%m-%d") if isinstance(ts, datetime) else str(ts or "")[:10]


@dataclass
class ContextBundle:
    client_id: str
    query: str
    events: list[dict] = field(default_factory=list)
    facts: list[dict] = field(default_factory=list)
    procedures: list[dict] = field(default_factory=list)
    records: list[dict] = field(default_factory=list)
    contradictions: list[dict] = field(default_factory=list)
    config: str = "default"

    def render(self, episodic_text: str = "summary", max_transcript_chars: int = 1500) -> str:
        """Plain-text context with citation IDs: [F:..] facts, [E:..] events, [P:..] procedures, [R:..] records."""
        parts: list[str] = []
        if self.facts:
            parts.append("## Known client facts")
            parts += [f"[F:{f['id']}] {f['description']} (recorded {_d(f.get('valid_from'))})" for f in self.facts]
        if self.events:
            parts.append("## Relevant past events (most relevant first)")
            for e in self.events:
                who = "MARKET" if e.get("client_id") == MARKET else e.get("event_type", "")
                body = (e.get("transcript", "")[:max_transcript_chars] if episodic_text == "transcript"
                        else e.get("summary", ""))
                parts.append(f"[E:{e['id']}] {_d(e.get('timestamp'))} {who}: {body}")
        if self.contradictions:
            parts.append("## Open contradictions to resolve with the client")
            parts += [f"- {c['explanation']} (facts: {', '.join(f['id'] for f in c['facts'])})" for c in self.contradictions]
        if self.procedures:
            parts.append("## Suggested procedures (learned playbooks)")
            for p in self.procedures:
                parts.append(f"[P:{p['id']}] {p['name']} — status {p['status']}, confidence {p['confidence']:.2f}, "
                             f"{p['success_count']}/{p['attempt_count']} successes. Steps: " + " -> ".join(p["steps"]))
        if self.records:
            parts.append("## Client records")
            parts += [f"[R:{r['record_id']}] {r['date']} {r['record_type']}: {r['text'][:800]}" for r in self.records]
        return "\n".join(parts) if parts else "(no stored memory for this client)"

    def to_dict(self) -> dict:
        return asdict(self)


class MemoryManager:
    def __init__(self, db: Database | None = None):
        self.db = db if db is not None else get_db()
        self.episodic = EpisodicMemory(self.db)
        self.semantic = SemanticMemory(self.db)
        self.procedural = ProceduralMemory(self.db)
        self._records = None

    @property
    def records(self):
        if self._records is None:
            from mnemis.retrieval.pipeline import default_retriever
            self._records = default_retriever()
        return self._records

    # ---- write -------------------------------------------------------------------------
    def ingest(self, *, client_id: str | None, transcript: str, event_type: str,
               timestamp: datetime | None = None, outcome: str = Outcome.PENDING,
               extract_facts: bool = True, analyze_facts: bool = True,
               analysis: EpisodeAnalysis | None = None, extra: dict | None = None) -> dict:
        """Record an episode, then extract facts into semantic memory (versioning + graph + consistency)."""
        timestamp = timestamp or datetime.now(UTC)
        cid = client_id or MARKET
        if analysis is None:
            keys = self.semantic.keys_for(cid) if extract_facts and client_id else None
            analysis = analyze_episode(transcript, event_type, keys, extract_facts=extract_facts and bool(client_id))
        eid = self.episodic.record(client_id=cid, event_type=event_type, transcript=transcript, analysis=analysis,
                                   timestamp=timestamp, outcome=outcome, extra=extra)
        fact_results = []
        if extract_facts and client_id:
            for f in analysis.facts:
                r = self.semantic.upsert_fact(client_id=client_id, memory_type=f.memory_type.value, key=f.key,
                                              value=f.value, description=f.description, confidence=f.confidence,
                                              source_episode_ids=[eid], valid_from=timestamp, analyze=analyze_facts)
                fact_results.append({"key": f.key, "action": r.action, "fact_id": r.fact_id,
                                     "contradictions": r.contradictions})
        return {"episode_id": eid, "summary": analysis.summary, "facts": fact_results,
                "situation": analysis.situation, "actions": analysis.actions}

    # ---- read --------------------------------------------------------------------------
    def recall(self, client_id: str, query: str, cfg: RecallConfig | None = None,
               now: datetime | None = None) -> ContextBundle:
        cfg = cfg or RecallConfig()
        b = ContextBundle(client_id=client_id, query=query, config=cfg.name)
        ek = cfg.rerank_candidates if cfg.use_rerank else cfg.episodic_k
        fk = cfg.rerank_candidates if cfg.use_rerank else cfg.semantic_k
        if cfg.use_episodic:
            b.events = self.episodic.search(client_id, query, ek, use_decay=cfg.use_decay, decay_mode=cfg.decay_mode,
                                            decay_days=cfg.decay_days, include_market=cfg.include_market_events,
                                            now=now)
        if cfg.use_semantic:
            b.facts = self.semantic.search(client_id, query, fk, active_only=cfg.active_only)
            if cfg.use_graph:
                seen = {f["id"] for f in b.facts}
                for f in list(b.facts[:5]):
                    for r in self.semantic.related_facts(f["id"], cfg.graph_depth, include_archived=not cfg.active_only):
                        if r["id"] not in seen:
                            seen.add(r["id"])
                            b.facts.append(r)
        if cfg.use_rerank:
            self._rerank(b, cfg)
        if cfg.use_semantic and cfg.include_profile_snapshot:
            seen = {f["id"] for f in b.facts}
            b.facts += [f for f in self.semantic.active_facts(client_id) if f["id"] not in seen]
        if cfg.use_semantic:
            b.contradictions = self.semantic.open_contradictions(client_id)
        if cfg.use_procedural:
            seg = (self.db.clients.find_one({"client_id": client_id}, {"segment": 1}) or {}).get("segment")
            b.procedures = self.procedural.suggest(query, cfg.procedural_k, segment=seg)
        if cfg.use_records:
            b.records = self.records.retrieve(query, cfg.records_k, client_id=client_id)
        return b

    def _rerank(self, b: ContextBundle, cfg: RecallConfig) -> None:
        items = [("F", f, f["description"]) for f in b.facts]
        items += [("E", e, f"{_d(e.get('timestamp'))}: {e.get('summary', '')}") for e in b.events]
        if not items:
            return
        ranked = rerank(b.query, [t for _, _, t in items], cfg.rerank_top_n)
        keep = [items[i] for i, _ in ranked]
        b.facts = [x for kind, x, _ in keep if kind == "F"]
        b.events = [x for kind, x, _ in keep if kind == "E"]
