"""Agent tools: deterministic finance math + memory access bound to one client."""
from __future__ import annotations

import json
import re
from datetime import UTC, datetime

from mnemis.memory.manager import MemoryManager

# ---- deterministic finance math (unit tested) -----------------------------------------


def future_value(present_value: float, annual_contribution: float, annual_return: float, years: float) -> float:
    """Future value of a balance plus end-of-year contributions at a fixed annual return."""
    r, n = annual_return, years
    if r == 0:
        return present_value + annual_contribution * n
    return present_value * (1 + r) ** n + annual_contribution * (((1 + r) ** n - 1) / r)


def required_annual_savings(target: float, current: float, annual_return: float, years: float) -> float:
    """Annual contribution needed to reach `target` from `current` in `years`."""
    if years <= 0:
        return max(target - current, 0.0)
    r = annual_return
    gap = target - current * (1 + r) ** years
    if gap <= 0:
        return 0.0
    return gap / years if r == 0 else gap * r / ((1 + r) ** years - 1)


def retirement_nest_egg(annual_income_needed: float, withdrawal_rate: float = 0.04) -> float:
    """Portfolio size that supports `annual_income_needed` at a sustainable withdrawal rate."""
    return annual_income_needed / withdrawal_rate


def allocation_drift(holdings: dict[str, float], target: dict[str, float]) -> dict[str, dict[str, float]]:
    """Per asset class: current weight, target weight, drift (current - target) in percentage points."""
    total = sum(holdings.values()) or 1.0
    classes = set(holdings) | set(target)
    return {c: {"current_pct": round(100 * holdings.get(c, 0) / total, 2),
                "target_pct": round(100 * target.get(c, 0), 2),
                "drift_pp": round(100 * holdings.get(c, 0) / total - 100 * target.get(c, 0), 2)}
            for c in sorted(classes)}


def rebalance_trades(holdings: dict[str, float], target: dict[str, float]) -> dict[str, float]:
    """Dollar trades (+buy / -sell) per asset class to hit the target weights."""
    total = sum(holdings.values())
    return {c: round(target.get(c, 0) * total - holdings.get(c, 0), 2) for c in sorted(set(holdings) | set(target))}


CITATION_RE = re.compile(r"\[(F|E|P|R):([A-Za-z0-9_\-]+)\]")


def extract_citations(text: str) -> list[str]:
    return sorted({f"{k}:{v}" for k, v in CITATION_RE.findall(text)})


# ---- client-bound tool sets -----------------------------------------------------------


def _j(x) -> str:
    return json.dumps(x, default=str)[:12000]


def client_tools(mm: MemoryManager, client_id: str) -> dict[str, callable]:
    """Memory/profile tools closed over a client. Names and docstrings become the tool schema."""

    def get_client_profile() -> str:
        """Structured profile for the client: demographics, accounts, holdings by asset class, target allocation, segment."""
        doc = mm.db.clients.find_one({"client_id": client_id}, {"_id": 0}) or {}
        return _j(doc)

    def search_client_facts(query: str) -> str:
        """Semantic memory: current (active) facts about the client relevant to `query`. Cite as [F:id]."""
        return _j([{"id": f["id"], "type": f["memory_type"], "key": f["key"], "fact": f["description"],
                    "since": f.get("valid_from"), "confidence": f.get("confidence")}
                   for f in mm.semantic.search(client_id, query, 8)])

    def fact_history(key: str) -> str:
        """All versions of one fact key (e.g. 'risk_tolerance'), newest first, to see how it changed."""
        return _j([{"id": f["id"], "value": f["value"], "active": f["is_active"], "from": f.get("valid_from"),
                    "to": f.get("valid_to")} for f in mm.semantic.fact_history(client_id, key)])

    def search_past_events(query: str) -> str:
        """Episodic memory: past interactions/analyses/market events relevant to `query`, recency-weighted. Cite as [E:id]."""
        return _j([{"id": e["id"], "date": e["timestamp"], "type": e["event_type"], "summary": e["summary"],
                    "valence": e.get("emotional_valence"), "outcome": e.get("outcome")}
                   for e in mm.episodic.search(client_id, query, 5)])

    def events_in_window(window: str) -> str:
        """Episodic temporal query, e.g. window='last 3 months' or '6m'. Returns events in date order."""
        return _j([{"id": e["id"], "date": e["timestamp"], "type": e["event_type"], "summary": e["summary"]}
                   for e in mm.episodic.events_since(client_id, window)])

    def search_client_records(query: str) -> str:
        """Client documents (meeting notes, statements, plan memos, KYC). Cite as [R:record_id]."""
        return _j([{"record_id": r["record_id"], "date": r["date"], "type": r["record_type"], "text": r["text"][:1200]}
                   for r in mm.records.retrieve(query, 5, client_id=client_id)])

    def suggest_procedures(situation: str) -> str:
        """Procedural memory: learned playbooks that fit `situation`, with success rates. Cite as [P:id]."""
        seg = (mm.db.clients.find_one({"client_id": client_id}, {"segment": 1}) or {}).get("segment")
        return _j([{"id": p["id"], "name": p["name"], "status": p["status"], "confidence": p["confidence"],
                    "steps": p["steps"], "success": f"{p['success_count']}/{p['attempt_count']}"}
                   for p in mm.procedural.suggest(situation, 3, segment=seg)])

    def open_contradictions() -> str:
        """Unresolved contradictions in what we know about the client."""
        return _j(mm.semantic.open_contradictions(client_id))

    def portfolio_drift() -> str:
        """Current vs target allocation per asset class (percentage-point drift) and rebalancing trades."""
        doc = mm.db.clients.find_one({"client_id": client_id}, {"holdings": 1, "target_allocation": 1}) or {}
        h, t = doc.get("holdings", {}), doc.get("target_allocation", {})
        return _j({"drift": allocation_drift(h, t), "trades": rebalance_trades(h, t)})

    return {f.__name__: f for f in (get_client_profile, search_client_facts, fact_history, search_past_events,
                                    events_in_window, search_client_records, suggest_procedures,
                                    open_contradictions, portfolio_drift)}


def math_tools() -> list:
    return [future_value, required_annual_savings, retirement_nest_egg]


def today() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")
