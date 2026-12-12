"""Relationship detection + contradiction checking between a new fact and related existing facts.

One call to the consistency LLM (Fireworks by default) labels each candidate pair with a
relation; `conflicts_with` pairs become contradictions.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from mnemis.llm import get_consistency_llm, llm_json


class PairJudgement(BaseModel):
    candidate_id: str
    relation: Literal["belongs_to", "depends_on", "supports", "conflicts_with", "none"]
    confidence: float = Field(ge=0, le=1)
    explanation: str = Field(description="one short sentence")


class ConsistencyResult(BaseModel):
    judgements: list[PairJudgement]


SYSTEM = (
    "You audit a wealth-management knowledge base for one client. Compare a NEW fact with EXISTING facts.\n"
    "For each existing fact choose exactly one relation (direction is NEW -> EXISTING):\n"
    "- belongs_to: NEW is a detail/component of EXISTING (e.g. a retirement-income target belongs_to a retirement goal)\n"
    "- depends_on: NEW only makes sense given EXISTING (e.g. a 529 plan depends_on having a child)\n"
    "- supports: both point the same direction (e.g. long horizon supports aggressive tolerance)\n"
    "- conflicts_with: both cannot sensibly be true at once, or the client's stated preferences are "
    "inconsistent (e.g. 'risk-averse' vs 'wants 100% stocks'; 'retire at 55' vs 'plans to work until 70')\n"
    "- none: unrelated or merely different topics.\n"
    "A value that is simply an update of the same attribute is NOT a conflict (versioning handles it)."
)


def check(new_fact: dict, candidates: list[dict]) -> ConsistencyResult:
    if not candidates:
        return ConsistencyResult(judgements=[])
    lines = [f"NEW: [{new_fact['memory_type']}/{new_fact['key']}] {new_fact['description']}", "EXISTING:"]
    lines += [f"- id={c['id']} [{c['memory_type']}/{c['key']}] {c['description']}" for c in candidates]
    res = llm_json("\n".join(lines), ConsistencyResult, llm=get_consistency_llm(), system=SYSTEM)
    valid = {c["id"] for c in candidates}
    res.judgements = [j for j in res.judgements if j.candidate_id in valid]
    return res


def check_pair(a: str, b: str) -> PairJudgement:
    """Used by the contradiction eval: judge two free-text facts."""
    res = check({"memory_type": "fact", "key": "a", "description": a},
                [{"id": "b", "memory_type": "fact", "key": "b", "description": b}])
    return res.judgements[0] if res.judgements else PairJudgement(candidate_id="b", relation="none",
                                                                   confidence=0.0, explanation="no output")
