"""LLM-as-judge for client-fact recall.

For each gold fact the judge decides:
  used              -- the answer brings this attribute of the client into play at all
  correct           -- the value it uses/states matches the CURRENT value (semantic equivalence)
  stale_value_used  -- it presents an outdated value as current (mentioning the history is fine)
Plus hallucinated_claims: client-specific claims not supported by the provided memory context.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from mnemis.config import get_settings
from mnemis.llm import get_llm, llm_json


class FactVerdict(BaseModel):
    key: str
    used: bool
    correct: bool
    stale_value_used: bool
    evidence: str = Field(description="short quote from the answer, or '' if not used")


class JudgeOutput(BaseModel):
    verdicts: list[FactVerdict]
    hallucinated_claims: list[str] = Field(default_factory=list)


SYSTEM = (
    "You grade whether a wealth advisor's answer correctly uses specific client facts. Be strict and literal:\n"
    "- used=true only if the answer explicitly reflects that attribute of THIS client (generic advice does not count).\n"
    "- correct=true only if used=true AND the value matches the CURRENT value (paraphrase/equivalent is fine).\n"
    "- stale_value_used=true if the answer treats an OUTDATED value as the client's current situation. Saying it "
    "changed (e.g. 'moved from Illinois to Florida') is NOT stale.\n"
    "- hallucinated_claims: specific client details in the answer that are NOT supported by the MEMORY CONTEXT."
)


def judge(question: str, answer: str, gold_facts: list[dict], context: str = "") -> JudgeOutput:
    facts = "\n".join(
        f"- key={g['key']}: CURRENT = {g['current_value']!r}"
        + (f"; OUTDATED = {g['stale_values']!r}" if g.get("stale_values") else "")
        for g in gold_facts)
    ctx = (f"MEMORY CONTEXT GIVEN TO THE ADVISOR:\n{context[:12000]}\n\n" if context
           else "(No memory context provided: return an empty hallucinated_claims list.)\n\n")
    prompt = (f"QUESTION:\n{question}\n\nGOLD FACTS:\n{facts}\n\n{ctx}"
              f"ANSWER TO GRADE:\n{answer}\n\nReturn one verdict per gold fact key.")
    out = llm_json(prompt, JudgeOutput, llm=get_llm(get_settings().judge_model, max_tokens=2048), system=SYSTEM)
    keys = {g["key"] for g in gold_facts}
    got = {v.key: v for v in out.verdicts if v.key in keys}
    out.verdicts = [got.get(k) or FactVerdict(key=k, used=False, correct=False, stale_value_used=False, evidence="")
                    for k in [g["key"] for g in gold_facts]]
    for v in out.verdicts:  # enforce the definitions
        v.correct = v.correct and v.used
    return out


def recalled(v: FactVerdict) -> bool:
    return v.used and v.correct and not v.stale_value_used
