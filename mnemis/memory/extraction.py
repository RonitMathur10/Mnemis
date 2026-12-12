"""LLM analysis of an episode: enrichment (summary, importance, valence, tags, situation, actions)
plus typed fact extraction for semantic memory -- one call per episode."""
from __future__ import annotations

import json

from pydantic import BaseModel, Field

from mnemis.llm import llm_json
from mnemis.memory.types import CANONICAL_KEYS, MemoryType


class ExtractedFact(BaseModel):
    memory_type: MemoryType
    key: str = Field(description="snake_case key; reuse a canonical key when one fits")
    value: str | float | int | bool | list[str] = Field(description="normalized value")
    description: str = Field(description="one natural-language sentence stating the fact about the client")
    confidence: float = Field(ge=0, le=1)


class EpisodeAnalysis(BaseModel):
    summary: str = Field(description="2-3 sentence summary of what happened, who said what, and decisions")
    importance: float = Field(ge=0, le=1, description="how much this should matter for future advice")
    emotional_valence: float = Field(ge=-1, le=1, description="client's emotional tone, -1 very negative .. 1 very positive")
    tags: list[str] = Field(description="3-8 short lowercase tags")
    situation: str = Field(description="one sentence: the client situation/trigger that prompted this interaction")
    actions: list[str] = Field(description="ordered advisor actions taken, short imperative phrases")
    facts: list[ExtractedFact] = Field(default_factory=list, description="durable client facts stated or confirmed")


SYSTEM = (
    "You maintain the memory of a wealth advisory firm. Analyze one client event. "
    "Only extract facts about the client that are durable and useful for future advice "
    "(profile, goals, risk, philosophy, taxes, communication preferences, regulatory constraints). "
    "Extract a fact ONLY if the client explicitly states it (or explicitly confirms it when the advisor asks). "
    "Never infer preferences from pleasantries, tone, small talk, or general market discussion -- "
    "e.g. 'thanks for keeping me in the loop' is NOT a contact-frequency preference. "
    "If a fact updates an earlier one, extract the NEW value with the SAME key. "
    "Use plain-language values (e.g. 'video call', not 'video_call'). When unsure, extract nothing."
)


def _keys_hint(existing_keys: list[str] | None) -> str:
    canon = {mt.value: keys for mt, keys in CANONICAL_KEYS.items()}
    hint = "Canonical keys by memory_type:\n" + json.dumps(canon)
    if existing_keys:
        hint += "\nKeys already stored for this client (reuse when the topic matches): " + ", ".join(sorted(existing_keys))
    return hint


def analyze_episode(transcript: str, event_type: str, existing_keys: list[str] | None = None,
                    extract_facts: bool = True) -> EpisodeAnalysis:
    prompt = (
        f"Event type: {event_type}\n\n{_keys_hint(existing_keys)}\n\n"
        f"{'' if extract_facts else 'Return an empty facts list.'}\n"
        f"Event transcript:\n<<<\n{transcript}\n>>>"
    )
    return llm_json(prompt, EpisodeAnalysis, system=SYSTEM)


def describe_fact(memory_type: str, key: str, value) -> str:
    """Deterministic fallback description for structured facts."""
    v = ", ".join(map(str, value)) if isinstance(value, list) else value
    return f"Client {key.replace('_', ' ')} ({memory_type.replace('_', ' ')}): {v}."
