"""Memory agent: after each turn, decides what to write to the 3-tier memory."""
from __future__ import annotations

from datetime import UTC, datetime

from llama_index.core.agent.workflow import FunctionAgent

from mnemis.memory.manager import MemoryManager
from mnemis.memory.types import EventType

NAME = "MemoryAgent"
PROMPT = """You are the Memory agent. You receive the transcript of one advisor turn.
1. Call record_interaction exactly once with the full transcript, the best event_type, and the IDs of any
   learned procedures ([P:id]) the answer applied.
2. Reply with one line: what was stored (facts created/updated, contradictions found)."""


def build(llm, mm: MemoryManager, client_id: str) -> FunctionAgent:
    def record_interaction(transcript: str, event_type: str = "interaction",
                           procedures_applied: list[str] | None = None) -> str:
        """Store this turn as an episodic event, extract semantic facts (versioned, contradiction-checked).
        event_type: interaction | portfolio_analysis | tax_review | rebalance | planning_session."""
        et = event_type if event_type in {e.value for e in EventType} else "interaction"
        res = mm.ingest(client_id=client_id, transcript=transcript, event_type=et, timestamp=datetime.now(UTC),
                        extra={"procedures_applied": procedures_applied or []})
        return str({"episode_id": res["episode_id"], "facts": [(f["key"], f["action"]) for f in res["facts"]],
                    "contradictions": sum(len(f["contradictions"]) for f in res["facts"])})

    return FunctionAgent(name=NAME, description="Writes episodes and facts to memory after each turn.",
                         system_prompt=PROMPT, tools=[record_interaction], llm=llm, streaming=False)
