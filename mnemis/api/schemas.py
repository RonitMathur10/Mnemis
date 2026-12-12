from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from mnemis.memory.types import RecallConfig


class ChatRequest(BaseModel):
    message: str
    write_memory: bool = True
    recall: RecallConfig | None = None


class EventIn(BaseModel):
    transcript: str
    event_type: str = "interaction"
    outcome: Literal["success", "failure", "neutral", "pending"] = "pending"


class OutcomeIn(BaseModel):
    outcome: Literal["success", "failure", "neutral"]


class ExecutionIn(BaseModel):
    client_id: str
    episode_id: str | None = None
    outcome: Literal["success", "failure", "neutral", "pending"]


class RetrieveRequest(BaseModel):
    query: str
    k: int = 5
    client_id: str | None = None


class EvalRequest(BaseModel):
    eval: Literal["retrieval_recall", "fact_recall"]
    args: list[str] = []
