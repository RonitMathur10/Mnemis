"""FastAPI backend. Run: uv run uvicorn mnemis.api.main:app --reload   (UI at /docs)"""
from __future__ import annotations

import subprocess
import sys
from contextlib import asynccontextmanager
from datetime import UTC, datetime

from bson.errors import InvalidId
from fastapi import BackgroundTasks, FastAPI, HTTPException

from mnemis.agents.orchestrator import AdvisorService
from mnemis.api.schemas import ChatRequest, EvalRequest, EventIn, ExecutionIn, OutcomeIn, RetrieveRequest
from mnemis.config import ROOT
from mnemis.db import ensure_indexes, get_db, ping
from mnemis.memory.manager import MemoryManager
from mnemis.memory.types import Outcome


@asynccontextmanager
async def lifespan(app: FastAPI):
    if ping():
        ensure_indexes()
    app.state.mm = MemoryManager()
    app.state.advisor = AdvisorService(app.state.mm)
    yield


app = FastAPI(title="Mnemis — Wealth Advisor", version="0.1.0", lifespan=lifespan)


def mm() -> MemoryManager:
    return app.state.mm


@app.exception_handler(InvalidId)
async def _bad_id(_, exc):  # noqa: ANN001
    from fastapi.responses import JSONResponse
    return JSONResponse(status_code=400, content={"detail": f"invalid id: {exc}"})


@app.get("/health")
def health():
    return {"mongo": ping()}


# ---- chat --------------------------------------------------------------------------------
@app.post("/clients/{client_id}/chat")
async def chat(client_id: str, req: ChatRequest):
    return await app.state.advisor.chat(client_id, req.message, req.recall, req.write_memory)


@app.get("/clients/{client_id}")
def client(client_id: str):
    doc = get_db().clients.find_one({"client_id": client_id}, {"_id": 0})
    if not doc:
        raise HTTPException(404, "client not found")
    return doc


# ---- episodic ----------------------------------------------------------------------------
@app.post("/clients/{client_id}/events")
def add_event(client_id: str, ev: EventIn):
    return mm().ingest(client_id=client_id, transcript=ev.transcript, event_type=ev.event_type, outcome=ev.outcome)


@app.get("/clients/{client_id}/timeline")
def timeline(client_id: str):
    return mm().episodic.timeline(client_id)


@app.get("/clients/{client_id}/events")
def events(client_id: str, since: str | None = None, q: str | None = None, k: int = 5):
    if q:
        return mm().episodic.search(client_id, q, k)
    if since:
        try:
            return mm().episodic.events_since(client_id, since)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
    return mm().episodic.timeline(client_id)


@app.post("/episodes/{episode_id}/outcome")
def set_outcome(episode_id: str, body: OutcomeIn):
    """Set an episode's outcome; logs an execution for every procedure the episode applied."""
    ep = mm().episodic.get(episode_id)
    if not ep:
        raise HTTPException(404, "episode not found")
    mm().episodic.set_outcome(episode_id, body.outcome)
    logged = [pid for pid in ep.get("procedures_applied", [])
              if mm().procedural.record_execution(pid, ep["client_id"], episode_id, body.outcome)]
    return {"episode_id": episode_id, "outcome": body.outcome, "executions_logged": logged}


# ---- semantic ----------------------------------------------------------------------------
@app.get("/clients/{client_id}/facts")
def facts(client_id: str, q: str | None = None, include_archived: bool = False):
    if q:
        return mm().semantic.search(client_id, q, 10, active_only=not include_archived)
    return mm().semantic.active_facts(client_id)


@app.get("/facts/{fact_id}/history")
def fact_history(fact_id: str):
    return mm().semantic.history_for_fact(fact_id)


@app.get("/facts/{fact_id}/related")
def related(fact_id: str, depth: int = 1):
    return mm().semantic.related_facts(fact_id, depth)


@app.get("/clients/{client_id}/contradictions")
def contradictions(client_id: str):
    return mm().semantic.open_contradictions(client_id)


@app.get("/clients/{client_id}/memory")
def memory(client_id: str, q: str = "overall financial picture"):
    return mm().recall(client_id, q).to_dict()


# ---- procedural --------------------------------------------------------------------------
@app.get("/procedures")
def procedures(status: str | None = None):
    return mm().procedural.list(status)


@app.post("/procedures/learn")
def learn(min_cluster: int = 5):
    return mm().procedural.learn(min_cluster=min_cluster)


@app.get("/procedures/suggest")
def suggest(situation: str, k: int = 3):
    return mm().procedural.suggest(situation, k)


@app.post("/procedures/{procedure_id}/executions")
def execution(procedure_id: str, body: ExecutionIn):
    ok = mm().procedural.record_execution(procedure_id, body.client_id, body.episode_id, body.outcome)
    return {"recorded": ok, "procedure": mm().procedural.get(procedure_id)}


# ---- retrieval + evals -------------------------------------------------------------------
@app.post("/retrieve")
def retrieve(req: RetrieveRequest):
    return mm().records.retrieve(req.query, req.k, client_id=req.client_id)


@app.post("/eval/run")
def run_eval(req: EvalRequest, bg: BackgroundTasks):
    """Runs an eval script in the background; results land in evals/reports and the eval_runs collection."""
    started = datetime.now(UTC)
    bg.add_task(subprocess.run, [sys.executable, "-m", f"evals.{req.eval}", *req.args], cwd=ROOT, check=False)
    return {"started": started, "eval": req.eval, "args": req.args}


@app.get("/eval/runs")
def eval_runs(limit: int = 10):
    return [{**r, "_id": str(r["_id"])} for r in get_db().eval_runs.find().sort("created_at", -1).limit(limit)]


@app.post("/market/events")
def market_event(ev: EventIn):
    return mm().ingest(client_id=None, transcript=ev.transcript, event_type="market_event", outcome=Outcome.NEUTRAL)
