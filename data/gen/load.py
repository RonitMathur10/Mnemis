"""Load generated data into MongoDB.

    python -m data.gen.load clients          # clients.jsonl -> clients collection
    python -m data.gen.load strategies       # strategy episodes -> episodic memory (no LLM: uses generator labels)
    python -m data.gen.load strategies --llm-analysis   # LLM extracts situation/actions instead (~250 calls)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from data.gen.common import read_jsonl
from mnemis.db import ensure_indexes, get_db
from mnemis.memory.extraction import EpisodeAnalysis
from mnemis.memory.manager import MemoryManager


def labeled_analysis(r: dict) -> EpisodeAnalysis:
    """Build the episode analysis from the generator's ground truth (free; no LLM call)."""
    lines = r["transcript"].splitlines()
    situation = lines[0].split(":", 1)[1].strip() if lines and ":" in lines[0] else r["situation_key"]
    ok = r["outcome"] == "success"
    return EpisodeAnalysis(
        summary=f"{situation} Advisor plan: {'; '.join(r['true_actions'])}. Outcome: {'success' if ok else 'poor'}.",
        importance=0.6, emotional_valence=0.4 if ok else -0.5,
        tags=[r["situation_key"].replace("_", " "), "client concern"], situation=situation,
        actions=r["true_actions"], facts=[])


def load_clients(db_name: str | None = None) -> None:
    db = get_db(db_name)
    rows = read_jsonl("clients.jsonl")
    db.clients.delete_many({"client_id": {"$in": [r["client_id"] for r in rows]}})
    db.clients.insert_many(rows)
    print(f"loaded {len(rows)} clients")


def load_strategies(db_name: str | None, workers: int, extract_facts: bool, llm_analysis: bool = False) -> None:
    mm = MemoryManager(get_db(db_name))
    rows = read_jsonl("strategy_episodes.jsonl")
    done = set(mm.db.episodes.distinct("source_ref", {"source_ref": {"$regex": "^strategy:"}}))

    def one(ix_row):
        i, r = ix_row
        ref = f"strategy:{i}"
        if ref in done:
            return
        mm.ingest(client_id=r["client_id"], transcript=r["transcript"], event_type=r["event_type"],
                  timestamp=datetime.fromisoformat(r["timestamp"]), outcome=r["outcome"],
                  extract_facts=extract_facts and llm_analysis, analyze_facts=False,
                  analysis=None if llm_analysis else labeled_analysis(r),
                  extra={"source_ref": ref, "situation_key": r["situation_key"]})

    with ThreadPoolExecutor(workers) as ex:
        for n, _ in enumerate(ex.map(one, enumerate(rows)), 1):
            if n % 25 == 0:
                print(f"  {n}/{len(rows)}")
    print(f"loaded {len(rows)} strategy episodes")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["clients", "strategies"])
    ap.add_argument("--db", default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--extract-facts", action="store_true")
    ap.add_argument("--llm-analysis", action="store_true", help="strategies: analyze each episode with the LLM")
    a = ap.parse_args()
    ensure_indexes(get_db(a.db))
    if a.what == "clients":
        load_clients(a.db)
    else:
        load_strategies(a.db, a.workers, a.extract_facts, a.llm_analysis)
