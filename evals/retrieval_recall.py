"""recall@k over the 10K+ client-record index.

    python -m evals.retrieval_recall --k 5                          # default model, rerank on
    python -m evals.retrieval_recall --k 5 --compare                # finance-2 vs 3.5, rerank on/off
    python -m evals.retrieval_recall --k 5 --client-filter          # restrict search to the named client

recall@k = fraction of queries whose gold record is among the top-k unique records. Also MRR@k, latency.
"""
from __future__ import annotations

import argparse
import time

from data.gen.common import read_jsonl
from evals.common import md_table, percentile, save_run
from mnemis.retrieval.index import DEFAULT_CHUNK
from mnemis.retrieval.pipeline import RecordRetriever


def evaluate(queries: list[dict], k: int, model: str | None, rerank: bool, chunk: int, client_filter: bool,
             candidates: int) -> dict:
    ret = RecordRetriever(model=model, chunk_size=chunk, rerank=rerank, candidates=candidates)
    hits, rr, lat, misses = 0, 0.0, [], []
    for q in queries:
        t = time.perf_counter()
        res = ret.retrieve(q["query"], k, client_id=q["client_id"] if client_filter else None)
        lat.append((time.perf_counter() - t) * 1000)
        ids = [r["record_id"] for r in res]
        if q["gold_record_id"] in ids:
            hits += 1
            rr += 1 / (ids.index(q["gold_record_id"]) + 1)
        else:
            misses.append({"query": q["query"], "gold": q["gold_record_id"], "got": ids[:3]})
    n = len(queries)
    return {"model": model or "default", "rerank": rerank, "chunk": chunk, "client_filter": client_filter,
            "n": n, f"recall@{k}": hits / n, f"mrr@{k}": rr / n, "p50_ms": percentile(lat, .5),
            "p95_ms": percentile(lat, .95), "misses": misses[:15]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--model", default=None)
    ap.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK)
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--client-filter", action="store_true")
    ap.add_argument("--candidates", type=int, default=40)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--compare", action="store_true", help="voyage-finance-2 vs voyage-3.5, each with/without rerank")
    a = ap.parse_args()
    qs = read_jsonl("retrieval_queries.jsonl")[: a.limit]
    if a.compare:
        grid = [(m, rr) for m in ("voyage-finance-2", "voyage-3.5") for rr in (False, True)]
    else:
        grid = [(a.model, not a.no_rerank)]
    results = []
    for model, rr in grid:
        res = evaluate(qs, a.k, model, rr, a.chunk_size, a.client_filter, a.candidates)
        print(f"{res['model']:>18} rerank={rr!s:5} recall@{a.k}={res[f'recall@{a.k}']:.3f} "
              f"mrr={res[f'mrr@{a.k}']:.3f} p50={res['p50_ms']:.0f}ms")
        results.append(res)
    rows = [[r["model"], r["rerank"], r["chunk"], r["client_filter"], r["n"], r[f"recall@{a.k}"], r[f"mrr@{a.k}"],
             round(r["p50_ms"]), round(r["p95_ms"])] for r in results]
    md = (f"# Retrieval recall@{a.k}\n\n{len(qs)} held-out queries over the client-record index.\n\n"
          + md_table(["model", "rerank", "chunk", "client_filter", "n", f"recall@{a.k}", f"mrr@{a.k}", "p50 ms", "p95 ms"], rows)
          + "\n\n## Sample misses (last config)\n" + "\n".join(f"- {m['query']} (gold {m['gold']}, got {m['got']})"
                                                             for m in results[-1]["misses"]))
    save_run("retrieval_recall", {"results": [{k: v for k, v in r.items() if k != "misses"} for r in results]}, md)
