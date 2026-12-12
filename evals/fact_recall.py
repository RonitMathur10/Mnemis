"""Client-fact recall eval (LLM-as-judge) used to tune context retrieval.

    python -m evals.fact_recall --prepare                     # replay episodes into the eval DB (once)
    python -m evals.fact_recall --all                         # every config in configs.yaml (ablation table)
    python -m evals.fact_recall --sweep                       # small tune on the dev split, report on test
    python -m evals.fact_recall --config baseline --limit 6   # cheap smoke run

recall = gold facts the answer uses with the CURRENT value (and not a stale one) / gold facts
"""
from __future__ import annotations

import argparse
import asyncio
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import yaml

from data.gen.common import REF_DATE, read_jsonl
from evals.common import md_table, save_run
from evals.judge import judge, recalled
from mnemis.agents.orchestrator import direct_answer
from mnemis.db import ensure_indexes, get_db
from mnemis.memory.manager import MemoryManager
from mnemis.memory.types import RecallConfig

EVAL_DB = "mnemis_eval"
CONFIGS = Path(__file__).parent / "configs.yaml"


def load_configs() -> dict[str, RecallConfig]:
    raw = yaml.safe_load(CONFIGS.read_text())
    return {name: RecallConfig(name=name, **(v or {})) for name, v in raw.items()}


# ---- prepare -----------------------------------------------------------------------------
def prepare(limit_clients: int | None, workers: int, with_consistency: bool = False) -> None:
    db = get_db(EVAL_DB)
    ensure_indexes(db)
    mm = MemoryManager(db)
    clients = read_jsonl("fact_recall_clients.jsonl")[:limit_clients]
    ids = {c["client_id"] for c in clients}
    for c in clients:
        db.clients.update_one({"client_id": c["client_id"]}, {"$set": c}, upsert=True)
    by_client = defaultdict(list)
    for e in read_jsonl("fact_recall_episodes.jsonl"):
        if e["client_id"] in ids:
            by_client[e["client_id"]].append(e)
    done = set(db.episodes.distinct("source_ref"))

    def replay(cid: str) -> int:
        n = 0
        for e in sorted(by_client[cid], key=lambda x: x["timestamp"]):  # chronological => correct versioning
            ref = f"{cid}:{e['index']}"
            if ref in done:
                continue
            # Consistency/relationship checks are off by default: the recall metric doesn't use them
            # (evals.contradiction_check measures that feature separately) and they double the LLM calls.
            mm.ingest(client_id=cid, transcript=e["transcript"], event_type=e["event_type"],
                      timestamp=datetime.fromisoformat(e["timestamp"]), outcome="neutral",
                      analyze_facts=with_consistency, extra={"source_ref": ref})
            n += 1
        return n

    with ThreadPoolExecutor(workers) as ex:
        for i, n in enumerate(ex.map(replay, list(by_client)), 1):
            print(f"  client {i}/{len(by_client)}: +{n} episodes")
    print("facts stored:", db.facts.count_documents({}), "| active:", db.facts.count_documents({"is_active": True}),
          "| contradictions:", db.contradictions.count_documents({}))


# ---- run ---------------------------------------------------------------------------------
def answer_probe(mm: MemoryManager, probe: dict, cfg: RecallConfig, mode: str) -> tuple[str, str]:
    bundle = mm.recall(probe["client_id"], probe["question"], cfg, now=REF_DATE)
    context = bundle.render(cfg.episodic_text)
    if mode == "full":
        from mnemis.agents.orchestrator import AdvisorService
        res = asyncio.run(AdvisorService(mm).chat(probe["client_id"], probe["question"], cfg, write_memory=False))
        return res["answer"], context
    return direct_answer(probe["question"], context, today=f"{REF_DATE:%Y-%m-%d}"), context


def run_config(cfg: RecallConfig, probes: list[dict], mode: str, workers: int, judge_context: bool = False) -> dict:
    mm = MemoryManager(get_db(EVAL_DB))

    def one(p):
        ans, ctx = answer_probe(mm, p, cfg, mode)
        # Without the context the judge can't score hallucinations, but its input shrinks ~60%.
        j = judge(p["question"], ans, p["gold_facts"], ctx if judge_context else "")
        return p, ans, j

    with ThreadPoolExecutor(workers) as ex:
        results = list(ex.map(one, probes))
    tot = rec = stale = halluc = ch_tot = ch_rec = 0
    by_topic: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    rows = []
    for p, ans, j in results:
        gold = {g["key"]: g for g in p["gold_facts"]}
        for v in j.verdicts:
            ok = recalled(v)
            tot += 1
            rec += ok
            stale += v.stale_value_used
            by_topic[p["topic"]][0] += ok
            by_topic[p["topic"]][1] += 1
            if gold[v.key]["changed"]:
                ch_tot += 1
                ch_rec += ok
        halluc += len(j.hallucinated_claims)
        rows.append({"client_id": p["client_id"], "question": p["question"], "answer": ans,
                     "verdicts": [v.model_dump() for v in j.verdicts], "hallucinated": j.hallucinated_claims})
    return {"config": cfg.name, "probes": len(probes), "facts": tot, "recall": rec / max(tot, 1),
            "stale_rate": stale / max(tot, 1), "changed_fact_recall": ch_rec / max(ch_tot, 1),
            "hallucinations_per_answer": (halluc / max(len(probes), 1)) if judge_context else None,
            "by_topic": {t: a / b for t, (a, b) in by_topic.items()}, "rows": rows}


# Small search space (budget): the knobs most likely to move recall. Order = priority.
SWEEP_SPACE = {"include_profile_snapshot": [False, True], "rerank_top_n": [8, 15], "episodic_text": ["summary", "transcript"],
               "use_graph": [False, True], "semantic_k": [10, 15], "decay_days": [15, 30, 60]}


def sweep(base: RecallConfig, dev: list[dict], mode: str, workers: int, max_runs: int = 5,
          judge_context: bool = False) -> tuple[RecallConfig, list[tuple]]:
    """Coordinate ascent on the dev split (at most max_runs evaluations); returns the best config and the trace."""
    best = base.model_copy(update={"name": "sweep"})
    best_score = run_config(best, dev, mode, workers, judge_context)["recall"]
    trace = [("start", "-", best_score)]
    runs = 1
    for param, values in SWEEP_SPACE.items():
        for v in values:
            if getattr(best, param) == v or runs >= max_runs:
                continue
            cand = best.model_copy(update={param: v})
            s = run_config(cand, dev, mode, workers, judge_context)["recall"]
            runs += 1
            trace.append((param, v, s))
            print(f"  {param}={v}: dev recall {s:.3f} (best {best_score:.3f})")
            if s > best_score:
                best, best_score = cand, s
    return best, trace


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--config", action="append", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--split", choices=["dev", "test", "all"], default="all")
    ap.add_argument("--limit", type=int, default=None, help="limit probes (and clients for --prepare)")
    ap.add_argument("--mode", choices=["direct", "full"], default="direct",
                    help="direct: one advisor call on recalled context (isolates retrieval); full: 6-agent workflow")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--with-consistency", action="store_true", help="--prepare: also run relation/contradiction checks")
    ap.add_argument("--judge-context", action="store_true", help="give the judge the memory context (adds hallucination rate)")
    ap.add_argument("--max-runs", type=int, default=5, help="--sweep: max dev-split evaluations")
    a = ap.parse_args()

    if a.prepare:
        prepare(a.limit, a.workers, a.with_consistency)
        return

    configs = load_configs()
    probes = read_jsonl("fact_recall_probes.jsonl")
    ingested = set(get_db(EVAL_DB).clients.distinct("client_id"))
    probes = [p for p in probes if p["client_id"] in ingested]
    if not probes:
        raise SystemExit("no ingested clients -- run with --prepare first")

    if a.sweep:
        dev = [p for p in probes if p["split"] == "dev"][: a.limit]
        test = [p for p in probes if p["split"] == "test"][: a.limit]
        best, trace = sweep(configs["tuned"], dev, a.mode, a.workers, a.max_runs, a.judge_context)
        results = [run_config(configs["baseline"], test, a.mode, a.workers, a.judge_context),
                   run_config(best, test, a.mode, a.workers, a.judge_context)]
        extra = ("\n\n## Sweep trace (dev split)\n" + md_table(["param", "value", "dev recall"], [list(t) for t in trace])
                 + "\n\n## Best config\n```yaml\n" + yaml.safe_dump(best.model_dump(exclude={"name"})) + "```\n")
        split = "test"
    else:
        names = list(configs) if a.all else (a.config or ["baseline", "tuned"])
        sel = [p for p in probes if a.split == "all" or p["split"] == a.split][: a.limit]
        results = [run_config(configs[n], sel, a.mode, a.workers, a.judge_context) for n in names]
        extra, split = "", a.split

    hal = lambda r: "n/a" if r["hallucinations_per_answer"] is None else f"{r['hallucinations_per_answer']:.2f}"  # noqa: E731
    for r in results:
        print(f"{r['config']:>12}: recall={r['recall']:.3f} stale={r['stale_rate']:.3f} "
              f"changed={r['changed_fact_recall']:.3f} halluc/ans={hal(r)}")
    table = md_table(["config", "probes", "facts", "recall", "changed-fact recall", "stale rate", "halluc/answer"],
                     [[r["config"], r["probes"], r["facts"], r["recall"], r["changed_fact_recall"], r["stale_rate"],
                       hal(r)] for r in results])
    topics = sorted({t for r in results for t in r["by_topic"]})
    topic_table = md_table(["config", *topics], [[r["config"], *[r["by_topic"].get(t, 0.0) for t in topics]] for r in results])
    md = (f"# Client-fact recall (LLM-as-judge)\n\nmode={a.mode}, split={split}\n\n{table}\n\n## By topic\n{topic_table}"
          f"{extra}\n\n## Example (last config, first probe)\n```json\n{json.dumps(results[-1]['rows'][0], indent=2)[:4000]}\n```\n")
    save_run("fact_recall", {"mode": a.mode, "split": split,
                             "results": [{k: v for k, v in r.items() if k != "rows"} for r in results]}, md, EVAL_DB)


if __name__ == "__main__":
    main()
