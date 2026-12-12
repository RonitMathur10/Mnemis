"""Held-out retrieval queries with known gold records (for recall@5).

    python -m data.gen.queries --n 200            # LLM paraphrased questions (batched, 10 per call)

Each query is written to be answerable by exactly one record, phrased the way an advisor would ask,
WITHOUT copying the record's wording. Queries with high lexical overlap are dropped.
"""
from __future__ import annotations

import argparse
import re

from pydantic import BaseModel, Field

from data.gen.common import read_jsonl, rng, write_jsonl

STOP = set("a an the of to for and in on at with by is was were be from about this that their they his her "
           "our we it as or".split())


def tokens(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP}


def overlap(query: str, text: str) -> float:
    q = tokens(query)
    return len(q & tokens(text)) / (len(q) or 1)


class _Q(BaseModel):
    record_id: str
    query: str = Field(description="the advisor's question")


class _Batch(BaseModel):
    queries: list[_Q]


SYSTEM = ("You write realistic search queries an advisor would type to find a specific client document. "
          "Name the client. Paraphrase: do NOT copy distinctive phrases, numbers formatting or sentence structure "
          "from the document; ask about the substance (what was decided, how much, when, why). One question each.")


def main(n: int, seed: int, batch: int, max_overlap: float) -> None:
    from mnemis.config import get_settings
    from mnemis.llm import get_llm, llm_json

    clients = {c["client_id"]: c["name"] for c in read_jsonl("clients.jsonl")}
    records = read_jsonl("client_records.jsonl")
    sample = rng(seed).sample(records, n)
    llm = get_llm(get_settings().gen_model, max_tokens=4096, temperature=0.5)
    rows, dropped = [], 0
    for i in range(0, len(sample), batch):
        chunk = sample[i : i + batch]
        docs = "\n\n".join(f"record_id={r['record_id']} (client: {clients[r['client_id']]})\n{r['text']}" for r in chunk)
        out = llm_json(docs, _Batch, llm=llm, system=SYSTEM)
        by_id = {r["record_id"]: r for r in chunk}
        for q in out.queries:
            rec = by_id.get(q.record_id)
            if not rec:
                continue
            ov = overlap(q.query, rec["text"])
            if ov > max_overlap:
                dropped += 1
                continue
            rows.append({"query": q.query, "gold_record_id": rec["record_id"], "client_id": rec["client_id"],
                         "record_type": rec["record_type"], "lexical_overlap": round(ov, 3)})
        print(f"  {min(i + batch, len(sample))}/{len(sample)} records -> {len(rows)} queries ({dropped} dropped)")
    write_jsonl("retrieval_queries.jsonl", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--max-overlap", type=float, default=0.7)
    a = ap.parse_args()
    main(a.n, a.seed, a.batch, a.max_overlap)
