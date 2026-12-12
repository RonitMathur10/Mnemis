"""Fact-recall dataset: per-client timelines of episodes that plant facts (some of which change later),
plus distractor events and one probe question per client whose good answer needs specific CURRENT facts.

    python -m data.gen.episodes --n 200
Outputs fact_recall_clients.jsonl, fact_recall_episodes.jsonl (LLM-written transcripts), fact_recall_probes.jsonl
"""
from __future__ import annotations

import argparse
import math
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

from pydantic import BaseModel

from data.gen.common import FIRST, LAST, REF_DATE, iso, rng, write_jsonl

# key -> (memory_type, possible values, can_change)
FACTS: dict[str, tuple[str, list[str], bool]] = {
    "risk_tolerance": ("risk_profile", ["conservative", "moderately conservative", "moderate", "growth-oriented", "aggressive"], True),
    "time_horizon_years": ("risk_profile", ["5 years", "8 years", "12 years", "20 years", "30 years"], True),
    "liquidity_needs": ("risk_profile", ["$40,000 for a kitchen remodel next year", "$120,000 to buy into a medical practice in 2026",
                                         "$35,000 for a wedding in spring 2026", "$80,000 to help a parent with care costs"], True),
    "retirement_age": ("financial_goal", ["57", "60", "62", "65", "68"], True),
    "retirement_income_target": ("financial_goal", ["$90,000 per year", "$120,000 per year", "$160,000 per year", "$220,000 per year"], True),
    "college_funding": ("financial_goal", ["pay for their daughter's college starting fall 2029",
                                          "pay for their son's college starting fall 2031",
                                          "cover half of their twins' college costs starting 2033"], False),
    "home_purchase": ("financial_goal", ["buy a vacation cabin near Lake Tahoe by 2027", "buy a first home around $650,000 in 2026",
                                        "upsize to a $1.4M home in Austin in 2027"], True),
    "excluded_sectors": ("investment_philosophy", ["fossil fuels", "tobacco and firearms", "private prisons", "gambling companies"], False),
    "crypto_view": ("investment_philosophy", ["wants zero crypto exposure", "wants about 2% in bitcoin", "wants up to 5% in crypto"], True),
    "state_of_residence": ("client_profile", ["California", "New York", "Texas", "Florida", "Washington", "Illinois"], True),
    "federal_bracket": ("tax_situation", ["22%", "24%", "32%", "35%"], True),
    "equity_compensation": ("tax_situation", ["RSUs at Northwind Labs vesting quarterly", "incentive stock options at Orbital Dynamics",
                                             "an ESPP at Lumen Biotech"], False),
    "restricted_securities": ("regulatory_constraints", ["cannot trade NVDA because they are a company insider",
                                                         "cannot trade JPM due to an employer restriction",
                                                         "cannot trade LLY because they sit on its supplier board"], False),
    "preferred_channel": ("communication_preference", ["email", "text message", "phone call", "video call"], True),
    "contact_frequency": ("communication_preference", ["monthly", "quarterly", "only when action is needed"], True),
    "involve_spouse": ("communication_preference", ["wants their spouse included in every decision", "prefers to handle decisions alone"], True),
    "marital_status": ("client_profile", ["single", "engaged", "married"], True),
    "occupation": ("client_profile", ["software engineer", "emergency physician", "nonprofit director", "startup founder",
                                      "high school principal"], True),
}

TOPICS: dict[str, tuple[list[str], str]] = {
    "rebalance": (["risk_tolerance", "time_horizon_years", "excluded_sectors", "restricted_securities", "crypto_view", "liquidity_needs"],
                  "{name} asked us to rebalance and put some new cash to work next week. What should the allocation look "
                  "like, and which client-specific constraints and preferences do we need to respect?"),
    "retirement": (["retirement_age", "retirement_income_target", "risk_tolerance", "state_of_residence", "time_horizon_years"],
                   "Prepare talking points for {name}'s retirement-readiness review. What are their retirement plans and "
                   "what client details matter for the projection?"),
    "tax": (["state_of_residence", "federal_bracket", "equity_compensation", "restricted_securities", "occupation"],
            "It's year-end tax planning season. What tax moves should we consider for {name}, and what do we need to "
            "watch out for given their situation?"),
    "goals": (["college_funding", "home_purchase", "liquidity_needs", "time_horizon_years", "risk_tolerance"],
              "Summarize {name}'s upcoming financial goals and how we should position their money for each of them."),
    "outreach": (["preferred_channel", "contact_frequency", "involve_spouse", "marital_status", "occupation"],
                 "We need to tell {name} about a fee schedule change. How and how often should we contact them, who "
                 "should be included, and what personal context should we keep in mind?"),
}

START = datetime(2024, 3, 1, tzinfo=REF_DATE.tzinfo)
END = REF_DATE - timedelta(days=14)
EVENT_TYPES = ["interaction", "planning_session", "portfolio_analysis", "tax_review"]
DISTRACTORS = ["a short call reacting to a market selloff where the client mainly asked general questions",
               "a routine quarterly statement walkthrough with no changes to the plan",
               "a chat about the advisor firm's new client portal and document upload process",
               "a conversation about general economic news (interest rates, inflation) with no personal decisions"]


def plan_client(r, i: int) -> dict:
    topic = r.choice(list(TOPICS))
    pool, question = TOPICS[topic]
    required = r.sample(pool, k=4)
    filler = r.sample([k for k in FACTS if k not in pool], k=3)
    changeable_req = [k for k in required if FACTS[k][2]]
    changes = set(r.sample(changeable_req, k=min(len(changeable_req), r.choice([1, 2, 2]))))
    changeable_fill = [k for k in filler if FACTS[k][2]]
    if changeable_fill and r.random() < 0.5:
        changes.add(r.choice(changeable_fill))

    values: dict[str, list[str]] = {}
    for k in required + filler:
        opts = FACTS[k][1]
        v0 = r.choice(opts)
        values[k] = [v0] + ([r.choice([o for o in opts if o != v0])] if k in changes else [])

    n = r.randint(6, 9)
    dates = sorted(START + timedelta(days=r.randint(0, (END - START).days)) for _ in range(n))
    n_distract = 2
    distract_idx = set(r.sample(range(n), k=n_distract))
    content_idx = [j for j in range(n) if j not in distract_idx]
    early = content_idx[: max(1, math.ceil(len(content_idx) * 0.5))]
    mentions: dict[int, list[dict]] = {j: [] for j in range(n)}
    for k, vals in values.items():
        j0 = r.choice(early)
        mentions[j0].append({"key": k, "value": vals[0], "kind": "initial"})
        if len(vals) > 1:
            later = [j for j in content_idx if j > j0]
            mentions[r.choice(later) if later else content_idx[-1]].append(
                {"key": k, "value": vals[1], "kind": "update", "previous": vals[0]})
    name = f"{r.choice(FIRST)} {r.choice(LAST)}"
    cid = f"E{i:04d}"
    episodes = []
    for j, d in enumerate(dates):
        episodes.append({"client_id": cid, "index": j, "timestamp": d.isoformat(),
                         "event_type": "interaction" if j in distract_idx else r.choice(EVENT_TYPES),
                         "distractor": DISTRACTORS[r.randrange(len(DISTRACTORS))] if j in distract_idx else None,
                         "facts": mentions[j]})
    gold = [{"key": k, "memory_type": FACTS[k][0], "current_value": values[k][-1],
             "stale_values": values[k][:-1], "changed": len(values[k]) > 1} for k in required]
    return {"client": {"client_id": cid, "name": name, "segment": r.choice(["family_builder", "pre_retiree",
                                                                           "young_professional", "hnw_executive"])},
            "episodes": episodes,
            "probe": {"client_id": cid, "topic": topic, "question": question.format(name=name), "gold_facts": gold,
                      "split": "dev" if i % 2 else "test"}}


class _Ep(BaseModel):
    index: int
    transcript: str


class _Eps(BaseModel):
    episodes: list[_Ep]


SYSTEM = ("You write realistic transcripts of conversations between a wealth advisor (ADVISOR) and a client (CLIENT). "
          "Convey each listed fact clearly but naturally (in the client's own words, not as a list). For an update, "
          "make it explicit that it replaces what they said before. Do not introduce other durable personal facts "
          "(no extra goals, numbers, or preferences) beyond small talk. 120-220 words per transcript.")


def write_transcripts(plan: dict) -> list[dict]:
    from mnemis.config import get_settings
    from mnemis.llm import get_llm, llm_json

    name = plan["client"]["name"]
    lines = []
    for e in plan["episodes"]:
        if e["distractor"]:
            what = f"Topic: {e['distractor']}. No personal facts."
        else:
            what = "Facts to convey: " + "; ".join(
                f"{f['key']} = {f['value']}" + (f" (UPDATE: previously {f['previous']})" if f["kind"] == "update" else "")
                for f in e["facts"])
        lines.append(f"Episode {e['index']} on {e['timestamp'][:10]} ({e['event_type']}). {what}")
    prompt = f"Client name: {name}.\nWrite one transcript per episode:\n" + "\n".join(lines)
    out = llm_json(prompt, _Eps, llm=get_llm(get_settings().gen_model, max_tokens=8000, temperature=0.7), system=SYSTEM)
    by_idx = {x.index: x.transcript for x in out.episodes}
    return [{**e, "transcript": by_idx[e["index"]]} for e in plan["episodes"] if e["index"] in by_idx]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    r = rng(a.seed)
    plans = [plan_client(r, i) for i in range(1, a.n + 1)]
    # Unique names (a probe names its client): add a middle initial on collision, then re-render probes.
    seen: set[str] = set()
    for p in plans:
        name = p["client"]["name"]
        first, last = name.split()
        while name in seen:
            name = f"{first} {r.choice('ABCDEFGHJKLMNPRSTW')}. {last}"
        seen.add(name)
        if name != p["client"]["name"]:
            p["probe"]["question"] = TOPICS[p["probe"]["topic"]][1].format(name=name)
            p["client"]["name"] = name
    with ThreadPoolExecutor(a.workers) as ex:
        episodes = [e for eps in ex.map(write_transcripts, plans) for e in eps]
    write_jsonl("fact_recall_clients.jsonl", [p["client"] for p in plans])
    write_jsonl("fact_recall_episodes.jsonl", episodes)
    write_jsonl("fact_recall_probes.jsonl", [p["probe"] for p in plans])
