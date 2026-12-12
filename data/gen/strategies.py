"""Procedural ground truth: episodes in recurring situations where following a hidden "true" playbook
succeeds far more often than the alternatives. procedural_check verifies learn() recovers them.

    python -m data.gen.strategies --per-situation 50
"""
from __future__ import annotations

import argparse
import json
from datetime import timedelta

from data.gen.common import REF_DATE, out_dir, rand_date, read_jsonl, rng, write_jsonl

SITUATIONS = {
    "volatility_anxiety": {
        "situation": "client is anxious and wants to sell after a sharp market drop",
        "true": ["send short educational note on market recoveries", "schedule a call within 48 hours",
                 "review risk tolerance and the cash bucket together", "agree to stay invested and rebalance"],
        "alts": [["sell equities immediately as requested", "move proceeds to cash"],
                 ["send a generic newsletter", "wait for client to call back"]],
    },
    "windfall": {
        "situation": "client received a large inheritance or bonus and asks what to do with it",
        "true": ["park funds in a high-yield cash account for 60 days", "update goals and emergency fund",
                 "pay down high-interest debt", "dollar-cost average the rest into the target allocation"],
        "alts": [["invest the full amount in equities the same day"], ["buy the client's favorite single stock"]],
    },
    "job_loss": {
        "situation": "client lost their job and is worried about paying bills",
        "true": ["confirm emergency fund runway", "pause automatic investment contributions",
                 "review health insurance and COBRA options", "set a monthly withdrawal plan from cash first"],
        "alts": [["withdraw from the 401(k) early"], ["sell the taxable portfolio to raise a year of cash"]],
    },
    "year_end_tax": {
        "situation": "late in the year the client asks how to lower their tax bill",
        "true": ["harvest tax losses in the taxable account", "max out 401(k) and HSA contributions",
                 "bunch charitable gifts into a donor-advised fund", "review Roth conversion headroom in the bracket"],
        "alts": [["buy an annuity before year end"], ["delay all decisions until April"]],
    },
    "approaching_retirement": {
        "situation": "client is within two years of retirement and worried about sequence risk",
        "true": ["build a two-year cash and short bond bucket", "model Social Security claiming ages",
                 "set a dynamic withdrawal rate", "reduce equity glide path gradually"],
        "alts": [["move everything to bonds immediately"], ["keep the current aggressive allocation unchanged"]],
    },
}


def make(per_situation: int, follow_rate: float, p_true: float, p_alt: float, seed: int) -> list[dict]:
    r = rng(seed)
    clients = read_jsonl("clients.jsonl")
    out = []
    for key, s in SITUATIONS.items():
        for _ in range(per_situation):
            c = r.choice(clients)
            follow = r.random() < follow_rate
            actions = s["true"] if follow else r.choice(s["alts"])
            success = r.random() < (p_true if follow else p_alt)
            ts = rand_date(r, REF_DATE - timedelta(days=540), REF_DATE - timedelta(days=7))
            first = c["name"].split()[0]
            mood = r.choice(["worried", "stressed", "uncertain", "frustrated", "nervous"])
            transcript = (
                f"CLIENT ({c['name']}): I'm {mood}. Honestly, {s['situation'].replace('client', 'I').replace('their', 'my').replace('is ', 'am ', 1)}.\n"
                f"ADVISOR: Thanks for telling me, {first}. Here's what we'll do: "
                + "; then ".join(actions) + ".\n"
                + ("FOLLOW-UP (4 weeks later): The client followed the plan, feels confident, and the plan is on track."
                   if success else
                   "FOLLOW-UP (4 weeks later): The client was unhappy with how this went and the outcome was poor.")
            )
            out.append({"client_id": c["client_id"], "situation_key": key, "followed_true": follow,
                        "true_actions": actions, "outcome": "success" if success else "failure",
                        "timestamp": ts.isoformat(), "event_type": "interaction", "transcript": transcript})
    return sorted(out, key=lambda x: x["timestamp"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-situation", type=int, default=50)
    ap.add_argument("--follow-rate", type=float, default=0.6)
    ap.add_argument("--p-true", type=float, default=0.85)
    ap.add_argument("--p-alt", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    write_jsonl("strategy_episodes.jsonl", make(a.per_situation, a.follow_rate, a.p_true, a.p_alt, a.seed))
    (out_dir() / "strategies_truth.json").write_text(json.dumps(SITUATIONS, indent=2))
