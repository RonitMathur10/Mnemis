"""Generate structured client profiles (no LLM).   python -m data.gen.clients --n 2500"""
from __future__ import annotations

import argparse

from data.gen.common import (ASSET_CLASSES, EMPLOYERS, FIRST, LAST, OCCUPATIONS, STATES, TARGETS, TICKERS, rng,
                             write_jsonl)

SEGMENTS = ["young_professional", "family_builder", "pre_retiree", "retiree", "business_owner", "hnw_executive"]


def make_client(r, i: int, prefix: str = "C") -> dict:
    segment = r.choice(SEGMENTS)
    age = {"young_professional": (24, 34), "family_builder": (32, 46), "pre_retiree": (52, 63),
           "retiree": (64, 80), "business_owner": (35, 65), "hnw_executive": (40, 62)}[segment]
    age = r.randint(*age)
    risk = r.choices(["conservative", "moderate", "aggressive"],
                     weights=[3, 4, 1] if age > 55 else [1, 4, 3])[0]
    aum = round(r.lognormvariate(13.0 if segment != "hnw_executive" else 14.6, 0.7), -3)
    target = TARGETS[risk]
    holdings = {c: round(max(0.0, aum * (target[c] + r.uniform(-0.07, 0.07))), 2) for c in ASSET_CLASSES}
    kids = [r.randint(0, 17) for _ in range(r.choice([0, 0, 1, 2, 3]))] if age < 60 else []
    return {
        "client_id": f"{prefix}{i:05d}",
        "name": f"{r.choice(FIRST)} {r.choice(LAST)}",
        "age": age,
        "segment": segment,
        "occupation": "retired" if segment == "retiree" else r.choice(OCCUPATIONS),
        "employer": None if segment in ("retiree", "business_owner") else r.choice(EMPLOYERS),
        "state": r.choice(STATES),
        "marital_status": r.choice(["single", "married", "married", "divorced", "widowed" if age > 60 else "married"]),
        "children_ages": kids,
        "annual_income": 0 if segment == "retiree" else round(r.lognormvariate(11.9, 0.5), -3),
        "risk_tolerance": risk,
        "time_horizon_years": max(3, (67 - age) if age < 62 else r.randint(5, 15)),
        "aum": aum,
        "holdings": holdings,
        "target_allocation": target,
        "accounts": r.sample(["taxable brokerage", "401(k)", "Roth IRA", "traditional IRA", "529 plan",
                              "HSA", "trust account"], k=r.randint(2, 4)),
        "concentrated_position": r.choice(TICKERS) if r.random() < 0.2 else None,
        "federal_bracket": r.choice(["12%", "22%", "24%", "32%", "35%", "37%"]),
        "esg_preference": r.choice([None, None, "exclude fossil fuels", "exclude tobacco and weapons", "ESG tilt"]),
        "contact_preference": r.choice(["email monthly", "phone quarterly", "text for urgent items", "in-person semiannually"]),
    }


def unique_names(r, clients: list[dict]) -> list[dict]:
    """Names must be unique so a query that names a client is unambiguous: add middle initials on collision."""
    seen: set[str] = set()
    for c in clients:
        first, last = c["name"].split()
        name = c["name"]
        while name in seen:
            name = f"{first} {r.choice('ABCDEFGHJKLMNPRSTW')}. {last}"
        seen.add(name)
        c["name"] = name
    return clients


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    r = rng(a.seed)
    write_jsonl("clients.jsonl", unique_names(r, [make_client(r, i) for i in range(1, a.n + 1)]))
