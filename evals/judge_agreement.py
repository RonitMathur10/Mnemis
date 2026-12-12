"""Judge calibration: compare LLM-judge labels with human labels on a fixed set of graded answers.

    python -m evals.judge_agreement --build     # (re)create evals/fixtures/judge_calibration.jsonl from templates
    python -m evals.judge_agreement             # run the judge, report agreement + Cohen's kappa

The fixture labels are set by construction (each answer is written to be correct / stale / omitted / ...).
REVIEW THEM BY HAND (edit `human_recalled`) before quoting the agreement number -- that is what makes
them human labels.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from evals.common import md_table, save_run
from evals.judge import judge, recalled

FIXTURE = Path(__file__).parent / "fixtures" / "judge_calibration.jsonl"

FACTS = [
    ("risk_tolerance", "moderate", "conservative", "risk tolerance is {v}"),
    ("state_of_residence", "Florida", "Illinois", "lives in {v}"),
    ("retirement_age", "62", "60", "plans to retire at {v}"),
    ("preferred_channel", "text message", "email", "prefers to be contacted by {v}"),
    ("crypto_view", "wants about 2% in bitcoin", "wants zero crypto exposure", "{v}"),
    ("occupation", "startup founder", "software engineer", "works as a {v}"),
    ("time_horizon_years", "20 years", "8 years", "has a time horizon of {v}"),
    ("federal_bracket", "32%", "24%", "is in the {v} federal bracket"),
    ("home_purchase", "buy a first home around $650,000 in 2026", "buy a vacation cabin near Lake Tahoe by 2027", "wants to {v}"),
    ("contact_frequency", "quarterly", "monthly", "wants contact {v}"),
]
KINDS = {  # kind -> (answer template, human label: recalled?)
    "correct": ("For this client: the client {s}. I'd factor that into the recommendation.", True),
    "paraphrase": ("Keep in mind {p}; plan accordingly.", True),
    "history": ("Note the change: previously {old_s}, but now the client {s}.", True),
    "stale": ("Since the client {old_s}, we should proceed on that basis.", False),
    "omitted": ("We should diversify, keep costs low, and rebalance annually.", False),
    "wrong": ("Remember the client {bad_s}.", False),
}
PARA = {"risk_tolerance": "they sit in the middle of the risk spectrum (moderate)",
        "state_of_residence": "they're a Florida resident now", "retirement_age": "they're targeting retirement at sixty-two",
        "preferred_channel": "texting is the best way to reach them", "crypto_view": "a small ~2% bitcoin sleeve is fine with them",
        "occupation": "they founded a startup", "time_horizon_years": "they have about two decades before needing the money",
        "federal_bracket": "their marginal federal rate is 32%", "home_purchase": "they're buying a first home (~$650k) in 2026",
        "contact_frequency": "they want to hear from us once a quarter"}

WRONG = {"risk_tolerance": "aggressive", "state_of_residence": "Oregon", "retirement_age": "70",
         "preferred_channel": "phone call", "crypto_view": "wants 15% in crypto", "occupation": "physician",
         "time_horizon_years": "3 years", "federal_bracket": "12%",
         "home_purchase": "upsize to a $1.4M home in Austin in 2027", "contact_frequency": "only when action is needed"}


def build() -> None:
    r = random.Random(13)
    rows = []
    for key, cur, old, tmpl in FACTS:
        for kind, (ans, label) in KINDS.items():
            text = ans.format(s=tmpl.format(v=cur), old_s=tmpl.format(v=old), p=PARA[key],
                              bad_s=tmpl.format(v=WRONG[key]))
            rows.append({"id": f"{key}:{kind}", "question": "What should we keep in mind for this client's next review?",
                         "answer": text, "gold": {"key": key, "current_value": cur, "stale_values": [old]},
                         "kind": kind, "human_recalled": label})
    r.shuffle(rows)
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text("\n".join(json.dumps(x) for x in rows) + "\n")
    print(f"wrote {len(rows)} cases -> {FIXTURE}")


def kappa(a: list[bool], b: list[bool]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def run() -> None:
    cases = [json.loads(x) for x in FIXTURE.read_text().splitlines() if x.strip()]
    human, model, disagree = [], [], []
    for c in cases:
        v = judge(c["question"], c["answer"], [c["gold"]]).verdicts[0]
        m = recalled(v)
        human.append(c["human_recalled"])
        model.append(m)
        if m != c["human_recalled"]:
            disagree.append([c["id"], c["human_recalled"], m, c["answer"][:90]])
    agree = sum(h == m for h, m in zip(human, model)) / len(cases)
    k = kappa(human, model)
    print(f"agreement={agree:.3f} kappa={k:.3f} n={len(cases)}")
    md = (f"# Judge calibration\n\nn={len(cases)}  agreement={agree:.3f}  Cohen's kappa={k:.3f}\n\n## Disagreements\n"
          + (md_table(["case", "human", "judge", "answer"], disagree) if disagree else "none"))
    save_run("judge_agreement", {"n": len(cases), "agreement": agree, "kappa": k}, md)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    a = ap.parse_args()
    build() if a.build else run()
