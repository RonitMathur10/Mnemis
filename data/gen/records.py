"""Generate 10K+ client records (meeting notes, statements, memos, KYC, emails, tax summaries).

    python -m data.gen.records --limit-clients 500 --min 18 --max 26 --repeat-topics
                                               # realistic client files: ~11K records, ~22 per client (default setup)
    python -m data.gen.records                 # easy variant: 2,500 clients x 3-6 distinct-topic records
    python -m data.gen.records --mode llm      # LLM writes the text (batched per client; costs money)
"""
from __future__ import annotations

import argparse
from datetime import timedelta

from pydantic import BaseModel

from data.gen.common import REF_DATE, TICKERS, iso, money, rand_date, read_jsonl, rng, write_jsonl

START = REF_DATE - timedelta(days=3 * 365)


def _first(c):
    return c["name"].split()[0]


# Each topic returns (record_type, text). Text carries distinctive specifics (amounts, dates, names).
def t_rebalance(r, c, d):
    drift = r.randint(4, 14)
    cls = r.choice(["US equities", "international equities", "bonds", "cash"])
    return "meeting_note", (
        f"Meeting with {c['name']} on {iso(d)}. Reviewed allocation: {cls} drifted {drift} points from target "
        f"after recent market moves. {_first(c)} agreed to rebalance back to the {c['risk_tolerance']} model, "
        f"selling roughly {money(c['aum'] * drift / 100)} and redeploying into underweight sleeves. "
        f"Use new contributions first to limit realized gains in the taxable account.")


def t_529(r, c, d):
    child = r.choice(["daughter", "son"])
    amt = r.choice([150, 250, 400, 500, 750, 1000])
    yr = d.year + r.randint(3, 15)
    return "plan_memo", (
        f"Education funding memo for {c['name']} ({iso(d)}). Goal: fund {child}'s college starting fall {yr}. "
        f"Recommended a 529 plan contribution of {money(amt)}/month in an age-based portfolio. Projected coverage "
        f"is about {r.randint(55, 95)}% of in-state public tuition; revisit if {child} considers private schools.")


def t_roth(r, c, d):
    amt = r.choice([20_000, 35_000, 50_000, 75_000, 100_000])
    return "plan_memo", (
        f"Roth conversion analysis for {c['name']}, prepared {iso(d)}. Converting {money(amt)} from the traditional "
        f"IRA this year keeps {_first(c)} within the {c['federal_bracket']} federal bracket. Estimated tax due "
        f"{money(amt * int(c['federal_bracket'][:-1]) / 100)}, to be paid from cash, not from the IRA.")


def t_rsu(r, c, d):
    tick = c.get("concentrated_position") or r.choice(TICKERS)
    sh = r.randint(200, 4000)
    return "meeting_note", (
        f"{iso(d)} call with {c['name']} about equity compensation. {sh:,} RSUs of {tick} vest next quarter. "
        f"Plan: sell {r.choice([25, 33, 50, 100])}% at vest to reduce single-stock concentration, withhold extra "
        f"for taxes since default withholding is 22%. Check trading window before any sale.")


def t_home(r, c, d):
    price = r.choice([450_000, 650_000, 900_000, 1_200_000, 1_600_000])
    return "plan_memo", (
        f"Home purchase plan for {c['name']} ({iso(d)}). Target price around {money(price)} within "
        f"{r.randint(1, 4)} years; down payment goal {money(price * 0.2)}. Earmarked funds held in a high-yield "
        f"cash and short-term Treasury ladder rather than equities given the short horizon.")


def t_statement(r, c, d):
    ret = r.uniform(-6, 9)
    return "quarterly_statement", (
        f"Quarterly statement summary for {c['name']}, quarter ending {iso(d)}. Portfolio value "
        f"{money(c['aum'] * (1 + ret / 100))}, quarterly return {ret:+.1f}% versus blended benchmark "
        f"{ret + r.uniform(-1.2, 1.2):+.1f}%. Largest contributor: {r.choice(['US large cap', 'investment-grade bonds', 'international developed', 'REITs'])}. "
        f"Fees billed: {money(c['aum'] * 0.0025)}.")


def t_kyc(r, c, d):
    return "kyc_update", (
        f"KYC review for {c['name']} completed {iso(d)}. Occupation: {c['occupation']}. State of residence: "
        f"{c['state']}. Marital status: {c['marital_status']}. Risk tolerance confirmed as {c['risk_tolerance']} "
        f"with a {c['time_horizon_years']}-year horizon. Source of funds verified; no PEP or sanctions matches.")


def t_tlh(r, c, d):
    loss = r.choice([8_000, 15_000, 22_000, 40_000, 65_000])
    return "tax_summary", (
        f"Tax-loss harvesting summary for {c['name']} ({iso(d)}). Harvested {money(loss)} in losses from "
        f"{r.choice(['international small cap', 'emerging markets', 'clean energy ETF', 'regional banks'])} and "
        f"swapped into a similar but not substantially identical fund to avoid wash-sale rules. Losses offset "
        f"realized gains; {money(loss * 0.15)} carried forward.")


def t_beneficiary(r, c, d):
    who = r.choice(["spouse", "children equally", "a family trust", "sister", "a donor-advised fund"])
    return "email", (
        f"Email to {c['name']}, {iso(d)}: Confirming that beneficiary designations on the "
        f"{r.choice(c['accounts'])} were updated to {who}. Please also review the estate attorney's draft will "
        f"before our next meeting so titling stays consistent.")


def t_ltc(r, c, d):
    prem = r.choice([2_400, 3_800, 5_200, 7_000])
    return "meeting_note", (
        f"{iso(d)} meeting: discussed long-term care coverage with {c['name']}. Compared a hybrid life/LTC policy "
        f"(annual premium about {money(prem)}) to self-funding. {_first(c)} leans toward the hybrid policy; "
        f"requested quotes from two carriers.")


def t_cash(r, c, d):
    months = r.choice([3, 6, 9, 12])
    return "meeting_note", (
        f"Cash-flow review with {c['name']} on {iso(d)}. Emergency fund target set at {months} months of expenses "
        f"(about {money(c['annual_income'] / 12 * months * 0.6 if c['annual_income'] else 40_000)}). Excess cash "
        f"above that to be swept monthly into the investment account.")


def t_esg(r, c, d):
    pref = c.get("esg_preference") or r.choice(["exclude fossil fuels", "exclude tobacco and weapons", "ESG tilt"])
    return "kyc_update", (
        f"Investment policy update for {c['name']} ({iso(d)}): client requested to {pref}. Portfolio screened; "
        f"{r.randint(2, 9)} holdings replaced with screened equivalents. Tracking error versus the unscreened "
        f"benchmark estimated at {r.uniform(0.4, 1.8):.1f}%.")


def t_trade(r, c, d):
    tick = r.choice(TICKERS)
    sh = r.randint(20, 900)
    side = r.choice(["Bought", "Sold"])
    return "trade_confirmation", (
        f"Trade confirmation for {c['name']}, {iso(d)}: {side} {sh} shares of {tick} at "
        f"${r.uniform(40, 900):.2f} in the {r.choice(c['accounts'])}. Reason: "
        f"{r.choice(['rebalancing', 'tax-loss harvest', 'concentration reduction', 'new contribution deployment'])}.")


def t_retirement(r, c, d):
    age = r.choice([58, 60, 62, 65, 67])
    inc = r.choice([80_000, 120_000, 150_000, 200_000, 260_000])
    return "plan_memo", (
        f"Retirement projection for {c['name']} ({iso(d)}): target retirement at {age} with {money(inc)}/year "
        f"of spending in today's dollars. Monte Carlo success rate {r.randint(62, 94)}% at current savings; "
        f"raising contributions by {money(r.choice([5_000, 10_000, 15_000]))}/year lifts it above 85%.")


def t_volatility(r, c, d):
    drop = r.randint(7, 22)
    return "meeting_note", (
        f"Check-in call with {c['name']} on {iso(d)} after a {drop}% market decline. {_first(c)} was "
        f"{r.choice(['anxious', 'calm', 'worried about retirement timing', 'interested in buying the dip'])}. "
        f"Reviewed the plan's drawdown assumptions and the cash bucket; agreed to {r.choice(['stay the course', 'rebalance into equities', 'pause new equity purchases for a month'])}.")


def t_insurance(r, c, d):
    cover = r.choice([500_000, 1_000_000, 2_000_000, 3_000_000])
    return "plan_memo", (
        f"Insurance needs analysis for {c['name']} ({iso(d)}): recommended {money(cover)} of {r.choice([10, 20, 30])}-year "
        f"term life coverage given dependents and mortgage; existing employer coverage is only 2x salary.")


def t_charity(r, c, d):
    amt = r.choice([10_000, 25_000, 50_000, 100_000])
    return "email", (
        f"Email to {c['name']}, {iso(d)}: Recommend funding a donor-advised fund with {money(amt)} of appreciated "
        f"{r.choice(TICKERS)} shares instead of cash, bunching two years of giving to exceed the standard deduction.")


def t_business(r, c, d):
    return "meeting_note", (
        f"{iso(d)}: met {c['name']} about their business retirement plan. Comparing a Solo 401(k) and a cash-balance "
        f"plan; potential deductible contribution up to {money(r.choice([69_000, 120_000, 180_000, 250_000]))} "
        f"this tax year. Need payroll data from the CPA by {iso(d + timedelta(days=30))}.")


def t_rmd(r, c, d):
    return "tax_summary", (
        f"Required minimum distribution memo for {c['name']} ({iso(d)}): {d.year} RMD is "
        f"{money(r.choice([18_000, 32_000, 54_000, 87_000]))}. Plan to satisfy part of it through a qualified "
        f"charitable distribution of {money(r.choice([5_000, 10_000, 20_000]))}.")


def t_divorce(r, c, d):
    return "meeting_note", (
        f"{iso(d)}: {c['name']} shared they are going through a divorce. Paused automatic rebalancing on joint "
        f"accounts pending the settlement; will need a QDRO for the 401(k) split and updated beneficiaries.")


def t_relocation(r, c, d):
    new = r.choice(["TX", "FL", "WA", "NV", "TN"])
    return "email", (
        f"Email to {c['name']}, {iso(d)}: Regarding the planned move from {c['state']} to {new}, establish domicile "
        f"before realizing large gains; {new} has no state income tax on wages. Keep records of the move date.")


TOPICS = [t_rebalance, t_529, t_roth, t_rsu, t_home, t_statement, t_kyc, t_tlh, t_beneficiary, t_ltc, t_cash,
          t_esg, t_trade, t_retirement, t_volatility, t_insurance, t_charity, t_business, t_rmd, t_divorce,
          t_relocation]


def template_records(clients: list[dict], seed: int, per_client: tuple[int, int], repeat_topics: bool = False
                     ) -> list[dict]:
    """repeat_topics: a client gets several records of the same kind (statements every quarter, many trades...),
    so retrieval has to tell near-duplicates apart by date/amount/details -- like a real client file."""
    r = rng(seed)
    out = []
    for c in clients:
        k = r.randint(*per_client)
        topics = r.choices(TOPICS, k=k) if repeat_topics else r.sample(TOPICS, k=min(k, len(TOPICS)))
        for topic in topics:
            d = rand_date(r, START, REF_DATE)
            rtype, text = topic(r, c, d)
            out.append({"record_id": f"R{len(out) + 1:06d}", "client_id": c["client_id"], "record_type": rtype,
                        "date": iso(d), "topic": topic.__name__[2:], "text": text})
    return out


class _Rec(BaseModel):
    record_type: str
    date: str
    text: str


class _Batch(BaseModel):
    records: list[_Rec]


def llm_records(clients: list[dict], seed: int, per_client: tuple[int, int], workers: int) -> list[dict]:
    from concurrent.futures import ThreadPoolExecutor

    from mnemis.config import get_settings
    from mnemis.llm import get_llm, llm_json

    llm = get_llm(get_settings().gen_model, max_tokens=4096, temperature=0.7)
    r = rng(seed)
    plans = [(c, r.sample(TOPICS, k=r.randint(*per_client))) for c in clients]

    def one(plan):
        c, topics = plan
        prompt = (f"Client profile: {c}\nWrite {len(topics)} realistic wealth-management records for this client, "
                  f"one per topic: {[t.__name__[2:] for t in topics]}. Types: meeting_note, quarterly_statement, "
                  f"plan_memo, kyc_update, email, tax_summary, trade_confirmation. 80-180 words each, concrete "
                  f"amounts and dates between {iso(START)} and {iso(REF_DATE)}, mention the client by name.")
        return c, topics, llm_json(prompt, _Batch, llm=llm).records

    out = []
    with ThreadPoolExecutor(workers) as ex:
        for c, topics, recs in ex.map(one, plans):
            for t, rec in zip(topics, recs):
                out.append({"record_id": f"R{len(out) + 1:06d}", "client_id": c["client_id"],
                            "record_type": rec.record_type, "date": rec.date[:10], "topic": t.__name__[2:],
                            "text": rec.text})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["template", "llm"], default="template")
    ap.add_argument("--min", type=int, default=3)
    ap.add_argument("--max", type=int, default=6)
    ap.add_argument("--limit-clients", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--repeat-topics", action="store_true", help="allow several records of the same topic per client")
    a = ap.parse_args()
    clients = read_jsonl("clients.jsonl")[: a.limit_clients]
    rows = (template_records(clients, a.seed, (a.min, a.max), a.repeat_topics) if a.mode == "template"
            else llm_records(clients, a.seed, (a.min, a.max), a.workers))
    write_jsonl("client_records.jsonl", rows)
