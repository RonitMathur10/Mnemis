"""Labeled fact pairs for the contradiction-detection check (no LLM).   python -m data.gen.contradictions"""
from __future__ import annotations

from data.gen.common import rng, write_jsonl

CONFLICT = [
    ("Client describes themselves as very risk-averse and cannot stomach losses.", "Client wants 100% of the portfolio in individual growth stocks."),
    ("Client plans to retire at 55.", "Client intends to keep working full time until age 70."),
    ("Client wants no cryptocurrency exposure at all.", "Client asked to allocate 10% of the portfolio to bitcoin."),
    ("Client needs $150,000 in cash within six months for a home down payment.", "Client wants every dollar invested in illiquid private equity for 10 years."),
    ("Client wants to exclude all fossil fuel companies.", "Client asked to overweight oil and gas producers."),
    ("Client is a company insider and cannot trade NVDA.", "Client wants to buy NVDA shares this week."),
    ("Client's time horizon is 2 years.", "Client says the money won't be touched for 30 years."),
    ("Client prefers to be contacted only by email.", "Client insists on weekly phone calls and no emails."),
    ("Client wants maximum current income from the portfolio.", "Client wants zero dividends or interest, only long-term growth."),
    ("Client wants to leave the entire estate to their children.", "Client wants 100% of the estate to go to charity."),
    ("Client has no dependents.", "Client is saving for their two children's college costs."),
    ("Client wants a fully passive index portfolio.", "Client wants frequent active trading on short-term signals."),
    ("Client says they have no emergency savings and live paycheck to paycheck.", "Client says they keep two years of expenses in cash."),
    ("Client is retired with no earned income.", "Client wants to max out a 401(k) from their salary this year."),
    ("Client wants to minimize taxes above all else.", "Client wants to sell all highly appreciated stock in a taxable account this year regardless of taxes."),
    ("Client's spouse must approve every decision.", "Client prefers to make all financial decisions alone without informing their spouse."),
    ("Client's priority is retirement over the college fund.", "Client says fully funding college comes before any retirement savings."),
    ("Client wants a conservative portfolio with at most 30% equities.", "Client's target allocation is 90% equities."),
    ("Client lives in Texas and pays no state income tax.", "Client pays California state income tax as a resident."),
    ("Client wants to avoid all debt.", "Client plans to take a large margin loan to buy more stock."),
    ("Client wants guaranteed principal protection.", "Client wants leveraged ETFs for higher returns."),
    ("Client needs monthly withdrawals starting next month.", "Client wants no withdrawals for the next 15 years."),
    ("Client does not want to own any international stocks.", "Client asked for a 40% emerging markets allocation."),
    ("Client is not an accredited investor.", "Client is investing $500,000 in a private placement restricted to accredited investors."),
    ("Client wants to retire as early as possible.", "Client has no interest in retiring and plans to work indefinitely."),
]
CONSISTENT = [
    ("Client describes themselves as very risk-averse.", "Client wants 60% of the portfolio in high-quality bonds."),
    ("Client plans to retire at 62.", "Client wants a retirement income of $120,000 per year."),
    ("Client wants no crypto exposure.", "Client prefers broad index funds."),
    ("Client needs $50,000 for a kitchen remodel next year.", "Client keeps a high-yield savings account for near-term spending."),
    ("Client wants to exclude fossil fuel companies.", "Client asked for an ESG-screened equity fund."),
    ("Client is an insider at Northwind Labs.", "Client has RSUs at Northwind Labs vesting quarterly."),
    ("Client has a 25-year time horizon.", "Client has a growth-oriented risk tolerance."),
    ("Client prefers email updates.", "Client wants a quarterly summary report."),
    ("Client has two young children.", "Client is saving in a 529 plan for college."),
    ("Client lives in Florida.", "Client pays no state income tax on wages."),
    ("Client is retired.", "Client takes required minimum distributions."),
    ("Client is in the 35% federal bracket.", "Client is interested in tax-loss harvesting."),
    ("Client wants their spouse in every decision.", "Client is married."),
    ("Client prioritizes retirement over college.", "Client maxes out their 401(k) before funding the 529."),
    ("Client prefers passive investing.", "Client wants low-cost ETFs."),
    ("Client is a physician.", "Client wants disability insurance reviewed."),
    ("Client plans to buy a cabin in 2027.", "Client is saving $3,000 per month in a short-term Treasury ladder."),
    ("Client wants to leave a legacy to charity.", "Client funds a donor-advised fund each year."),
    ("Client is self-employed.", "Client contributes to a Solo 401(k)."),
    ("Client wants monthly contact.", "Client prefers video calls."),
    ("Client has a moderate risk tolerance.", "Client holds about 60% equities and 40% bonds."),
    ("Client recently moved to Washington state.", "Client changed their mailing address on file."),
    ("Client wants to avoid tobacco companies.", "Client is fine owning technology stocks."),
    ("Client is 34 years old.", "Client has a 30-year investment horizon."),
    ("Client wants up to 5% in crypto.", "Client has an aggressive risk tolerance."),
]

if __name__ == "__main__":
    rows = [{"a": a, "b": b, "label": "conflict"} for a, b in CONFLICT]
    rows += [{"a": a, "b": b, "label": "consistent"} for a, b in CONSISTENT]
    rng(9).shuffle(rows)
    write_jsonl("contradiction_pairs.jsonl", rows)
