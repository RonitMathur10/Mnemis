import pytest

from mnemis.agents.tools import (allocation_drift, extract_citations, future_value, rebalance_trades,
                                 required_annual_savings, retirement_nest_egg)


def test_future_value():
    assert future_value(100, 0, 0.1, 2) == pytest.approx(121)
    assert future_value(0, 1000, 0.0, 5) == 5000


def test_required_savings_round_trip():
    pmt = required_annual_savings(1_000_000, 200_000, 0.06, 20)
    assert future_value(200_000, pmt, 0.06, 20) == pytest.approx(1_000_000)
    assert required_annual_savings(100, 1000, 0.05, 10) == 0.0


def test_nest_egg():
    assert retirement_nest_egg(120_000) == 3_000_000


def test_drift_and_trades():
    h = {"us_equity": 70, "bonds": 30}
    t = {"us_equity": 0.6, "bonds": 0.4}
    d = allocation_drift(h, t)
    assert d["us_equity"]["drift_pp"] == 10.0 and d["bonds"]["drift_pp"] == -10.0
    assert rebalance_trades(h, t) == {"bonds": 10.0, "us_equity": -10.0}


def test_citations():
    txt = "Retire at 62 [F:66a1b2] after rebalance [E:abc] per [P:p1] and [R:R000123]; again [F:66a1b2]."
    assert extract_citations(txt) == ["E:abc", "F:66a1b2", "P:p1", "R:R000123"]
