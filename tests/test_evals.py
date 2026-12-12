import json

from evals.judge import FactVerdict, recalled
from evals.judge_agreement import FIXTURE, kappa
from data.gen.queries import overlap


def test_recalled_requires_current_and_not_stale():
    assert recalled(FactVerdict(key="k", used=True, correct=True, stale_value_used=False, evidence=""))
    assert not recalled(FactVerdict(key="k", used=True, correct=True, stale_value_used=True, evidence=""))
    assert not recalled(FactVerdict(key="k", used=True, correct=False, stale_value_used=False, evidence=""))


def test_kappa():
    assert kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert kappa([True, True, False, False], [True, False, True, False]) == 0.0


def test_judge_fixture_balanced():
    rows = [json.loads(x) for x in FIXTURE.read_text().splitlines()]
    assert len(rows) >= 50
    pos = sum(r["human_recalled"] for r in rows)
    assert 0.3 < pos / len(rows) < 0.7


def test_overlap():
    assert overlap("Roth conversion amount", "The Roth conversion amount was set") == 1.0
    assert overlap("college savings", "Roth conversion") == 0.0
