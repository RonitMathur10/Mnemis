import pytest

from mnemis import spend
from mnemis.config import get_settings


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "cache_dir", tmp_path)
    monkeypatch.setattr(s, "budget_usd", 1.0)
    return s


def test_record_prices_tokens(ledger):
    cost = spend.record("claude-sonnet-4-5-20250929", 100_000, 10_000)  # $0.30 + $0.15
    assert cost == pytest.approx(0.45)
    led = spend.load()
    assert led["calls"] == 1 and led["total_usd"] == pytest.approx(0.45)


def test_budget_stop(ledger):
    spend.check_budget()
    spend.record("claude-sonnet-4-5-20250929", 400_000, 0)  # $1.20 > $1 cap
    with pytest.raises(spend.BudgetExceeded):
        spend.check_budget()


def test_usage_extraction_handles_cache_and_openai_shapes():
    class U:
        input_tokens, output_tokens, cache_creation_input_tokens, cache_read_input_tokens = 100, 20, 50, 1000

    assert spend._usage({"usage": U()}) == (250, 20)  # cache reads billed at 10%
    assert spend._usage({"usage": {"prompt_tokens": 7, "completion_tokens": 3}}) == (7, 3)
    assert spend._usage({}) == (0, 0)
