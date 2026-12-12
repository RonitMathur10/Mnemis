import math
from datetime import UTC, datetime, timedelta

import pytest

from mnemis.memory import decay


def test_half_life_halves_every_30_days():
    assert decay.decay_factor(0, "half_life", 30) == 1.0
    assert decay.decay_factor(30, "half_life", 30) == pytest.approx(0.5)
    assert decay.decay_factor(60, "half_life", 30) == pytest.approx(0.25)


def test_literal_formula_matches_spec():
    assert decay.decay_factor(30, "literal", 30) == pytest.approx(math.exp(-1))
    assert decay.adjusted_score(0.8, 45, "literal", 30) == pytest.approx(0.8 * math.exp(-45 / 30))


def test_future_dates_do_not_boost():
    assert decay.decay_factor(-10, "half_life", 30) == 1.0


def test_recent_less_similar_beats_old_more_similar():
    assert decay.adjusted_score(0.80, 10) > decay.adjusted_score(0.95, 180)


@pytest.mark.parametrize("text,days", [("3m", 90), ("last 3 months", 90), ("past 2 weeks", 14),
                                       ("last year", 365), ("last month", 30), ("10d", 10)])
def test_parse_window(text, days):
    now = datetime(2025, 9, 1, tzinfo=UTC)
    start, end = decay.parse_window(text, now)
    assert end == now and now - start == timedelta(days=days)


def test_parse_window_rejects_garbage():
    assert decay.parse_window("whenever", datetime.now(UTC)) is None


def test_mongo_stages_use_tau():
    stages = decay.mongo_decay_stages(datetime(2025, 1, 1, tzinfo=UTC), 43.0)
    assert stages[1]["$addFields"]["decay"]["$exp"]["$divide"][1] == 43.0
