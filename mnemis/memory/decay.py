"""Time-decay weighting for episodic retrieval.

adjusted_score = similarity * exp(-days_old / tau)

mode="half_life": tau = H / ln 2, so relevance halves every H days (default H=30).
mode="literal":   tau = H, i.e. exactly e^(-days/30) (loses ~63% per 30 days).
"""
from __future__ import annotations

import math
import re
from datetime import datetime, timedelta

from mnemis.config import get_settings


def tau(mode: str | None = None, days: float | None = None) -> float:
    s = get_settings()
    mode = mode or s.decay_mode
    days = days if days is not None else s.decay_days
    if mode == "half_life":
        return days / math.log(2)
    if mode == "literal":
        return days
    raise ValueError(f"unknown decay mode {mode!r}")


def decay_factor(days_old: float, mode: str | None = None, days: float | None = None) -> float:
    return math.exp(-max(days_old, 0.0) / tau(mode, days))


def adjusted_score(similarity: float, days_old: float, mode: str | None = None, days: float | None = None) -> float:
    return similarity * decay_factor(days_old, mode, days)


def mongo_decay_stages(now: datetime, t: float, ts_field: str = "$timestamp") -> list[dict]:
    """Aggregation stages computing days_old, decay and adjusted_score (expects `similarity`)."""
    return [
        {"$addFields": {"days_old": {"$max": [0, {"$divide": [{"$subtract": [now, ts_field]}, 86_400_000]}]}}},
        {"$addFields": {"decay": {"$exp": {"$divide": [{"$multiply": [-1, "$days_old"]}, t]}}}},
        {"$addFields": {"adjusted_score": {"$multiply": ["$similarity", "$decay"]}}},
    ]


_UNITS = {"d": 1, "day": 1, "w": 7, "week": 7, "m": 30, "month": 30, "y": 365, "year": 365}


def parse_window(text: str, now: datetime) -> tuple[datetime, datetime] | None:
    """'3m', 'last 3 months', 'past 2 weeks', 'last year' -> (start, now)."""
    t = text.strip().lower()
    m = re.fullmatch(r"(\d+)\s*([dwmy])", t)
    if m:
        n, unit = int(m.group(1)), m.group(2)
    else:
        m = re.search(r"(?:last|past|previous)\s+(\d+|a|one|two|three|six|twelve)?\s*(day|week|month|year)s?", t)
        if not m:
            return None
        words = {None: 1, "a": 1, "one": 1, "two": 2, "three": 3, "six": 6, "twelve": 12}
        raw = m.group(1)
        n = int(raw) if raw and raw.isdigit() else words[raw]
        unit = m.group(2)
    return now - timedelta(days=n * _UNITS[unit]), now
