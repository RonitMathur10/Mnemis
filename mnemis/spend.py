"""Cumulative LLM spend ledger + hard budget stop.

Every LLM response (including the agents' calls) is priced from its token usage and added to
.cache/spend.json. Cached responses cost nothing. `check_budget()` raises once BUDGET_USD is reached.

    python -m mnemis.spend            # show spend so far
    python -m mnemis.spend --reset    # zero the ledger
"""
from __future__ import annotations

import json
import threading

from llama_index.core.instrumentation import get_dispatcher
from llama_index.core.instrumentation.event_handlers import BaseEventHandler
from llama_index.core.instrumentation.events.llm import LLMChatEndEvent

from mnemis.config import get_settings

# USD per 1M tokens (input, output). Anthropic first-party list prices.
PRICES: dict[str, tuple[float, float]] = {
    "claude-sonnet-4-5-20250929": (3.0, 15.0),
    "claude-sonnet-4-5": (3.0, 15.0),
    "claude-sonnet-4-20250514": (3.0, 15.0),
    # Fireworks serverless (approximate -- check fireworks.ai/pricing)
    "accounts/fireworks/models/deepseek-v3": (0.9, 0.9),
}
DEFAULT_PRICE = (3.0, 15.0)


class BudgetExceeded(RuntimeError):
    pass


_lock = threading.Lock()


def _path():
    d = get_settings().cache_dir
    d.mkdir(parents=True, exist_ok=True)
    return d / "spend.json"


def load() -> dict:
    p = _path()
    if p.exists():
        return json.loads(p.read_text())
    return {"total_usd": 0.0, "calls": 0, "by_model": {}}


def _usage(raw) -> tuple[int, int]:
    """Extract (input, output) tokens from an Anthropic or OpenAI-style raw response."""
    u = raw.get("usage") if isinstance(raw, dict) else getattr(raw, "usage", None)
    if u is None:
        return 0, 0
    get = (lambda k: u.get(k)) if isinstance(u, dict) else (lambda k: getattr(u, k, None))
    inp = (get("input_tokens") or get("prompt_tokens") or 0) + (get("cache_creation_input_tokens") or 0)
    cached = get("cache_read_input_tokens") or 0
    out = get("output_tokens") or get("completion_tokens") or 0
    return int(inp + 0.1 * cached), int(out)


def record(model: str, input_tokens: int, output_tokens: int) -> float:
    pin, pout = PRICES.get(model, DEFAULT_PRICE)
    cost = (input_tokens * pin + output_tokens * pout) / 1e6
    with _lock:
        led = load()
        led["total_usd"] = round(led["total_usd"] + cost, 6)
        led["calls"] += 1
        m = led["by_model"].setdefault(model, {"usd": 0.0, "input_tokens": 0, "output_tokens": 0, "calls": 0})
        m["usd"] = round(m["usd"] + cost, 6)
        m["input_tokens"] += input_tokens
        m["output_tokens"] += output_tokens
        m["calls"] += 1
        _path().write_text(json.dumps(led, indent=2))
    return cost


def check_budget() -> None:
    spent, cap = load()["total_usd"], get_settings().budget_usd
    if spent >= cap:
        raise BudgetExceeded(f"LLM budget reached: ${spent:.2f} spent of ${cap:.2f} (BUDGET_USD). "
                             "Raise BUDGET_USD in .env or reset with `python -m mnemis.spend --reset`.")


class _SpendHandler(BaseEventHandler):
    @classmethod
    def class_name(cls) -> str:
        return "MnemisSpendHandler"

    def handle(self, event, **kwargs):  # noqa: ANN001
        if isinstance(event, LLMChatEndEvent) and event.response is not None:
            raw = event.response.raw or {}
            model = (raw.get("model") if isinstance(raw, dict) else getattr(raw, "model", None)) or "unknown"
            i, o = _usage(raw)
            if i or o:
                record(model, i, o)


_installed = False


def install() -> None:
    global _installed
    if not _installed:
        get_dispatcher().add_event_handler(_SpendHandler())
        _installed = True


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true")
    a = ap.parse_args()
    if a.reset:
        _path().write_text(json.dumps({"total_usd": 0.0, "calls": 0, "by_model": {}}, indent=2))
    led = load()
    print(f"spent ${led['total_usd']:.2f} of ${get_settings().budget_usd:.2f} across {led['calls']} LLM calls")
    for m, v in led["by_model"].items():
        print(f"  {m}: ${v['usd']:.2f}  ({v['input_tokens']:,} in / {v['output_tokens']:,} out, {v['calls']} calls)")
