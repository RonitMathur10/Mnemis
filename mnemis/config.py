"""Central settings, loaded from environment / .env."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    anthropic_api_key: str = ""
    voyage_api_key: str = ""
    fireworks_api_key: str = ""

    mongodb_uri: str = "mongodb://localhost:27017/?directConnection=true"
    mongodb_db: str = "mnemis"

    # Claude Sonnet 4.5 (released 2025-09-29). Deprecated by Anthropic; retires 2026-11-30.
    llm_model: str = "claude-sonnet-4-5-20250929"
    gen_model: str = "claude-sonnet-4-5-20250929"
    judge_model: str = "claude-sonnet-4-5-20250929"
    consistency_provider: Literal["fireworks", "anthropic"] = "anthropic"
    consistency_model: str = "accounts/fireworks/models/deepseek-v3"

    embed_model: str = "voyage-finance-2"
    embed_dim: int = 1024
    rerank_model: str = "rerank-2.5"

    decay_mode: Literal["half_life", "literal"] = "half_life"
    decay_days: float = 30.0

    # Hard stop for cumulative LLM spend (USD) across all runs, tracked in .cache/spend.json.
    budget_usd: float = 20.0

    cache_dir: Path = ROOT / ".cache"
    generated_dir: Path = ROOT / "data" / "generated"
    reports_dir: Path = ROOT / "evals" / "reports"


@lru_cache
def get_settings() -> Settings:
    return Settings()
