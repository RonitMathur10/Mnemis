"""Shared vocabulary for the three memory tiers."""
from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field

MARKET = "__market__"  # client_id used for market-wide episodic events


class EventType(StrEnum):
    INTERACTION = "interaction"
    PORTFOLIO_ANALYSIS = "portfolio_analysis"
    TAX_REVIEW = "tax_review"
    MARKET_EVENT = "market_event"
    REBALANCE = "rebalance"
    PLANNING_SESSION = "planning_session"


class Outcome(StrEnum):
    SUCCESS = "success"
    FAILURE = "failure"
    NEUTRAL = "neutral"
    PENDING = "pending"


class MemoryType(StrEnum):
    CLIENT_PROFILE = "client_profile"
    FINANCIAL_GOAL = "financial_goal"
    RISK_PROFILE = "risk_profile"
    INVESTMENT_PHILOSOPHY = "investment_philosophy"
    TAX_SITUATION = "tax_situation"
    COMMUNICATION_PREFERENCE = "communication_preference"
    REGULATORY_CONSTRAINTS = "regulatory_constraints"


class RelationType(StrEnum):
    BELONGS_TO = "belongs_to"
    DEPENDS_ON = "depends_on"
    SUPPORTS = "supports"
    CONFLICTS_WITH = "conflicts_with"
    SUPERSEDES = "supersedes"


class ProcedureStatus(StrEnum):
    CANDIDATE = "candidate"
    TESTING = "testing"
    PROVEN = "proven"
    RETIRED = "retired"


# Canonical fact keys. The extractor is told to reuse these so that a changed value
# lands on the same (client_id, key) and triggers versioning instead of a duplicate.
CANONICAL_KEYS: dict[MemoryType, list[str]] = {
    MemoryType.CLIENT_PROFILE: [
        "age", "occupation", "employer", "marital_status", "children", "dependents",
        "state_of_residence", "annual_income", "health_notes",
    ],
    MemoryType.FINANCIAL_GOAL: [
        "retirement_age", "retirement_income_target", "college_funding", "home_purchase",
        "major_purchase", "legacy_goal", "emergency_fund_target", "goal_priority",
    ],
    MemoryType.RISK_PROFILE: [
        "risk_tolerance", "risk_capacity", "time_horizon_years", "max_drawdown_comfort",
        "liquidity_needs",
    ],
    MemoryType.INVESTMENT_PHILOSOPHY: [
        "style_preference", "esg_preference", "excluded_sectors", "active_vs_passive",
        "concentrated_position_view", "crypto_view",
    ],
    MemoryType.TAX_SITUATION: [
        "federal_bracket", "state_tax", "filing_status", "deductions", "tax_loss_harvesting",
        "retirement_account_contributions", "equity_compensation",
    ],
    MemoryType.COMMUNICATION_PREFERENCE: [
        "contact_frequency", "preferred_channel", "best_time", "report_detail_level",
        "involve_spouse",
    ],
    MemoryType.REGULATORY_CONSTRAINTS: [
        "restricted_securities", "insider_status", "trading_blackout", "account_restrictions",
        "accredited_investor",
    ],
}


class RecallConfig(BaseModel):
    """Knobs for MemoryManager.recall. The fact-recall eval sweeps these."""

    name: str = "default"
    # episodic
    use_episodic: bool = True
    episodic_k: int = 5
    episodic_text: str = Field("summary", description="'summary' or 'transcript' shown to the LLM")
    use_decay: bool = True
    decay_mode: str | None = None  # None => settings.decay_mode
    decay_days: float | None = None  # None => settings.decay_days
    include_market_events: bool = True
    # semantic
    use_semantic: bool = True
    semantic_k: int = 10
    active_only: bool = True  # versioning: hide archived (superseded) facts
    include_profile_snapshot: bool = False  # always include all active facts of key types
    use_graph: bool = False
    graph_depth: int = 1
    # reranking (Voyage) across episodic + semantic candidates
    use_rerank: bool = False
    rerank_candidates: int = 30
    rerank_top_n: int = 10
    # procedural + records
    use_procedural: bool = True
    procedural_k: int = 2
    use_records: bool = False
    records_k: int = 5
