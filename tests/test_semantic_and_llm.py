import pytest
from pydantic import BaseModel

from mnemis.llm import _extract_json
from mnemis.memory.extraction import describe_fact
from mnemis.memory.semantic import normalize_value
from mnemis.memory.types import CANONICAL_KEYS, MemoryType, RecallConfig


def test_normalize_value_ignores_case_whitespace_order():
    assert normalize_value("  Moderate ") == normalize_value("moderate")
    assert normalize_value(["Tobacco", "fossil fuels"]) == normalize_value(["fossil  fuels", "tobacco"])
    assert normalize_value(62) == 62
    assert normalize_value("video_call") == normalize_value("Video call")


def test_canonical_keys_cover_every_memory_type():
    assert set(CANONICAL_KEYS) == set(MemoryType)


def test_describe_fact():
    assert describe_fact("risk_profile", "risk_tolerance", "moderate") == "Client risk tolerance (risk profile): moderate."


def test_extract_json_variants():
    class M(BaseModel):
        a: int

    for raw in ['{"a": 1}', 'Sure!\n```json\n{"a": 1}\n```', 'prefix {"a": 1} suffix']:
        assert M.model_validate_json(_extract_json(raw)).a == 1
    with pytest.raises(ValueError):
        _extract_json("no json here")


def test_eval_configs_parse():
    from evals.fact_recall import load_configs
    cfgs = load_configs()
    assert {"baseline", "tuned"} <= set(cfgs)
    assert list(cfgs) == ["baseline", "+memory", "tuned"]
    assert cfgs["baseline"].use_semantic is False and cfgs["tuned"].active_only is True
    assert isinstance(cfgs["tuned"], RecallConfig)
