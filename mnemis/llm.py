"""LLM access (Claude via LlamaIndex; Fireworks for consistency checks) with JSON output + disk cache."""
from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from typing import TypeVar

from llama_index.core.llms import LLM, ChatMessage
from llama_index.llms.anthropic import Anthropic
from llama_index.llms.fireworks import Fireworks
from pydantic import BaseModel, ValidationError

from mnemis.config import get_settings
from mnemis.spend import check_budget, install

install()  # price every LLM response into .cache/spend.json

T = TypeVar("T", bound=BaseModel)


@lru_cache
def get_llm(model: str | None = None, max_tokens: int = 2048, temperature: float = 0.0) -> LLM:
    s = get_settings()
    return Anthropic(model=model or s.llm_model, api_key=s.anthropic_api_key or None,
                     max_tokens=max_tokens, temperature=temperature, timeout=120)


@lru_cache
def get_consistency_llm() -> LLM:
    s = get_settings()
    if s.consistency_provider == "fireworks":
        return Fireworks(model=s.consistency_model, api_key=s.fireworks_api_key or None,
                         max_tokens=1024, temperature=0.0)
    return get_llm(s.llm_model, max_tokens=1024)


def _model_name(llm: LLM) -> str:
    return getattr(llm, "model", llm.__class__.__name__)


def _extract_json(text: str) -> str:
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fenced:
        text = fenced.group(1)
    starts = [i for i in (text.find("{"), text.find("[")) if i != -1]
    if not starts:
        raise ValueError("no JSON found in LLM output")
    start = min(starts)
    end = max(text.rfind("}"), text.rfind("]"))
    return text[start : end + 1]


def _cache_path(key: str):
    d = get_settings().cache_dir / "llm"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{key}.json"


def llm_json(prompt: str, schema: type[T], *, llm: LLM | None = None, system: str | None = None,
             cache: bool = True, retries: int = 2) -> T:
    """Ask for JSON matching `schema`; validate; cache the raw JSON by (model, system, prompt, schema)."""
    llm = llm or get_llm()
    schema_json = json.dumps(schema.model_json_schema(), separators=(",", ":"))
    sys_msg = (system or "You are a precise assistant.") + (
        "\nRespond with ONLY a JSON object that validates against this JSON schema, no prose:\n" + schema_json
    )
    key = hashlib.sha256("\x1f".join([_model_name(llm), sys_msg, prompt]).encode()).hexdigest()[:40]
    path = _cache_path(key)
    if cache and path.exists():
        try:
            return schema.model_validate_json(path.read_text())
        except ValidationError:
            path.unlink()

    check_budget()
    messages = [ChatMessage(role="system", content=sys_msg), ChatMessage(role="user", content=prompt)]
    last_err: Exception | None = None
    for _ in range(retries + 1):
        raw = llm.chat(messages).message.content or ""
        try:
            obj = schema.model_validate_json(_extract_json(raw))
            if cache:
                path.write_text(obj.model_dump_json())
            return obj
        except (ValueError, ValidationError) as e:
            last_err = e
            messages += [ChatMessage(role="assistant", content=raw),
                         ChatMessage(role="user", content=f"That was not valid JSON for the schema: {e}. "
                                                         "Return only the corrected JSON object.")]
    raise RuntimeError(f"LLM did not return valid JSON for {schema.__name__}: {last_err}")


def llm_text(prompt: str, *, llm: LLM | None = None, system: str | None = None, cache: bool = True,
             max_tokens: int | None = None) -> str:
    llm = llm or get_llm(max_tokens=max_tokens or 2048)
    sys_msg = system or "You are a helpful assistant."
    key = hashlib.sha256("\x1f".join([_model_name(llm), sys_msg, prompt, "text"]).encode()).hexdigest()[:40]
    path = _cache_path(key)
    if cache and path.exists():
        return json.loads(path.read_text())["text"]
    check_budget()
    out = llm.chat([ChatMessage(role="system", content=sys_msg), ChatMessage(role="user", content=prompt)])
    text = out.message.content or ""
    if cache:
        path.write_text(json.dumps({"text": text}))
    return text
