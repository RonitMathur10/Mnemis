from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from mnemis.config import get_settings
from mnemis.db import get_db


def save_run(eval_name: str, summary: dict, report_md: str, db_name: str | None = None) -> Path:
    ts = datetime.now(UTC)
    path = get_settings().reports_dir / f"{eval_name}_{ts:%Y%m%d_%H%M%S}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report_md)
    try:
        get_db(db_name).eval_runs.insert_one({"eval": eval_name, "created_at": ts, "summary": summary,
                                              "report_path": str(path)})
    except Exception as e:  # noqa: BLE001 - reporting must not fail the run
        print(f"(could not write eval_runs: {e})")
    print(f"report -> {path}")
    return path


def md_table(headers: list[str], rows: list[list]) -> str:
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)  # noqa: E731
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in rows]
    return "\n".join(out)


def percentile(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    k = (len(s) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)
