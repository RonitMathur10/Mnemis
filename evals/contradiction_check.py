"""Contradiction detection precision/recall on labeled fact pairs.   python -m evals.contradiction_check"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from data.gen.common import read_jsonl
from evals.common import md_table, save_run
from mnemis.config import get_settings
from mnemis.memory.consistency import check_pair

if __name__ == "__main__":
    pairs = read_jsonl("contradiction_pairs.jsonl")
    with ThreadPoolExecutor(6) as ex:
        preds = list(ex.map(lambda p: check_pair(p["a"], p["b"]), pairs))
    tp = sum(p["label"] == "conflict" and j.relation == "conflicts_with" for p, j in zip(pairs, preds))
    fp = sum(p["label"] != "conflict" and j.relation == "conflicts_with" for p, j in zip(pairs, preds))
    fn = sum(p["label"] == "conflict" and j.relation != "conflicts_with" for p, j in zip(pairs, preds))
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    s = get_settings()
    model = s.consistency_model if s.consistency_provider == "fireworks" else s.llm_model
    print(f"precision={prec:.3f} recall={rec:.3f} f1={f1:.3f} ({s.consistency_provider}:{model})")
    errors = [[p["label"], j.relation, p["a"][:60], p["b"][:60]] for p, j in zip(pairs, preds)
              if (p["label"] == "conflict") != (j.relation == "conflicts_with")]
    md = (f"# Contradiction detection\n\nmodel: {s.consistency_provider}:{model}, n={len(pairs)}\n\n"
          + md_table(["precision", "recall", "f1"], [[prec, rec, f1]]) + "\n\n## Errors\n"
          + (md_table(["label", "predicted", "a", "b"], errors) if errors else "none"))
    save_run("contradiction_check", {"precision": prec, "recall": rec, "f1": f1}, md)
