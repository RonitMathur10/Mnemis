"""Does procedural learning recover the planted strategies?

    python -m data.gen.load strategies && python -m evals.procedural_check

For each hidden situation: was a procedure learned whose trigger matches it, how similar are its steps to the
true playbook, and did it reach `proven` with a high success rate?
"""
from __future__ import annotations

import json

from data.gen.common import out_dir
from evals.common import md_table, save_run
from mnemis.db import get_db
from mnemis.embeddings import embed_documents
from mnemis.memory.procedural import ProceduralMemory, cosine

if __name__ == "__main__":
    pm = ProceduralMemory(get_db())
    learned = pm.learn()
    print(f"learned {len(learned)} new procedures")
    procs = pm.list()
    truth = json.loads((out_dir() / "strategies_truth.json").read_text())
    keys = list(truth)
    t_sit = embed_documents([truth[k]["situation"] for k in keys])
    t_steps = embed_documents([" -> ".join(truth[k]["true"]) for k in keys])
    p_trig = embed_documents([p["trigger_description"] for p in procs]) if procs else []
    p_steps = embed_documents([" -> ".join(p["steps"]) for p in procs]) if procs else []
    rows, recovered, proven = [], 0, 0
    for i, k in enumerate(keys):
        if not procs:
            rows.append([k, "-", 0.0, 0.0, "-", "-"])
            continue
        j = max(range(len(procs)), key=lambda x: cosine(t_sit[i], p_trig[x]))
        p = procs[j]
        sit_sim, step_sim = cosine(t_sit[i], p_trig[j]), cosine(t_steps[i], p_steps[j])
        ok = sit_sim >= 0.75 and step_sim >= 0.80
        recovered += ok
        proven += ok and p["status"] == "proven"
        rows.append([k, p["name"], sit_sim, step_sim, p["status"], f"{p['success_count']}/{p['attempt_count']}"])
    print(f"recovered {recovered}/{len(keys)}, proven {proven}/{len(keys)}")
    md = (f"# Procedural learning check\n\nrecovered {recovered}/{len(keys)} planted strategies; "
          f"{proven}/{len(keys)} reached proven.\n\n"
          + md_table(["situation", "learned procedure", "trigger sim", "steps sim", "status", "successes"], rows))
    save_run("procedural_check", {"recovered": recovered, "proven": proven, "n": len(keys)}, md)
