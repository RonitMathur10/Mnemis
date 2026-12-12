from data.gen.clients import make_client, unique_names
from data.gen.common import rng
from data.gen.episodes import FACTS, plan_client
from data.gen.records import template_records
from data.gen.strategies import SITUATIONS


def test_clients_deterministic_and_unique():
    a = unique_names(rng(1), [make_client(rng(1), i) for i in range(1, 3)])
    b = unique_names(rng(1), [make_client(rng(1), i) for i in range(1, 3)])
    assert a == b
    r = rng(2)
    many = unique_names(r, [make_client(r, i) for i in range(1, 3000)])
    assert len({c["name"] for c in many}) == len(many)


def test_records_volume():
    r = rng(3)
    clients = [make_client(r, i) for i in range(1, 101)]
    recs = template_records(clients, 4, (3, 6))
    assert 300 <= len(recs) <= 600
    assert len({x["record_id"] for x in recs}) == len(recs)


def test_fact_plan_invariants():
    for i in range(1, 60):
        p = plan_client(rng(i), i)
        eps = p["episodes"]
        seen_initial = {}
        for e in eps:
            for f in e["facts"]:
                if f["kind"] == "initial":
                    seen_initial[f["key"]] = e["index"]
                else:  # an update always comes after the initial mention
                    assert f["key"] in seen_initial and e["index"] > seen_initial[f["key"]]
        for g in p["probe"]["gold_facts"]:
            assert g["key"] in FACTS
            assert g["changed"] == bool(g["stale_values"])
            assert g["current_value"] not in g["stale_values"]
        assert any(g["changed"] for g in p["probe"]["gold_facts"])  # every probe tests versioning
        assert sum(1 for e in eps if e["distractor"]) == 2


def test_strategies_have_true_and_alt():
    for s in SITUATIONS.values():
        assert len(s["true"]) >= 3 and s["alts"]


def test_labeled_strategy_analysis_is_llm_free(monkeypatch):
    import data.gen.strategies as st
    from data.gen.load import labeled_analysis

    monkeypatch.setattr(st, "read_jsonl", lambda name: [{"client_id": "C1", "name": "Ana Silva"}])
    rows = st.make(4, 0.5, 0.85, 0.3, 1)
    for r in rows:
        a = labeled_analysis(r)
        assert a.actions == r["true_actions"] and a.situation and not a.facts
