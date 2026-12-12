from mnemis.memory.procedural import (ProcedureRules, beta_confidence, cosine, greedy_cluster, next_status,
                                      should_refine)
from mnemis.memory.types import ProcedureStatus as S


def test_beta_confidence():
    assert beta_confidence(0, 0) == 0.5
    assert beta_confidence(15, 15) > beta_confidence(5, 5) > 0.5
    assert beta_confidence(0, 10) < 0.1


def test_status_lifecycle():
    assert next_status(0, 0) == S.CANDIDATE
    assert next_status(3, 4) == S.TESTING
    assert next_status(14, 15) == S.TESTING  # needs 15 successes
    assert next_status(15, 18) == S.PROVEN
    assert next_status(15, 30) == S.TESTING  # 50% rate is below 70%
    assert next_status(2, 10) == S.RETIRED


def test_custom_rules():
    r = ProcedureRules(proven_min_successes=3, proven_min_rate=0.6)
    assert next_status(3, 4, r) == S.PROVEN


def test_refine_trigger():
    assert should_refine(5, 4, 10)
    assert not should_refine(4, 4, 10)
    assert not should_refine(5, 9, 14)  # still a good success rate


def test_greedy_cluster_separates_directions():
    vecs = [[1, 0, 0], [0.98, 0.05, 0], [0, 1, 0], [0.02, 0.99, 0], [0.97, 0, 0.1], [0, 0, 1]]
    clusters = greedy_cluster(vecs, 0.9)
    assert sorted(map(sorted, clusters)) == [[0, 1, 4], [2, 3], [5]]
    assert clusters[0] == [0, 1, 4]  # largest first


def test_cosine():
    assert cosine([1, 0], [1, 0]) == 1.0
    assert abs(cosine([1, 0], [0, 1])) < 1e-9


def test_combine_and_best_match():
    from mnemis.memory.procedural import best_match, combine
    a, b = [1, 0], [0, 1]
    assert cosine(combine(a, b), combine(a, b)) == 1.0
    assert abs(cosine(combine(a, a), combine(a, b)) - 0.5) < 1e-9  # mean of the two cosines (1 and 0)
    assert best_match([1, 0.1], {"x": [1, 0], "y": [0, 1]})[0] == "x"
    assert best_match([1, 0], {}) == (None, 0.0)
