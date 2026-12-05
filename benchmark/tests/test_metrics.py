import pytest

from ragbench.metrics import aggregate, bootstrap_ci, paired_bootstrap, score_question
from ragbench.schema import gold_covered


def test_gold_covered_prefix_rules():
    assert gold_covered(["법:제5조:1"], "법:제5조")
    assert gold_covered(["법:제5조"], "법:제5조")
    assert not gold_covered(["법:제5조의2:1"], "법:제5조")
    assert not gold_covered(["법:제5조"], "법:제5조:1")  # 항 단위 정답은 그 항을 담아야 맞음


def test_single_gold():
    r = score_question(["법:제1조"], [["법:제9조"], ["법:제1조"], ["법:제1조"]], [1, 3])
    assert r["recall@1"] == 0 and r["recall@3"] == 1 and r["mrr"] == 0.5
    assert r["ndcg@3"] == pytest.approx(1 / 1.5849625, rel=1e-6)  # 중복 청크는 gain 0


def test_multi_gold_partial_recall():
    r = score_question(["법:제1조", "법:제2조"], [["법:제1조:1"], ["법:제7조"]], [1, 5])
    assert r["recall@1"] == 0.5 and r["recall@5"] == 0.5 and r["hit@5"] == 1 and r["mrr"] == 1


def test_no_hit():
    r = score_question(["법:제1조"], [], [5])
    assert r == {"recall@5": 0.0, "hit@5": 0.0, "ndcg@5": 0.0, "mrr": 0.0}


def test_bootstrap_and_paired():
    m, lo, hi = bootstrap_ci([0, 1] * 50)
    assert m == 0.5 and lo < 0.5 < hi
    d = paired_bootstrap([0] * 100, [1] * 60 + [0] * 40)
    assert d["diff"] == pytest.approx(0.6) and d["lo"] > 0
    same = paired_bootstrap([0, 1] * 50, [0, 1] * 50)
    assert same["diff"] == 0


def test_aggregate_by_type():
    rows = [{"qtype": "a", "m": 1.0}, {"qtype": "a", "m": 0.0}, {"qtype": "b", "m": 1.0}]
    agg = aggregate(rows, ["m"])
    assert agg["overall"]["n"] == 3 and agg["by_type"]["a"]["m"]["mean"] == 0.5
