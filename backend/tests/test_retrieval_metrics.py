"""检索指标的纯函数测试（不依赖 LLM / ChromaDB）。"""
from evaluation.retrieval_eval import _metrics


def test_hit_at_first_rank():
    m = _metrics(["A", "B", "C"], ["A"], [1, 3, 5])
    assert m["recall@1"] == 1.0
    assert m["recall@5"] == 1.0
    assert m["precision@1"] == 1.0
    assert m["hit_rate@1"] == 1.0
    assert m["mrr"] == 1.0


def test_hit_at_third_rank():
    m = _metrics(["X", "Y", "A"], ["A"], [1, 3])
    assert m["recall@1"] == 0.0
    assert m["recall@3"] == 1.0
    assert abs(m["mrr"] - 1 / 3) < 1e-9


def test_multiple_relevant_docs_partial_recall():
    m = _metrics(["A", "X", "B"], ["A", "B", "C"], [1, 3])
    assert abs(m["recall@1"] - 1 / 3) < 1e-9
    assert abs(m["recall@3"] - 2 / 3) < 1e-9
    assert abs(m["precision@3"] - 2 / 3) < 1e-9
    assert m["mrr"] == 1.0


def test_no_hit_and_empty_relevant():
    m = _metrics(["X", "Y"], ["A"], [1, 3])
    assert m["recall@1"] == 0.0
    assert m["hit_rate@3"] == 0.0
    assert m["mrr"] == 0.0

    empty = _metrics(["X"], [], [1])
    assert empty["recall@1"] == 0.0
    assert empty["mrr"] == 0.0


def test_precision_uses_returned_count_not_k():
    # full 链路去重后可能返回不足 k 条，precision 的分母是实际返回条数
    m = _metrics(["A"], ["A"], [5])
    assert m["recall@5"] == 1.0
    assert m["precision@5"] == 1.0
