"""Tests for ranking metrics."""

import pytest

from cold_start_recommender.evaluation import mrr, ndcg_at_k, recall_at_k


def test_recall_bounds():
    assert recall_at_k([1, 2, 3], [2], k=3) == 1.0
    assert recall_at_k([1, 2, 3], [4], k=3) == 0.0
    r = recall_at_k([1, 2, 3, 4], [2, 5], k=3)
    assert 0.0 <= r <= 1.0
    assert r == pytest.approx(0.5)


def test_recall_empty_truth():
    assert recall_at_k([1, 2], [], k=2) == 0.0


def test_ndcg_monotonic_in_position():
    # A hit at the top scores higher than a hit at the bottom.
    high = ndcg_at_k([1, 2, 3], [1], k=3)
    low = ndcg_at_k([3, 2, 1], [1], k=3)
    assert high > low
    assert 0.0 <= low <= 1.0
    assert high == pytest.approx(1.0)


def test_ndcg_boundary_conditions():
    # k=0 should be defined and return 0.
    assert ndcg_at_k([1, 2], [1], k=0) == 0.0
    # Empty ground truth should return 0.
    assert ndcg_at_k([1, 2], [], k=2) == 0.0
    # Perfect ordering with multiple hits -> 1.0
    assert ndcg_at_k([1, 2, 3], [1, 2], k=3) == pytest.approx(1.0)


def test_mrr_basic():
    assert mrr([4, 5, 1], [1]) == pytest.approx(1 / 3)
    assert mrr([1, 2, 3], [1]) == pytest.approx(1.0)
    assert mrr([1, 2, 3], [9]) == 0.0
