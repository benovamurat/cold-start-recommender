"""Ranking metrics for cold-start evaluation.

All metrics take an iterable of predicted item IDs (ordered by descending
score) and a set or list of ground-truth item IDs that the user actually
interacted with in the hold-out period.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

import numpy as np


def _truncate(predicted: Sequence[int], k: int) -> List[int]:
    if k <= 0:
        return []
    return list(predicted[:k])


def recall_at_k(predicted: Sequence[int], ground_truth: Iterable[int], k: int) -> float:
    """Fraction of ground-truth items present in the top-k predictions.

    Returns 0.0 when the ground-truth set is empty. Otherwise returns a float
    in [0, 1].
    """
    truth = set(int(x) for x in ground_truth)
    if not truth:
        return 0.0
    top = _truncate(predicted, k)
    hits = sum(1 for item in top if int(item) in truth)
    return hits / len(truth)


def ndcg_at_k(predicted: Sequence[int], ground_truth: Iterable[int], k: int) -> float:
    """Normalized discounted cumulative gain at rank k with binary relevance.

    Uses the standard formulation: DCG = sum_i rel_i / log2(i + 2), where ``i``
    is a 0-indexed rank. The ideal DCG (IDCG) caps the number of relevant
    items at ``k``.
    """
    truth = set(int(x) for x in ground_truth)
    if not truth or k <= 0:
        return 0.0
    top = _truncate(predicted, k)
    dcg = 0.0
    for i, item in enumerate(top):
        if int(item) in truth:
            dcg += 1.0 / np.log2(i + 2)
    ideal_hits = min(len(truth), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))
    if idcg == 0.0:
        return 0.0
    return float(dcg / idcg)


def mrr(predicted: Sequence[int], ground_truth: Iterable[int]) -> float:
    """Reciprocal rank of the first relevant item.

    Returns 0.0 if none of the ground-truth items appear in ``predicted``.
    """
    truth = set(int(x) for x in ground_truth)
    if not truth:
        return 0.0
    for i, item in enumerate(predicted):
        if int(item) in truth:
            return 1.0 / (i + 1)
    return 0.0


def evaluate_recommender(
    recommender,
    support: Dict[int, Sequence[int]],
    query: Dict[int, Sequence[int]],
    k: int = 5,
    exclude_support: bool = True,
) -> Dict[str, float]:
    """Average recall@k, nDCG@k, and MRR across a user set.

    The recommender must expose ``recommend(user_id, support_items, k, exclude)``
    returning an ordered list of item IDs. ``support_items`` is the support set
    for that user (the early interactions the model may condition on).
    """
    recalls: List[float] = []
    ndcgs: List[float] = []
    mrrs: List[float] = []
    for user_id, query_items in query.items():
        sup_items = support.get(user_id, [])
        exclude = set(int(x) for x in sup_items) if exclude_support else set()
        preds = recommender.recommend(
            user_id=int(user_id),
            support_items=list(sup_items),
            k=k,
            exclude=exclude,
        )
        recalls.append(recall_at_k(preds, query_items, k))
        ndcgs.append(ndcg_at_k(preds, query_items, k))
        mrrs.append(mrr(preds, query_items))

    return {
        f"recall@{k}": float(np.mean(recalls)) if recalls else 0.0,
        f"ndcg@{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
        "mrr": float(np.mean(mrrs)) if mrrs else 0.0,
        "n_users": len(recalls),
    }
