"""
cold_start_recommender
======================

Few-shot / meta-learning recommenders for the new-user and new-item cold-start
problem, with TF-IDF and matrix-factorization baselines for comparison.

Public surface
--------------
- :func:`generate_interactions`  : synthetic interaction dataset with item features.
- :class:`ContentBasedRecommender`: TF-IDF cosine similarity baseline.
- :class:`MatrixFactorization`   : from-scratch SGD matrix factorization.
- :class:`PrototypicalRecommender`: meta-learned prototypical network (optional torch).
- :func:`recall_at_k`, :func:`ndcg_at_k`, :func:`mrr`: ranking metrics.
"""

from .data import generate_interactions, cold_start_split
from .evaluation import recall_at_k, ndcg_at_k, mrr, evaluate_recommender
from .baselines.content_based import ContentBasedRecommender
from .baselines.mf import MatrixFactorization

try:  # pragma: no cover - torch is an optional dependency
    from .prototypical import PrototypicalRecommender
except Exception:  # noqa: BLE001
    PrototypicalRecommender = None  # type: ignore[assignment]

__all__ = [
    "generate_interactions",
    "cold_start_split",
    "recall_at_k",
    "ndcg_at_k",
    "mrr",
    "evaluate_recommender",
    "ContentBasedRecommender",
    "MatrixFactorization",
    "PrototypicalRecommender",
]

__version__ = "0.1.0"
