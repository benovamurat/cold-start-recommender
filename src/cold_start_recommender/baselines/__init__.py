"""Baseline recommenders used as reference points for the few-shot model."""

from .content_based import ContentBasedRecommender
from .mf import MatrixFactorization

__all__ = ["ContentBasedRecommender", "MatrixFactorization"]
