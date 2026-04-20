"""Content-based recommender using TF-IDF over item text features.

The model represents each item by a TF-IDF vector over its category + tags
text. A user profile is built as the (optionally weighted) mean of the
TF-IDF vectors of items the user has clicked. Recommendations are the items
with the highest cosine similarity to the user profile.

This baseline is strong in the zero-shot / few-shot regime because it does
not need interaction data for unseen items -- content alone is enough to
place them in the similarity space. Its ceiling is capped, though: two items
with identical tags are treated as interchangeable, even when user behavior
says otherwise. See :class:`PrototypicalRecommender` for a model that learns
a behavior-aware metric on top of the same features.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence, Set

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


class ContentBasedRecommender:
    """TF-IDF cosine-similarity recommender over item text features."""

    def __init__(
        self,
        text_column: str = "text",
        min_df: int = 1,
        max_features: Optional[int] = 2048,
    ) -> None:
        self.text_column = text_column
        self.vectorizer = TfidfVectorizer(
            min_df=min_df,
            max_features=max_features,
            token_pattern=r"(?u)\b[A-Za-z_][A-Za-z0-9_-]+\b",
        )
        self.item_vectors_ = None  # type: ignore[assignment]
        self.item_ids_: np.ndarray = np.array([])
        self.id_to_row_: dict = {}

    def fit(self, items: pd.DataFrame) -> "ContentBasedRecommender":
        """Build the TF-IDF matrix over the full item catalog.

        Parameters
        ----------
        items : pandas.DataFrame
            Must contain ``item_id`` and the text column given to the
            constructor (default ``"text"``).
        """
        if self.text_column not in items.columns:
            raise ValueError(f"items must have a '{self.text_column}' column")
        item_ids = items["item_id"].to_numpy()
        texts = items[self.text_column].fillna("").astype(str).tolist()
        matrix = self.vectorizer.fit_transform(texts)
        # L2-normalize rows so a dot product yields cosine similarity.
        matrix = normalize(matrix, norm="l2", axis=1, copy=False)
        self.item_vectors_ = matrix
        self.item_ids_ = np.asarray(item_ids)
        self.id_to_row_ = {int(x): i for i, x in enumerate(self.item_ids_)}
        return self

    def _user_profile(self, support_items: Sequence[int]) -> Optional[np.ndarray]:
        if self.item_vectors_ is None:
            raise RuntimeError("Call fit() first")
        rows = [self.id_to_row_[int(i)] for i in support_items if int(i) in self.id_to_row_]
        if not rows:
            return None
        sub = self.item_vectors_[rows]
        profile = np.asarray(sub.mean(axis=0))
        # Normalize profile -- mean of L2-normalized vectors is not itself L2.
        norm = np.linalg.norm(profile)
        if norm > 0:
            profile = profile / norm
        return profile.reshape(1, -1)

    def recommend(
        self,
        user_id: int,  # noqa: ARG002 -- accepted for API parity
        support_items: Sequence[int],
        k: int = 10,
        exclude: Optional[Iterable[int]] = None,
    ) -> list:
        """Return the top-k item IDs for this user's support set.

        When ``support_items`` is empty the model has no signal and returns a
        deterministic fallback (the first ``k`` items by ID). This mirrors the
        production reality that a pure content baseline cannot personalize
        without at least one observed click.
        """
        if self.item_vectors_ is None:
            raise RuntimeError("Call fit() first")
        profile = self._user_profile(support_items)
        excluded: Set[int] = set(int(x) for x in exclude) if exclude else set()
        if profile is None:
            # No support -- return popularity-free fallback.
            out = [int(x) for x in self.item_ids_ if int(x) not in excluded]
            return out[:k]
        raw = self.item_vectors_ @ profile.T
        if hasattr(raw, "toarray"):
            scores = raw.toarray().ravel()
        else:
            scores = np.asarray(raw).ravel()
        if excluded:
            mask = np.array([int(x) in excluded for x in self.item_ids_])
            scores[mask] = -np.inf
        # Argpartition is faster than a full argsort when k << n.
        n = len(scores)
        if k >= n:
            order = np.argsort(-scores)
        else:
            top_idx = np.argpartition(-scores, k)[:k]
            order = top_idx[np.argsort(-scores[top_idx])]
        return [int(self.item_ids_[i]) for i in order[:k]]
