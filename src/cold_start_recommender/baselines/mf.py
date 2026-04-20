"""From-scratch SGD matrix factorization with implicit feedback.

No heavyweight deps: pure numpy. The model factorizes the user-item
interaction matrix into ``U (n_users x d)`` and ``V (n_items x d)`` with
biases, trained on positive interactions plus uniform-random negatives. This
is enough to illustrate the cold-start weakness of collaborative filtering:
users not seen at training time have no row in ``U`` and fall back to the
global bias.

The API mirrors :class:`ContentBasedRecommender` so evaluation code can swap
recommenders without branching.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence, Set

import numpy as np
import pandas as pd


class MatrixFactorization:
    """SGD matrix factorization for implicit feedback.

    Parameters
    ----------
    n_factors : int
        Embedding dimensionality.
    n_epochs : int
        Full passes over the positive interaction list. Each epoch samples a
        matching number of negatives.
    learning_rate : float
    reg : float
        L2 regularization coefficient applied to all parameters.
    n_negatives : int
        Number of sampled negatives per positive interaction per epoch.
    seed : int, optional
    """

    def __init__(
        self,
        n_factors: int = 16,
        n_epochs: int = 20,
        learning_rate: float = 0.01,
        reg: float = 0.02,
        n_negatives: int = 2,
        seed: Optional[int] = 0,
    ) -> None:
        self.n_factors = int(n_factors)
        self.n_epochs = int(n_epochs)
        self.learning_rate = float(learning_rate)
        self.reg = float(reg)
        self.n_negatives = int(n_negatives)
        self.seed = seed

        self.user_factors_: Optional[np.ndarray] = None
        self.item_factors_: Optional[np.ndarray] = None
        self.user_bias_: Optional[np.ndarray] = None
        self.item_bias_: Optional[np.ndarray] = None
        self.global_bias_: float = 0.0
        self.user_ids_: np.ndarray = np.array([])
        self.item_ids_: np.ndarray = np.array([])
        self.user_index_: dict = {}
        self.item_index_: dict = {}
        self.training_loss_: list = []

    # ------------------------------------------------------------------ fit
    def fit(
        self,
        interactions: pd.DataFrame,
        n_users: Optional[int] = None,
        n_items: Optional[int] = None,
    ) -> "MatrixFactorization":
        """Fit the model on a DataFrame of ``user_id, item_id, rating``.

        ``n_users`` / ``n_items`` can be passed to reserve rows/columns for
        IDs not present in the training interactions (so the matrix shape
        matches the full catalog). Users and items outside those ranges get
        fresh rows on the fly.
        """
        required = {"user_id", "item_id"}
        missing = required - set(interactions.columns)
        if missing:
            raise ValueError(f"interactions is missing columns: {missing}")

        observed_users = interactions["user_id"].unique()
        observed_items = interactions["item_id"].unique()
        max_user = int(max(int(observed_users.max()) + 1, n_users or 0))
        max_item = int(max(int(observed_items.max()) + 1, n_items or 0))

        self.user_ids_ = np.arange(max_user)
        self.item_ids_ = np.arange(max_item)
        self.user_index_ = {int(u): int(u) for u in self.user_ids_}
        self.item_index_ = {int(i): int(i) for i in self.item_ids_}

        rng = np.random.default_rng(self.seed)
        d = self.n_factors
        init_scale = 1.0 / np.sqrt(d)
        self.user_factors_ = rng.normal(0, init_scale, size=(max_user, d))
        self.item_factors_ = rng.normal(0, init_scale, size=(max_item, d))
        self.user_bias_ = np.zeros(max_user)
        self.item_bias_ = np.zeros(max_item)
        self.global_bias_ = 0.0

        positives = interactions[["user_id", "item_id"]].to_numpy().astype(int)
        n_pos = len(positives)
        if n_pos == 0:
            return self

        user_item_set: dict = {}
        for u, it in positives:
            user_item_set.setdefault(int(u), set()).add(int(it))

        lr = self.learning_rate
        reg = self.reg
        self.training_loss_ = []

        for epoch in range(self.n_epochs):
            order = rng.permutation(n_pos)
            total_loss = 0.0
            for idx in order:
                u, i = positives[idx]
                # Positive gradient step ------------------------------------
                pred_pos = (
                    self.global_bias_
                    + self.user_bias_[u]
                    + self.item_bias_[i]
                    + float(self.user_factors_[u] @ self.item_factors_[i])
                )
                err_pos = 1.0 - pred_pos
                total_loss += err_pos * err_pos
                pu = self.user_factors_[u].copy()
                self.user_factors_[u] += lr * (err_pos * self.item_factors_[i] - reg * self.user_factors_[u])
                self.item_factors_[i] += lr * (err_pos * pu - reg * self.item_factors_[i])
                self.user_bias_[u] += lr * (err_pos - reg * self.user_bias_[u])
                self.item_bias_[i] += lr * (err_pos - reg * self.item_bias_[i])
                self.global_bias_ += lr * err_pos

                # Negative sampling -----------------------------------------
                seen = user_item_set.get(int(u), set())
                for _ in range(self.n_negatives):
                    j = int(rng.integers(0, max_item))
                    # Rejection-sample until a non-positive is found, but cap
                    # attempts so training never stalls on a prolific user.
                    attempts = 0
                    while j in seen and attempts < 5:
                        j = int(rng.integers(0, max_item))
                        attempts += 1
                    pred_neg = (
                        self.global_bias_
                        + self.user_bias_[u]
                        + self.item_bias_[j]
                        + float(self.user_factors_[u] @ self.item_factors_[j])
                    )
                    err_neg = 0.0 - pred_neg
                    total_loss += err_neg * err_neg
                    pu = self.user_factors_[u].copy()
                    self.user_factors_[u] += lr * (err_neg * self.item_factors_[j] - reg * self.user_factors_[u])
                    self.item_factors_[j] += lr * (err_neg * pu - reg * self.item_factors_[j])
                    self.user_bias_[u] += lr * (err_neg - reg * self.user_bias_[u])
                    self.item_bias_[j] += lr * (err_neg - reg * self.item_bias_[j])
            self.training_loss_.append(total_loss / max(1, n_pos * (1 + self.n_negatives)))
        return self

    # --------------------------------------------------------------- score
    def _score_user(self, user_id: int) -> np.ndarray:
        if self.user_factors_ is None or self.item_factors_ is None:
            raise RuntimeError("Call fit() first")
        u = int(user_id)
        if u < 0 or u >= len(self.user_factors_):
            # New user: use the global + item bias only (pure popularity prior).
            return self.global_bias_ + self.item_bias_
        scores = (
            self.global_bias_
            + self.user_bias_[u]
            + self.item_bias_
            + self.item_factors_ @ self.user_factors_[u]
        )
        return scores

    def recommend(
        self,
        user_id: int,
        support_items: Sequence[int],  # noqa: ARG002 -- retained for API parity
        k: int = 10,
        exclude: Optional[Iterable[int]] = None,
    ) -> list:
        """Return top-k item IDs by predicted score.

        For unseen users (not present at fit time) scores collapse to the
        global + item bias: this is precisely the user cold-start failure
        mode that motivates few-shot methods.
        """
        scores = self._score_user(user_id).astype(float)
        excluded: Set[int] = set(int(x) for x in exclude) if exclude else set()
        if excluded:
            mask = np.array([int(x) in excluded for x in self.item_ids_])
            scores = scores.copy()
            scores[mask] = -np.inf
        n = len(scores)
        if k >= n:
            order = np.argsort(-scores)
        else:
            top_idx = np.argpartition(-scores, k)[:k]
            order = top_idx[np.argsort(-scores[top_idx])]
        return [int(self.item_ids_[i]) for i in order[:k]]
