"""Prototypical Networks recommender for few-shot cold-start users.

Reference
---------
Snell, J., Swersky, K., and Zemel, R. (2017).
*Prototypical Networks for Few-Shot Learning*. NeurIPS 2017.
https://arxiv.org/abs/1703.05175

Method
------
An MLP embedding function ``f_phi`` maps item feature vectors into a low-
dimensional metric space. Each episode at meta-training time samples a user
"task":

1. Sample a user ``u`` with at least ``k_support + k_query`` interactions.
2. Randomly partition their clicked items into a support set (``k_support``
   items) and a query set (``k_query`` items).
3. The user prototype is the mean embedding of the support items.
4. The loss encourages query-item embeddings to be close (by cosine) to the
   user prototype and far from negative items' embeddings sampled uniformly.

At inference time, given a cold-start user with only their few early clicks,
the prototype is computed exactly the same way, and all catalog items are
ranked by cosine similarity to the prototype.

torch is an optional dependency. Importing this module raises
``ImportError`` with a friendly message if torch is not installed; the
top-level :mod:`cold_start_recommender` package handles this gracefully so
the rest of the library still loads.
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Set

import numpy as np
import pandas as pd

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader  # noqa: F401 -- re-exported for users
    _TORCH_OK = True
except Exception as exc:  # noqa: BLE001
    _TORCH_OK = False
    _IMPORT_ERROR = exc
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


def _require_torch() -> None:
    if not _TORCH_OK:
        raise ImportError(
            "PrototypicalRecommender requires torch. Install it with "
            "`pip install 'cold-start-recommender[deep]'` or "
            "`pip install torch`."
        ) from _IMPORT_ERROR


def _build_item_features(
    items: pd.DataFrame,
    category_col: str = "category",
    price_col: str = "price",
    tag_col: str = "tags",
) -> np.ndarray:
    """Turn the items DataFrame into a numeric feature matrix.

    Uses one-hot category, log-normalized price, and a multi-hot tag
    indicator. The result has shape ``(n_items, n_features)``.
    """
    # Category one-hot
    cats = items[category_col].astype(str).to_numpy()
    cat_vocab = sorted(set(cats.tolist()))
    cat_index = {c: i for i, c in enumerate(cat_vocab)}
    cat_onehot = np.zeros((len(items), len(cat_vocab)), dtype=np.float32)
    for i, c in enumerate(cats):
        cat_onehot[i, cat_index[c]] = 1.0

    # Log-normalized price
    price = items[price_col].to_numpy().astype(np.float32)
    price = np.log1p(np.clip(price, a_min=0.0, a_max=None))
    price = (price - price.mean()) / (price.std() + 1e-6)
    price = price.reshape(-1, 1).astype(np.float32)

    # Tag multi-hot
    tag_lists = [str(t).split() for t in items[tag_col].fillna("").tolist()]
    tag_vocab = sorted({tag for tags in tag_lists for tag in tags})
    tag_index = {t: i for i, t in enumerate(tag_vocab)}
    tag_multi = np.zeros((len(items), len(tag_vocab)), dtype=np.float32)
    for i, tags in enumerate(tag_lists):
        for t in tags:
            tag_multi[i, tag_index[t]] = 1.0

    return np.concatenate([cat_onehot, price, tag_multi], axis=1)


class _MLP(nn.Module if _TORCH_OK else object):  # type: ignore[misc]
    """Feed-forward item encoder used as the embedding function ``f_phi``."""

    def __init__(self, in_dim: int, hidden_dims: Sequence[int], out_dim: int) -> None:
        _require_torch()
        super().__init__()
        layers: List[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):  # type: ignore[no-untyped-def]
        return self.net(x)


class PrototypicalRecommender:
    """Few-shot prototypical-network recommender.

    Parameters
    ----------
    items : pandas.DataFrame
        Item catalog. Must have columns ``item_id``, ``category``, ``price``,
        ``tags``.
    hidden_dims : sequence of int
        Hidden-layer sizes of the item encoder MLP.
    embedding_dim : int
        Output dimensionality of the encoder.
    learning_rate : float
    weight_decay : float
    seed : int, optional
    device : str, optional
        Torch device string. Defaults to ``"cpu"``.
    """

    def __init__(
        self,
        items: pd.DataFrame,
        hidden_dims: Sequence[int] = (64, 32),
        embedding_dim: int = 16,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        seed: Optional[int] = 0,
        device: str = "cpu",
    ) -> None:
        _require_torch()
        self.items = items.reset_index(drop=True).copy()
        self.item_ids_ = self.items["item_id"].to_numpy().astype(int)
        self.id_to_row_ = {int(x): i for i, x in enumerate(self.item_ids_)}

        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.embedding_dim = int(embedding_dim)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.seed = seed
        self.device = torch.device(device)

        if self.seed is not None:
            torch.manual_seed(self.seed)
            np.random.seed(self.seed)

        features = _build_item_features(self.items)
        self.feature_dim_ = int(features.shape[1])
        self.item_features_ = torch.tensor(features, dtype=torch.float32, device=self.device)
        self.model = _MLP(self.feature_dim_, self.hidden_dims, self.embedding_dim).to(self.device)
        self.optimizer_ = torch.optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        self.training_loss_: List[float] = []
        self._item_embeddings_cache: Optional[torch.Tensor] = None

    # ------------------------------------------------------------- training
    def _sample_task(
        self,
        rng: np.random.Generator,
        user_items: dict,
        eligible_users: np.ndarray,
        k_support: int,
        k_query: int,
        n_negatives: int,
    ) -> Optional[tuple]:
        """Sample a single episode from user_items.

        Returns (support_rows, query_rows, negative_rows) as numpy int arrays,
        or ``None`` if no eligible user is found.
        """
        tries = 0
        while tries < 8:
            u = int(rng.choice(eligible_users))
            items = user_items[u]
            if len(items) >= k_support + k_query:
                perm = rng.permutation(items)
                sup = perm[:k_support]
                qry = perm[k_support:k_support + k_query]
                # Sample negatives from items the user has NOT interacted with.
                user_set = set(int(x) for x in items)
                negatives: List[int] = []
                attempts = 0
                max_attempts = max(50, n_negatives * 10)
                while len(negatives) < n_negatives and attempts < max_attempts:
                    cand = int(rng.integers(0, len(self.item_ids_)))
                    cand_id = int(self.item_ids_[cand])
                    if cand_id not in user_set:
                        negatives.append(cand)
                    attempts += 1
                if len(negatives) < n_negatives:
                    tries += 1
                    continue
                sup_rows = np.array([self.id_to_row_[int(x)] for x in sup])
                qry_rows = np.array([self.id_to_row_[int(x)] for x in qry])
                neg_rows = np.array(negatives)
                return sup_rows, qry_rows, neg_rows
            tries += 1
        return None

    def fit(
        self,
        interactions: pd.DataFrame,
        n_epochs: int = 30,
        episodes_per_epoch: int = 256,
        k_support: int = 3,
        k_query: int = 3,
        n_negatives: int = 16,
        temperature: float = 0.1,
        verbose: bool = False,
    ) -> "PrototypicalRecommender":
        """Meta-train the encoder via prototypical-network episodes.

        Parameters
        ----------
        interactions : DataFrame
            Columns ``user_id``, ``item_id``.
        n_epochs, episodes_per_epoch : int
            Training schedule. Loss is averaged across the epoch.
        k_support, k_query : int
            Shots per episode. Users with fewer than ``k_support + k_query``
            interactions are skipped.
        temperature : float
            Divisor applied to logits before the softmax. Lower = sharper.
        verbose : bool
            Print per-epoch loss.
        """
        required = {"user_id", "item_id"}
        missing = required - set(interactions.columns)
        if missing:
            raise ValueError(f"interactions is missing columns: {missing}")

        # Build per-user item arrays once.
        user_items: dict = {}
        for uid, grp in interactions.groupby("user_id")["item_id"]:
            user_items[int(uid)] = np.array([int(x) for x in grp.to_numpy() if int(x) in self.id_to_row_])

        eligible_users = np.array([
            u for u, arr in user_items.items() if len(arr) >= k_support + k_query
        ])
        if len(eligible_users) == 0:
            raise ValueError(
                "No users have enough interactions for the requested "
                f"k_support={k_support} + k_query={k_query}."
            )

        rng = np.random.default_rng(self.seed)
        self.model.train()
        self.training_loss_ = []

        for epoch in range(n_epochs):
            epoch_loss = 0.0
            valid_episodes = 0
            for _ in range(episodes_per_epoch):
                task = self._sample_task(
                    rng, user_items, eligible_users, k_support, k_query, n_negatives
                )
                if task is None:
                    continue
                sup_rows, qry_rows, neg_rows = task
                sup_t = torch.tensor(sup_rows, dtype=torch.long, device=self.device)
                qry_t = torch.tensor(qry_rows, dtype=torch.long, device=self.device)
                neg_t = torch.tensor(neg_rows, dtype=torch.long, device=self.device)

                sup_emb = self.model(self.item_features_[sup_t])
                qry_emb = self.model(self.item_features_[qry_t])
                neg_emb = self.model(self.item_features_[neg_t])
                prototype = sup_emb.mean(dim=0, keepdim=True)  # (1, d)

                # L2-normalize for cosine similarity.
                proto_n = prototype / (prototype.norm(dim=-1, keepdim=True) + 1e-8)
                qry_n = qry_emb / (qry_emb.norm(dim=-1, keepdim=True) + 1e-8)
                neg_n = neg_emb / (neg_emb.norm(dim=-1, keepdim=True) + 1e-8)

                # For each query item, form a candidate pool of [the query
                # item itself] + all negatives, and use cross-entropy to push
                # the positive above the negatives. This is the classic
                # Prototypical Networks episode loss, adapted to implicit
                # recommendation (1 positive per row).
                candidates = torch.cat([qry_n, neg_n], dim=0)  # (q + n, d)
                sims = (proto_n @ candidates.T).squeeze(0)  # (q + n,)
                scale = 1.0 / max(temperature, 1e-6)
                logits_per_query = sims.unsqueeze(0).expand(qry_n.size(0), -1) * scale
                # Mask out the other query items from each row's candidate set
                # (each row only compares its own positive to the negatives).
                n_q = qry_n.size(0)
                n_n = neg_n.size(0)
                eye = torch.eye(n_q, device=self.device, dtype=torch.bool)
                query_block_mask = ~eye  # True where we must mask
                full_mask = torch.zeros((n_q, n_q + n_n), dtype=torch.bool, device=self.device)
                full_mask[:, :n_q] = query_block_mask
                logits_masked = logits_per_query.masked_fill(full_mask, -1e9)
                # Target index: each row's positive sits at column i.
                targets = torch.arange(n_q, device=self.device)
                loss = nn.functional.cross_entropy(logits_masked, targets)

                self.optimizer_.zero_grad()
                loss.backward()
                self.optimizer_.step()
                epoch_loss += float(loss.detach().cpu().item())
                valid_episodes += 1
            avg = epoch_loss / max(1, valid_episodes)
            self.training_loss_.append(avg)
            if verbose:
                print(f"epoch {epoch + 1:3d}/{n_epochs}  loss={avg:.4f}  "
                      f"episodes={valid_episodes}")
        self._item_embeddings_cache = None
        return self

    # ---------------------------------------------------------- inference
    def _item_embeddings(self) -> torch.Tensor:
        if self._item_embeddings_cache is None:
            self.model.eval()
            with torch.no_grad():
                emb = self.model(self.item_features_)
                emb = emb / (emb.norm(dim=-1, keepdim=True) + 1e-8)
            self._item_embeddings_cache = emb
        return self._item_embeddings_cache

    def recommend(
        self,
        user_id: int,  # noqa: ARG002 -- kept for API parity
        support_items: Sequence[int],
        k: int = 10,
        exclude: Optional[Iterable[int]] = None,
    ) -> list:
        """Return top-k item IDs by cosine similarity to the user prototype."""
        embeddings = self._item_embeddings()
        excluded: Set[int] = set(int(x) for x in exclude) if exclude else set()

        support_rows = [self.id_to_row_[int(i)] for i in support_items if int(i) in self.id_to_row_]
        if not support_rows:
            # Zero-shot: no prototype. Return a deterministic fallback.
            out = [int(x) for x in self.item_ids_ if int(x) not in excluded]
            return out[:k]
        sup_idx = torch.tensor(support_rows, dtype=torch.long, device=self.device)
        prototype = embeddings[sup_idx].mean(dim=0, keepdim=True)
        prototype = prototype / (prototype.norm(dim=-1, keepdim=True) + 1e-8)
        scores = (embeddings @ prototype.T).squeeze(-1).detach().cpu().numpy()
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
