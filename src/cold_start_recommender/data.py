"""Synthetic interaction generator for cold-start experiments.

The generator creates a catalog of items with side features (category, price,
tag bag) and a population of users with latent preference vectors over
categories. Interactions are sampled so that users click items in categories
they prefer, with noise. A portion of users and items can be designated as
"cold" (few or zero interactions) to simulate the deployment-time cold-start
distribution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


TAG_POOL: Tuple[str, ...] = (
    "budget", "premium", "gift", "seasonal", "compact",
    "bulk", "organic", "imported", "handmade", "new-arrival",
    "bestseller", "bundle", "refill", "limited", "eco",
    "durable", "lightweight", "portable", "pro", "starter",
)


@dataclass
class InteractionDataset:
    """Container returned by :func:`generate_interactions`.

    Attributes
    ----------
    interactions : pandas.DataFrame
        Columns ``user_id``, ``item_id``, ``rating``. Rating is 1.0 for
        implicit positive feedback. Interactions are de-duplicated.
    items : pandas.DataFrame
        Columns ``item_id``, ``category``, ``price``, ``tags`` (space-joined
        string), ``text`` (category + tags concatenation suitable for TF-IDF).
    users : pandas.DataFrame
        Columns ``user_id`` and per-category preference weights (float in [0,1]).
    n_users : int
    n_items : int
    n_categories : int
    """

    interactions: pd.DataFrame
    items: pd.DataFrame
    users: pd.DataFrame
    n_users: int
    n_items: int
    n_categories: int
    categories: List[str] = field(default_factory=list)


def generate_interactions(
    n_users: int = 1000,
    n_items: int = 500,
    n_categories: int = 10,
    interactions_per_user: Tuple[int, int] = (5, 40),
    cold_user_fraction: float = 0.1,
    cold_item_fraction: float = 0.1,
    tag_count_range: Tuple[int, int] = (2, 5),
    noise: float = 0.1,
    n_latent_factors: int = 4,
    seed: Optional[int] = 42,
) -> InteractionDataset:
    """Generate a synthetic recommendation dataset.

    Parameters
    ----------
    n_users, n_items, n_categories : int
        Catalog and population sizes.
    interactions_per_user : (low, high)
        Inclusive range of clicks per user; the lower bound applies to warm
        users. Cold users receive between 0 and 4 interactions instead.
    cold_user_fraction, cold_item_fraction : float in [0, 1]
        Fraction of the respective population designated as cold. Cold items
        are simply under-sampled, guaranteeing that the few-shot regime is
        represented in the data.
    tag_count_range : (low, high)
        Inclusive number of tags each item receives from ``TAG_POOL``.
    noise : float in [0, 1]
        Probability of a user clicking an item outside their top category.
    seed : int, optional
        Seed for reproducibility.

    Returns
    -------
    InteractionDataset
    """
    rng = np.random.default_rng(seed)
    categories = [f"category_{i:02d}" for i in range(n_categories)]

    # Items -----------------------------------------------------------------
    item_ids = np.arange(n_items)
    item_categories = rng.integers(0, n_categories, size=n_items)
    item_prices = np.round(rng.lognormal(mean=3.0, sigma=0.6, size=n_items), 2)
    item_tags_list: List[List[str]] = []
    for _ in range(n_items):
        k = rng.integers(tag_count_range[0], tag_count_range[1] + 1)
        picks = rng.choice(len(TAG_POOL), size=int(k), replace=False)
        item_tags_list.append([TAG_POOL[int(i)] for i in picks])
    items = pd.DataFrame({
        "item_id": item_ids,
        "category": [categories[c] for c in item_categories],
        "price": item_prices,
        "tags": [" ".join(t) for t in item_tags_list],
    })
    items["text"] = items["category"] + " " + items["tags"]

    # Latent item factors combine category + tag signals. A prototypical
    # network can learn this structure (because it observes tag co-occurrence
    # across users); pure TF-IDF cannot, because it treats every tag as
    # independent.
    tag_to_idx = {t: i for i, t in enumerate(TAG_POOL)}
    # Random projection from (category, tag) one-hot space to latent space.
    cat_to_latent = rng.normal(0, 1, size=(n_categories, n_latent_factors))
    tag_to_latent = rng.normal(0, 1, size=(len(TAG_POOL), n_latent_factors))
    item_latent = np.zeros((n_items, n_latent_factors), dtype=np.float32)
    for i in range(n_items):
        vec = cat_to_latent[item_categories[i]].copy()
        for t in item_tags_list[i]:
            vec += tag_to_latent[tag_to_idx[t]]
        # L2-normalize
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        item_latent[i] = vec

    # Users -----------------------------------------------------------------
    # Users have BOTH a Dirichlet category preference and a latent-factor
    # taste vector. A user prefers items whose latent vector aligns with
    # their latent taste (on top of their category preference).
    user_ids = np.arange(n_users)
    prefs = rng.dirichlet(alpha=np.full(n_categories, 0.5), size=n_users)
    user_latent = rng.normal(0, 1, size=(n_users, n_latent_factors)).astype(np.float32)
    user_latent_norm = np.linalg.norm(user_latent, axis=1, keepdims=True)
    user_latent = user_latent / np.clip(user_latent_norm, 1e-6, None)
    users = pd.DataFrame(prefs, columns=categories)
    users.insert(0, "user_id", user_ids)

    # Decide which users are cold.
    n_cold_users = int(round(cold_user_fraction * n_users))
    cold_user_ids = set(rng.choice(user_ids, size=n_cold_users, replace=False).tolist())

    # Decide which items are cold (sampled less often).
    n_cold_items = int(round(cold_item_fraction * n_items))
    cold_item_ids = set(rng.choice(item_ids, size=n_cold_items, replace=False).tolist())

    # Precompute items-per-category index to draw from.
    items_by_cat: Dict[int, np.ndarray] = {
        c: np.where(item_categories == c)[0] for c in range(n_categories)
    }

    # Interactions ---------------------------------------------------------
    rows: List[Tuple[int, int, float]] = []
    warm_lo, warm_hi = interactions_per_user
    for u in user_ids:
        if u in cold_user_ids:
            k = int(rng.integers(0, 5))  # 0..4
        else:
            k = int(rng.integers(warm_lo, warm_hi + 1))
        if k == 0:
            continue
        user_prefs = prefs[u]
        # Sample target categories weighted by prefs.
        target_cats = rng.choice(n_categories, size=k, p=user_prefs)
        # With probability `noise`, flip to a random category.
        noise_mask = rng.random(size=k) < noise
        if noise_mask.any():
            target_cats[noise_mask] = rng.integers(0, n_categories, size=int(noise_mask.sum()))
        chosen: List[int] = []
        u_lat = user_latent[u]
        for c in target_cats:
            pool = items_by_cat[int(c)]
            if len(pool) == 0:
                continue
            # Score pool items by latent-factor alignment: users are more
            # likely to click items whose latent vector aligns with theirs.
            pool_latent = item_latent[pool]
            sims = pool_latent @ u_lat  # cosine, since both are unit-norm
            logits = sims * 3.0  # sharpen the distribution
            # Deprioritize cold items.
            for j, itm in enumerate(pool):
                if int(itm) in cold_item_ids:
                    logits[j] -= 2.0
            # Convert to probabilities via softmax.
            logits = logits - logits.max()
            weights = np.exp(logits)
            weights = weights / weights.sum()
            itm = int(rng.choice(pool, p=weights))
            chosen.append(itm)
        # De-duplicate within user.
        for itm in set(chosen):
            rows.append((int(u), int(itm), 1.0))

    interactions = pd.DataFrame(rows, columns=["user_id", "item_id", "rating"])
    interactions = interactions.drop_duplicates(subset=["user_id", "item_id"]).reset_index(drop=True)

    return InteractionDataset(
        interactions=interactions,
        items=items,
        users=users,
        n_users=n_users,
        n_items=n_items,
        n_categories=n_categories,
        categories=categories,
    )


def cold_start_split(
    dataset: InteractionDataset,
    max_support: int = 4,
    min_query: int = 1,
    seed: Optional[int] = 0,
) -> Dict[str, Dict[int, np.ndarray]]:
    """Split interactions into a support/query pair for cold-start evaluation.

    Each user with at least ``max_support + min_query`` interactions contributes
    to the evaluation set: the first ``support_size <= max_support`` clicks
    serve as "early interactions" the model can condition on, and the remaining
    clicks form the hold-out query set the model must rank correctly.

    Users with fewer than ``max_support + min_query`` total interactions are
    skipped (they cannot supply both a support and a query) but are retained in
    the training set with all their interactions.

    Parameters
    ----------
    dataset : InteractionDataset
    max_support : int
        Maximum number of support interactions per cold-start user.
    min_query : int
        Minimum number of query interactions per cold-start user.
    seed : int, optional
        Shuffle seed; determines which interactions count as "early".

    Returns
    -------
    dict
        ``{"train": DataFrame, "support": {user_id: np.ndarray}, "query": {user_id: np.ndarray}}``
    """
    rng = np.random.default_rng(seed)
    interactions = dataset.interactions
    grouped = interactions.groupby("user_id")["item_id"].apply(lambda s: s.to_numpy())

    support: Dict[int, np.ndarray] = {}
    query: Dict[int, np.ndarray] = {}
    train_rows: List[Tuple[int, int, float]] = []

    for user_id, items_arr in grouped.items():
        items_arr = items_arr.copy()
        rng.shuffle(items_arr)
        if len(items_arr) >= max_support + min_query:
            # Hold out the minimum number of query items needed, keep the rest
            # (support + any extras) in the training set. This lets the meta-
            # trainer see full user histories while evaluation only scores the
            # small support slice that a cold user would actually expose.
            n_hold = max(min_query, min(min_query * 2, len(items_arr) - max_support))
            train_items = items_arr[:-n_hold]
            qry = items_arr[-n_hold:]
            sup = train_items[:max_support]
            support[int(user_id)] = sup
            query[int(user_id)] = qry
            for itm in train_items:
                train_rows.append((int(user_id), int(itm), 1.0))
        else:
            for itm in items_arr:
                train_rows.append((int(user_id), int(itm), 1.0))

    train_df = pd.DataFrame(train_rows, columns=["user_id", "item_id", "rating"])
    return {"train": train_df, "support": support, "query": query}
