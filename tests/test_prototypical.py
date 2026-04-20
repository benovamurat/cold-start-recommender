"""Tests for the prototypical-network recommender.

These tests are skipped gracefully if torch is not installed, so the rest of
the test suite still runs on numpy-only environments.
"""

import pytest

from cold_start_recommender import (
    cold_start_split,
    evaluate_recommender,
    generate_interactions,
)

torch = pytest.importorskip("torch")  # noqa: F841 -- imported only to skip
from cold_start_recommender import PrototypicalRecommender  # noqa: E402


def test_prototypical_converges_on_tiny_data():
    ds = generate_interactions(
        n_users=80,
        n_items=60,
        n_categories=4,
        interactions_per_user=(8, 20),
        seed=13,
    )
    split = cold_start_split(ds, max_support=3, min_query=2, seed=0)
    model = PrototypicalRecommender(
        items=ds.items,
        hidden_dims=(32, 16),
        embedding_dim=8,
        seed=0,
    )
    model.fit(
        split["train"],
        n_epochs=5,
        episodes_per_epoch=64,
        k_support=2,
        k_query=2,
        verbose=False,
    )
    losses = model.training_loss_
    assert len(losses) == 5
    # Training loss should decrease overall across a handful of epochs.
    assert losses[-1] < losses[0]


def test_prototypical_recommend_shape():
    ds = generate_interactions(
        n_users=60,
        n_items=30,
        n_categories=3,
        interactions_per_user=(8, 15),
        seed=17,
    )
    # Use the full interaction set for meta-training so eligible users exist,
    # and a stricter split only to build a support set for the recommend call.
    split = cold_start_split(ds, max_support=2, min_query=1, seed=0)
    model = PrototypicalRecommender(
        items=ds.items,
        hidden_dims=(16,),
        embedding_dim=4,
        seed=0,
    )
    model.fit(
        ds.interactions,
        n_epochs=2,
        episodes_per_epoch=32,
        k_support=2,
        k_query=1,
        verbose=False,
    )
    # Pick any user with a support set.
    uid = next(iter(split["support"]))
    recs = model.recommend(
        user_id=uid,
        support_items=list(split["support"][uid]),
        k=5,
        exclude=set(split["support"][uid]),
    )
    assert len(recs) == 5
    assert len(set(recs)) == 5


def test_prototypical_evaluation_range():
    ds = generate_interactions(n_users=120, n_items=80, n_categories=5, seed=19)
    split = cold_start_split(ds, max_support=3, min_query=2, seed=0)
    model = PrototypicalRecommender(items=ds.items, seed=0)
    model.fit(
        split["train"],
        n_epochs=3,
        episodes_per_epoch=64,
        k_support=2,
        k_query=2,
        verbose=False,
    )
    metrics = evaluate_recommender(model, split["support"], split["query"], k=5)
    for key in ("recall@5", "ndcg@5", "mrr"):
        assert 0.0 <= metrics[key] <= 1.0
    assert metrics["n_users"] == len(split["query"])
