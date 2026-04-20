"""Tests for the SGD matrix factorization baseline."""

import pandas as pd

from cold_start_recommender import MatrixFactorization, generate_interactions


def test_mf_converges():
    ds = generate_interactions(n_users=60, n_items=50, n_categories=4, seed=5)
    model = MatrixFactorization(n_factors=8, n_epochs=10, n_negatives=1, seed=0)
    model.fit(ds.interactions, n_users=ds.n_users, n_items=ds.n_items)
    losses = model.training_loss_
    assert len(losses) == 10
    # Final loss should be strictly less than the initial loss.
    assert losses[-1] < losses[0]


def test_mf_recommend_non_empty():
    ds = generate_interactions(n_users=40, n_items=30, n_categories=3, seed=9)
    model = MatrixFactorization(n_factors=8, n_epochs=5, n_negatives=1, seed=0)
    model.fit(ds.interactions, n_users=ds.n_users, n_items=ds.n_items)
    recs = model.recommend(user_id=0, support_items=[], k=5)
    assert len(recs) == 5
    assert len(set(recs)) == 5


def test_mf_handles_unseen_user():
    # Fit only on the first 20 users, then ask for a user that wasn't seen.
    ds = generate_interactions(n_users=40, n_items=30, n_categories=3, seed=11)
    subset = ds.interactions[ds.interactions["user_id"] < 20]
    model = MatrixFactorization(n_factors=8, n_epochs=5, n_negatives=1, seed=0)
    model.fit(subset, n_users=ds.n_users, n_items=ds.n_items)
    # User 35 was never trained on -- should still get recommendations
    # (falling back to global + item biases).
    recs = model.recommend(user_id=35, support_items=[], k=5)
    assert len(recs) == 5
