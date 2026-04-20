"""Tests for the TF-IDF content-based recommender."""

import pandas as pd

from cold_start_recommender import ContentBasedRecommender, generate_interactions


def test_fit_and_recommend_basic():
    items = pd.DataFrame({
        "item_id": [0, 1, 2, 3, 4],
        "category": ["a", "a", "b", "b", "c"],
        "price": [1.0, 2.0, 3.0, 4.0, 5.0],
        "tags": ["gift new", "gift premium", "bulk starter", "bulk pro", "eco refill"],
        "text": [
            "a gift new",
            "a gift premium",
            "b bulk starter",
            "b bulk pro",
            "c eco refill",
        ],
    })
    model = ContentBasedRecommender().fit(items)
    # A user who clicked item 0 should find item 1 (same category + tag) first.
    recs = model.recommend(user_id=0, support_items=[0], k=3, exclude={0})
    assert recs[0] == 1
    assert 0 not in recs


def test_empty_support_returns_fallback():
    items = pd.DataFrame({
        "item_id": [0, 1, 2],
        "category": ["alpha", "beta", "gamma"],
        "price": [1.0, 2.0, 3.0],
        "tags": ["red", "green", "blue"],
        "text": ["alpha red", "beta green", "gamma blue"],
    })
    model = ContentBasedRecommender().fit(items)
    recs = model.recommend(user_id=99, support_items=[], k=2)
    assert len(recs) == 2
    assert all(isinstance(r, int) for r in recs)


def test_integration_with_generator():
    ds = generate_interactions(n_users=80, n_items=60, n_categories=4, seed=3)
    model = ContentBasedRecommender().fit(ds.items)
    first_user = int(ds.interactions["user_id"].iloc[0])
    support = ds.interactions[ds.interactions["user_id"] == first_user]["item_id"].tolist()
    recs = model.recommend(user_id=first_user, support_items=support, k=5, exclude=set(support))
    assert len(recs) == 5
    assert len(set(recs)) == 5  # No duplicates
