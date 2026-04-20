"""Tests for the synthetic data generator."""

from cold_start_recommender import generate_interactions, cold_start_split


def test_generate_shapes():
    ds = generate_interactions(n_users=60, n_items=40, n_categories=4, seed=1)
    assert len(ds.items) == 40
    assert len(ds.users) == 60
    assert set(ds.interactions.columns) == {"user_id", "item_id", "rating"}
    # No duplicate (user, item) pairs.
    pairs = ds.interactions[["user_id", "item_id"]].drop_duplicates()
    assert len(pairs) == len(ds.interactions)
    # Item features are non-empty.
    assert ds.items["text"].str.len().min() > 0
    # Cold users should have fewer interactions on average.
    per_user = ds.interactions.groupby("user_id").size()
    # Sanity: at least one user has non-trivial history.
    assert per_user.max() >= 3


def test_cold_start_split_preserves_query_users():
    ds = generate_interactions(n_users=200, n_items=100, n_categories=5, seed=2)
    split = cold_start_split(ds, max_support=3, min_query=1, seed=0)
    # Every user with enough interactions appears in both support and query.
    assert set(split["support"].keys()) == set(split["query"].keys())
    for uid, qry in split["query"].items():
        assert len(qry) >= 1
        assert len(split["support"][uid]) <= 3
        # Support and query must be disjoint for that user.
        assert set(split["support"][uid]).isdisjoint(set(qry))
