"""Quickstart: three recommenders on a cold-start evaluation slice.

Run::

    python examples/quickstart.py

The script generates a synthetic catalog, holds out the last few
interactions for each user with enough history, trains a content-based
(TF-IDF) baseline, a from-scratch matrix-factorization baseline, and --
when torch is available -- a prototypical-network recommender. All three
are scored on recall@5, nDCG@5, and MRR against the hold-out set.
"""

from __future__ import annotations

import time

from cold_start_recommender import (
    ContentBasedRecommender,
    MatrixFactorization,
    cold_start_split,
    evaluate_recommender,
    generate_interactions,
)

try:
    from cold_start_recommender import PrototypicalRecommender
except Exception:  # noqa: BLE001
    PrototypicalRecommender = None  # type: ignore[assignment]


def main() -> None:
    print("Generating synthetic interactions ...")
    dataset = generate_interactions(
        n_users=800,
        n_items=400,
        n_categories=10,
        interactions_per_user=(6, 30),
        cold_user_fraction=0.1,
        cold_item_fraction=0.1,
        seed=42,
    )
    print(
        f"  users={dataset.n_users}  items={dataset.n_items}  "
        f"interactions={len(dataset.interactions)}"
    )

    split = cold_start_split(dataset, max_support=4, min_query=1, seed=0)
    print(f"  evaluation users (>=5 interactions): {len(split['support'])}")

    # ---------------------------------------------------- content baseline
    print("\nFitting ContentBasedRecommender (TF-IDF) ...")
    t0 = time.time()
    content = ContentBasedRecommender().fit(dataset.items)
    print(f"  fit in {time.time() - t0:.2f}s")
    content_metrics = evaluate_recommender(content, split["support"], split["query"], k=5)
    print(f"  {content_metrics}")

    # ------------------------------------------------ matrix factorization
    print("\nFitting MatrixFactorization (SGD) ...")
    t0 = time.time()
    mf = MatrixFactorization(n_factors=16, n_epochs=15, n_negatives=2, seed=0)
    mf.fit(split["train"], n_users=dataset.n_users, n_items=dataset.n_items)
    print(f"  fit in {time.time() - t0:.2f}s  final_loss={mf.training_loss_[-1]:.4f}")
    mf_metrics = evaluate_recommender(mf, split["support"], split["query"], k=5)
    print(f"  {mf_metrics}")

    # ----------------------------------------------- prototypical network
    if PrototypicalRecommender is None:
        print("\nSkipping PrototypicalRecommender -- torch is not installed.")
        print("Install it with: pip install 'cold-start-recommender[deep]'")
    else:
        print("\nFitting PrototypicalRecommender (few-shot MLP) ...")
        t0 = time.time()
        proto = PrototypicalRecommender(
            items=dataset.items,
            hidden_dims=(64, 32),
            embedding_dim=16,
            seed=0,
        )
        proto.fit(
            split["train"],
            n_epochs=40,
            episodes_per_epoch=256,
            k_support=3,
            k_query=3,
            n_negatives=32,
            verbose=False,
        )
        print(f"  fit in {time.time() - t0:.2f}s  final_loss={proto.training_loss_[-1]:.4f}")
        proto_metrics = evaluate_recommender(proto, split["support"], split["query"], k=5)
        print(f"  {proto_metrics}")


if __name__ == "__main__":
    main()
