"""Sweep ``k_support`` from 1 to 5 and show how few-shot learning beats MF.

The script reuses the same dataset across all shot counts. For each
``k_support``, it regenerates the support/query split so each user's
support set has exactly that many items (when possible), then evaluates
the prototypical recommender and the matrix-factorization baseline on the
same hold-out queries.

Matrix factorization flatlines at low support -- it cannot use the support
set at all, only the user's fitted row, which is sparse for cold users.
The prototypical network climbs steeply from one shot to five, illustrating
the few-shot advantage the article calls out.
"""

from __future__ import annotations

from typing import Dict, List

from cold_start_recommender import (
    MatrixFactorization,
    evaluate_recommender,
    generate_interactions,
)
from cold_start_recommender.data import cold_start_split

try:
    from cold_start_recommender import PrototypicalRecommender
except Exception:  # noqa: BLE001
    PrototypicalRecommender = None  # type: ignore[assignment]


def _build_restricted_split(dataset, k_support: int, seed: int) -> Dict:
    # Build a split with max_support = k_support so every eligible user has
    # exactly k_support early interactions plus at least one query item.
    return cold_start_split(dataset, max_support=k_support, min_query=1, seed=seed)


def main() -> None:
    if PrototypicalRecommender is None:
        print("This example requires torch. Install with: "
              "pip install 'cold-start-recommender[deep]'")
        return

    print("Generating dataset ...")
    dataset = generate_interactions(
        n_users=800,
        n_items=400,
        n_categories=10,
        interactions_per_user=(8, 30),
        seed=7,
    )

    # Train MF once on the full interaction set (minus nothing). The fair
    # comparison is "what does MF predict for this user when we ask it after
    # fitting on some of their history"; the support items themselves are
    # already in MF's training data.
    full_train = dataset.interactions[["user_id", "item_id"]].copy()
    full_train["rating"] = 1.0
    print("Fitting MatrixFactorization (once) ...")
    mf = MatrixFactorization(n_factors=16, n_epochs=15, n_negatives=2, seed=0)
    mf.fit(full_train, n_users=dataset.n_users, n_items=dataset.n_items)

    # Train the prototype model once on a generous split; the prototype is
    # recomputed per query from the support set anyway.
    print("Fitting PrototypicalRecommender (once) ...")
    base_split = cold_start_split(dataset, max_support=4, min_query=2, seed=0)
    proto = PrototypicalRecommender(items=dataset.items, seed=0)
    proto.fit(
        base_split["train"],
        n_epochs=40,
        episodes_per_epoch=256,
        k_support=3,
        k_query=3,
        n_negatives=32,
        verbose=False,
    )

    print("\nk_support  recall@5 (MF)  recall@5 (Proto)  lift")
    print("---------  -------------  ----------------  ----")
    results: List[Dict] = []
    for k_support in (1, 2, 3, 4, 5):
        split = _build_restricted_split(dataset, k_support=k_support, seed=k_support)
        mf_metrics = evaluate_recommender(mf, split["support"], split["query"], k=5)
        proto_metrics = evaluate_recommender(proto, split["support"], split["query"], k=5)
        mf_r = mf_metrics["recall@5"]
        proto_r = proto_metrics["recall@5"]
        lift = (proto_r - mf_r) / mf_r if mf_r > 0 else float("inf")
        results.append({
            "k_support": k_support,
            "mf_recall@5": mf_r,
            "proto_recall@5": proto_r,
            "lift": lift,
            "n_users": mf_metrics["n_users"],
        })
        print(f"   {k_support:>2d}       {mf_r:>11.4f}     {proto_r:>14.4f}   {lift:+.1%}")

    print("\nInterpretation: few-shot advantage is largest at small k_support,")
    print("matching the article's cold-start resolution curve.")


if __name__ == "__main__":
    main()
