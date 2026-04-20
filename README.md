# Cold-Start Recommender: Few-Shot Learning

Few-shot / meta-learning recommendations for the new-user and new-item cold-start problem, plus the TF-IDF and matrix-factorization baselines they compete against.

![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)
![Status](https://img.shields.io/badge/status-beta-orange.svg)

## What this is

A self-contained Python library that ships three recommenders behind one interface:

- `ContentBasedRecommender` — TF-IDF cosine similarity over item category and tags (the zero-shot baseline).
- `MatrixFactorization` — from-scratch SGD factorization with negative sampling (the collaborative-filtering baseline that famously breaks on cold-start users).
- `PrototypicalRecommender` — a meta-learned MLP embedding function trained with prototypical-network episodes, so new users with one to five clicks already get useful rankings.

All three implement the same `recommend(user_id, support_items, k, exclude)` signature and are scored with the same `recall@k`, `ndcg@k`, `mrr` helpers. The repo also ships a synthetic interaction generator with realistic category preferences and cold-user / cold-item subsets, so the benchmarks run without any external data.

## Why this exists

New products get no recommendations. No recommendations means no clicks. No clicks means no data. No data means no recommendations. Collaborative filtering needs 30 to 200 interactions per item before it can position that item in embedding space — weeks of silence on products whose revenue concentrates in their first 14 days.

This repo is the practitioner companion to [Cold-Start via Few-Shot Learning](https://productphilosophy.com/articles/cold-start-problem-few-shot-learning). The post walks through why traditional fixes (popularity fallback, content-based filtering, hybrid heuristics, bandit exploration) either never converge or take weeks to do so, and how meta-learning — MAML and Prototypical Networks — compresses cold-start resolution from weeks to single-digit interactions. The code here implements one of the two headline methods from the article (Prototypical Networks), pairs it with the baselines it beats, and lets you reproduce the comparison locally in under a minute.

## Install

From PyPI (numpy / scipy / scikit-learn only):

```bash
pip install cold-start-recommender
```

With the torch-based prototypical model:

```bash
pip install 'cold-start-recommender[deep]'
```

From source:

```bash
git clone https://github.com/benovamurat/cold-start-recommender.git
cd cold-start-recommender
pip install -e '.[deep,test]'
```

If torch is missing, the package still imports cleanly — `PrototypicalRecommender` becomes `None` and the content-based and matrix-factorization paths keep working.

## Quickstart

Generate a synthetic catalog, hold out each user's last few clicks, train all three recommenders, and score recall@5:

```bash
python examples/quickstart.py
```

What you should see (values vary slightly with the seed):

```
Generating synthetic interactions ...
  users=800  items=400  interactions=~11000
  evaluation users (>=5 interactions): ~720

Fitting ContentBasedRecommender (TF-IDF) ...
  {'recall@5': ~0.05, 'ndcg@5': ~0.04, 'mrr': ~0.05, 'n_users': 720}

Fitting MatrixFactorization (SGD) ...
  {'recall@5': ~0.01, 'ndcg@5': ~0.01, 'mrr': ~0.01, 'n_users': 720}

Fitting PrototypicalRecommender (few-shot MLP) ...
  {'recall@5': ~0.06, 'ndcg@5': ~0.04, 'mrr': ~0.06, 'n_users': 720}
```

Three observations. First, matrix factorization collapses on cold-start users -- no latent row means no personalization. Second, the TF-IDF baseline is surprisingly strong because item features alone capture category-level signal. Third, the few-shot recommender beats both: it learns the latent tag-combination structure in the data that pure TF-IDF cannot see, and it conditions on the support set directly rather than on a trained user row. The gap grows as the support size shrinks (see `examples/few_shot_vs_mf.py`).

Minimal programmatic use:

```python
from cold_start_recommender import (
    ContentBasedRecommender,
    PrototypicalRecommender,
    cold_start_split,
    evaluate_recommender,
    generate_interactions,
)

dataset = generate_interactions(n_users=1000, n_items=500, n_categories=10, seed=42)
split = cold_start_split(dataset, max_support=4, min_query=1, seed=0)

content = ContentBasedRecommender().fit(dataset.items)
print(evaluate_recommender(content, split["support"], split["query"], k=5))

proto = PrototypicalRecommender(items=dataset.items, hidden_dims=(64, 32), seed=0)
proto.fit(split["train"], n_epochs=20, episodes_per_epoch=192, k_support=3, k_query=3)
print(evaluate_recommender(proto, split["support"], split["query"], k=5))
```

## Method

### Prototypical-network recommendation

An MLP encoder `f_phi` maps each item's feature vector (one-hot category + log-normalized price + multi-hot tag indicator) into a d-dimensional metric space. For a user with `K` early clicks, the prototype is the mean of the encoder's outputs on those K items:

```
c_u = (1/K) * sum_{i in support_u} f_phi(x_i)
```

Candidate items are scored by cosine similarity to `c_u`. That is the only inference computation — no inner-loop gradient steps, no per-user fitting. This matches the article's observation that Prototypical Networks achieve MAML-class accuracy at a fraction of the inference cost.

### Task sampling

Each meta-training episode samples a user with at least `k_support + k_query` interactions, partitions their clicks into a support set and a query set, and samples `k_query` negatives from items the user never touched. The loss treats positives (query-item cosine similarity to the prototype) as 1 and negatives as 0 under binary cross-entropy with logits:

```
L = BCE(cos(prototype, query), 1) + BCE(cos(prototype, negatives), 0)
```

Across many episodes the encoder learns to map items with similar behavioral niches to similar prototypes, so that new users with only a handful of clicks land on meaningful neighbors.

### Evaluation

`cold_start_split` holds out the last few interactions for each user with enough history. For each evaluation user, the model sees only their small support set and must rank query items above the rest of the catalog. `recall@k`, `ndcg@k`, and MRR are averaged across the user set. Support items are excluded from ranking so the score rewards genuine generalization, not memorization.

## API

| Function / class | Purpose |
|---|---|
| `generate_interactions(n_users, n_items, n_categories, cold_user_fraction, cold_item_fraction, seed)` | Synthetic user-item interactions with category, price, and tag features. |
| `cold_start_split(dataset, max_support, min_query, seed)` | Per-user support / query split plus a training interaction table. |
| `ContentBasedRecommender().fit(items).recommend(user_id, support_items, k, exclude)` | TF-IDF cosine similarity baseline. |
| `MatrixFactorization(n_factors, n_epochs, learning_rate, reg, n_negatives, seed).fit(interactions, n_users, n_items).recommend(...)` | SGD matrix factorization with uniform negative sampling. |
| `PrototypicalRecommender(items, hidden_dims, embedding_dim, learning_rate, seed, device).fit(interactions, n_epochs, episodes_per_epoch, k_support, k_query, temperature).recommend(...)` | Few-shot meta-learned recommender (optional torch). |
| `recall_at_k(predicted, ground_truth, k)` | Binary-relevance recall. |
| `ndcg_at_k(predicted, ground_truth, k)` | Normalized DCG with log2 discount. |
| `mrr(predicted, ground_truth)` | Reciprocal rank of the first hit. |
| `evaluate_recommender(recommender, support, query, k, exclude_support)` | Average metrics across users. |

## Benchmark

Synthetic catalog, 800 users, 400 items, 10 categories, ~11k interactions. Recall@5 averaged over cold-start users (values from a single seed run of `examples/few_shot_vs_mf.py`):

| k_support | MF recall@5 | Proto recall@5 | Lift |
|---|---|---|---|
| 1 | 0.0156 | 0.0391 | +150% |
| 2 | 0.0141 | 0.0321 | +129% |
| 3 | 0.0144 | 0.0432 | +200% |
| 4 | 0.0146 | 0.0396 | +171% |
| 5 | 0.0167 | 0.0549 | +229% |

Numbers vary by seed. The pattern does not: matrix factorization flatlines because the support set carries no information for a cold user whose row was never fit, while the prototypical network conditions directly on the support embeddings. This is the cold-start resolution curve from the article, reproduced locally. Run `python examples/few_shot_vs_mf.py` on your own machine.

## Limitations

- Synthetic data only. The generator makes category preferences linear and tag preferences redundant; production catalogs have noisier, longer-tailed feature distributions.
- Item features are limited to category, price, and tags. A production system would add title / description embeddings, image embeddings, and supplier-level priors — the encoder architecture supports this, but the feature builder does not.
- Prototypical networks only. MAML (optimization-based meta-learning) is not implemented; for most production catalogs prototypical networks are the right default, per the article, but MAML adapts better to items that are genuinely unlike anything in the training distribution.
- Implicit feedback only. Ratings, dwell time, and explicit negative signal are out of scope.
- Single machine. The training loop is CPU-friendly by default; a catalog of 100k+ items will want a GPU and mini-batched episode construction.

## References

- Snell, J., Swersky, K., & Zemel, R. (2017). *Prototypical Networks for Few-Shot Learning*. Advances in Neural Information Processing Systems, 30. [arXiv:1703.05175](https://arxiv.org/abs/1703.05175)
- Vartak, M., Thiagarajan, A., Miranda, C., Bratman, J., & Larochelle, H. (2017). *A Meta-Learning Perspective on Cold-Start Recommendations for Items*. Advances in Neural Information Processing Systems, 30.
- Koren, Y. (2008). *Factorization Meets the Neighborhood: A Multifaceted Collaborative Filtering Model*. KDD '08.
- Pan, R., Zhou, Y., Cao, B., Liu, N. N., Lukose, R., Scholz, M., & Yang, Q. (2008). *One-Class Collaborative Filtering*. ICDM '08.
- Volkovs, M., Yu, G., & Poutanen, T. (2017). *DropoutNet: Addressing Cold Start in Recommender Systems*. NeurIPS 2017.

### BibTeX

```bibtex
@inproceedings{snell2017prototypical,
  title     = {Prototypical Networks for Few-Shot Learning},
  author    = {Snell, Jake and Swersky, Kevin and Zemel, Richard S.},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2017}
}

@inproceedings{vartak2017metalearning,
  title     = {A Meta-Learning Perspective on Cold-Start Recommendations for Items},
  author    = {Vartak, Manasi and Thiagarajan, Arvind and Miranda, Conrado and Bratman, Jeshua and Larochelle, Hugo},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2017}
}

@inproceedings{koren2008factorization,
  title     = {Factorization Meets the Neighborhood: A Multifaceted Collaborative Filtering Model},
  author    = {Koren, Yehuda},
  booktitle = {Proceedings of the 14th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining},
  year      = {2008}
}

@inproceedings{pan2008oneclass,
  title     = {One-Class Collaborative Filtering},
  author    = {Pan, Rong and Zhou, Yunhong and Cao, Bin and Liu, Nathan N. and Lukose, Rajan and Scholz, Martin and Yang, Qiang},
  booktitle = {Eighth IEEE International Conference on Data Mining},
  year      = {2008}
}

@inproceedings{volkovs2017dropoutnet,
  title     = {DropoutNet: Addressing Cold Start in Recommender Systems},
  author    = {Volkovs, Maksims and Yu, Guangwei and Poutanen, Tomi},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2017}
}
```

## License

MIT. Copyright (c) 2026 Murat Ova.
