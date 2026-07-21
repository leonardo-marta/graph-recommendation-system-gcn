"""
Evaluation metrics for link-prediction / recommendation.

Metrics
-------
- ROC-AUC on positive vs randomly sampled negative edges
- Precision@K / Recall@K via per-user ranking against sampled negatives
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch_geometric.data import Data

from src.model import RecommenderGNN


@torch.no_grad()
def sample_negative_edges(
    num_users: int,
    num_businesses: int,
    num_samples: int,
    existing_edges: set[tuple[int, int]],
    device: torch.device,
    seed: int | None = None,
) -> torch.Tensor:
    """
    Sample user→business pairs that do **not** appear in ``existing_edges``.

    ``existing_edges`` stores (user_global, business_global) tuples.
    """
    rng = np.random.default_rng(seed)
    negatives: list[tuple[int, int]] = []
    # Oversample then filter to reduce rejection-loop cost.
    while len(negatives) < num_samples:
        need = num_samples - len(negatives)
        users = rng.integers(0, num_users, size=need * 2)
        businesses = rng.integers(0, num_businesses, size=need * 2) + num_users
        for u, b in zip(users, businesses):
            pair = (int(u), int(b))
            if pair not in existing_edges:
                negatives.append(pair)
                if len(negatives) >= num_samples:
                    break

    arr = np.asarray(negatives[:num_samples], dtype=np.int64).T
    return torch.from_numpy(arr).to(device)


def build_edge_set(edge_label_index: torch.Tensor) -> set[tuple[int, int]]:
    """Convert [2, E] tensor to a Python set of (src, dst) pairs."""
    src = edge_label_index[0].tolist()
    dst = edge_label_index[1].tolist()
    return set(zip(src, dst))


@torch.no_grad()
def evaluate_auc(
    model: RecommenderGNN,
    data: Data,
    pos_edge_label_index: torch.Tensor,
    all_pos_edges: set[tuple[int, int]],
    neg_ratio: int = 1,
    device: torch.device | None = None,
    seed: int = 0,
) -> float:
    """ROC-AUC of positive edges vs ``neg_ratio`` negatives per positive."""
    device = device or pos_edge_label_index.device
    model.eval()

    num_pos = pos_edge_label_index.size(1)
    neg_edge_index = sample_negative_edges(
        num_users=int(data.num_users),
        num_businesses=int(data.num_businesses),
        num_samples=num_pos * neg_ratio,
        existing_edges=all_pos_edges,
        device=device,
        seed=seed,
    )

    node_ids = data.x.to(device)
    edge_index = data.edge_index.to(device)
    z = model.encode(node_ids, edge_index)

    pos_logits = model.decode(z, pos_edge_label_index.to(device))
    neg_logits = model.decode(z, neg_edge_index)

    y_true = np.concatenate(
        [np.ones(num_pos, dtype=np.float64), np.zeros(neg_edge_index.size(1), dtype=np.float64)]
    )
    y_score = torch.cat([pos_logits, neg_logits]).sigmoid().cpu().numpy()
    return float(roc_auc_score(y_true, y_score))


@torch.no_grad()
def evaluate_ranking(
    model: RecommenderGNN,
    data: Data,
    pos_edge_label_index: torch.Tensor,
    all_pos_edges: set[tuple[int, int]],
    k: int = 10,
    neg_per_positive: int = 99,
    device: torch.device | None = None,
    max_users: int = 500,
    seed: int = 0,
) -> dict[str, float]:
    """
    Precision@K and Recall@K with sampled negatives.

    For each evaluated user we rank the held-out positives together with
    ``neg_per_positive`` random non-interacted businesses.
    """
    device = device or pos_edge_label_index.device
    model.eval()

    # Group test positives by user.
    user_to_pos: dict[int, list[int]] = defaultdict(list)
    src = pos_edge_label_index[0].tolist()
    dst = pos_edge_label_index[1].tolist()
    for u, b in zip(src, dst):
        user_to_pos[u].append(b)

    users = list(user_to_pos.keys())
    rng = np.random.default_rng(seed)
    if len(users) > max_users:
        users = list(rng.choice(users, size=max_users, replace=False))

    node_ids = data.x.to(device)
    edge_index = data.edge_index.to(device)
    z = model.encode(node_ids, edge_index)

    num_users = int(data.num_users)
    num_businesses = int(data.num_businesses)

    precisions: list[float] = []
    recalls: list[float] = []

    for u in users:
        positives = user_to_pos[u]
        n_pos = len(positives)

        # Sample negatives not in the global positive set for this user.
        neg_biz: list[int] = []
        while len(neg_biz) < neg_per_positive:
            need = neg_per_positive - len(neg_biz)
            candidates = rng.integers(0, num_businesses, size=need * 3) + num_users
            for b in candidates:
                b = int(b)
                if (u, b) not in all_pos_edges and b not in neg_biz:
                    neg_biz.append(b)
                    if len(neg_biz) >= neg_per_positive:
                        break

        candidates = positives + neg_biz
        edge_index_u = torch.tensor(
            [[u] * len(candidates), candidates],
            dtype=torch.long,
            device=device,
        )
        scores = model.decode(z, edge_index_u)
        ranked = torch.argsort(scores, descending=True).tolist()
        top_k = {candidates[i] for i in ranked[:k]}

        hits = len(top_k.intersection(positives))
        precisions.append(hits / k)
        recalls.append(hits / n_pos)

    return {
        f"precision@{k}": float(np.mean(precisions)),
        f"recall@{k}": float(np.mean(recalls)),
    }


@torch.no_grad()
def full_evaluation(
    model: RecommenderGNN,
    data: Data,
    split: str = "test",
    k: int = 10,
    auc_neg_ratio: int = 1,
    rank_neg_ratio: int = 99,
    device: torch.device | None = None,
    seed: int = 0,
) -> dict[str, float]:
    """Run AUC + ranking metrics on ``split`` ∈ {val, test}."""
    device = device or next(model.parameters()).device
    if split == "val":
        pos = data.val_pos_edge_label_index
    elif split == "test":
        pos = data.test_pos_edge_label_index
    else:
        raise ValueError(f"Unknown split: {split}")

    all_pos = build_edge_set(data.train_pos_edge_label_index)
    all_pos |= build_edge_set(data.val_pos_edge_label_index)
    all_pos |= build_edge_set(data.test_pos_edge_label_index)

    auc = evaluate_auc(
        model,
        data,
        pos,
        all_pos_edges=all_pos,
        neg_ratio=auc_neg_ratio,
        device=device,
        seed=seed,
    )
    ranking = evaluate_ranking(
        model,
        data,
        pos,
        all_pos_edges=all_pos,
        k=k,
        neg_per_positive=rank_neg_ratio,
        device=device,
        seed=seed + 1,
    )
    return {"auc": auc, **ranking}
