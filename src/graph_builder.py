"""
Build a bipartite user–business graph for PyTorch Geometric.

Node layout
-----------
Indices ``[0, num_users)``            → users
Indices ``[num_users, num_nodes)``    → businesses

Edges are undirected for message passing (review links in both directions).
Train / val / test masks operate on the *original* directed user→business edges.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch_geometric.data import Data

from src.data_loader import YelpInteractions


@dataclass
class GraphBundle:
    """Graph plus bookkeeping needed by the training / eval pipelines."""

    data: Data
    num_users: int
    num_businesses: int
    # Positive user→business edges as (2, E) tensors in *local* ids
    # (user in [0, U), business in [0, B)) before global offset.
    pos_edge_label_index: torch.Tensor  # full positive set before split


def _train_val_test_mask(
    num_edges: int,
    test_ratio: float,
    val_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Random edge split into train / val / test index arrays."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_edges)
    n_test = int(num_edges * test_ratio)
    n_val = int(num_edges * val_ratio)

    test_idx = perm[:n_test]
    val_idx = perm[n_test : n_test + n_val]
    train_idx = perm[n_test + n_val :]
    return train_idx, val_idx, test_idx


def build_pyg_data(
    interactions: YelpInteractions,
    test_ratio: float = 0.2,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> GraphBundle:
    """
    Convert :class:`YelpInteractions` into a PyG :class:`~torch_geometric.data.Data`.

    Attributes added to ``data``
    ----------------------------
    ``train_pos_edge_label_index``, ``val_pos_edge_label_index``,
    ``test_pos_edge_label_index`` : LongTensor [2, E_*]
        Positive supervision edges (user global idx, business global idx).
    ``edge_index`` : LongTensor [2, 2 * E_train]
        Undirected message-passing graph built from *training* positives only
        (avoids leakage of val/test links into neighbourhood aggregation).
    """
    num_users = interactions.num_users
    num_businesses = interactions.num_businesses
    num_nodes = num_users + num_businesses

    user_local = np.asarray(interactions.user_indices, dtype=np.int64)
    biz_local = np.asarray(interactions.business_indices, dtype=np.int64)

    # Global node ids: businesses are offset by num_users.
    user_global = user_local
    biz_global = biz_local + num_users

    pos_edge_label_index = torch.from_numpy(
        np.vstack([user_global, biz_global])
    ).long()

    train_idx, val_idx, test_idx = _train_val_test_mask(
        num_edges=pos_edge_label_index.size(1),
        test_ratio=test_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )

    def _select(indices: np.ndarray) -> torch.Tensor:
        return pos_edge_label_index[:, torch.from_numpy(indices)]

    train_pos = _select(train_idx)
    val_pos = _select(val_idx)
    test_pos = _select(test_idx)

    # Undirected edges for GNN message passing (train positives only).
    row, col = train_pos
    edge_index = torch.stack(
        [torch.cat([row, col]), torch.cat([col, row])],
        dim=0,
    )

    # Identity features: learnable embeddings are produced inside the model
    # from node ids, so we only store a trivial feature placeholder.
    x = torch.arange(num_nodes, dtype=torch.long)

    data = Data(
        x=x,
        edge_index=edge_index,
        num_nodes=num_nodes,
        train_pos_edge_label_index=train_pos,
        val_pos_edge_label_index=val_pos,
        test_pos_edge_label_index=test_pos,
        num_users=num_users,
        num_businesses=num_businesses,
    )

    return GraphBundle(
        data=data,
        num_users=num_users,
        num_businesses=num_businesses,
        pos_edge_label_index=pos_edge_label_index,
    )


if __name__ == "__main__":
    from src.data_loader import build_interactions

    interactions = build_interactions()
    bundle = build_pyg_data(interactions)
    print(bundle.data)
    print(
        f"Train edges: {bundle.data.train_pos_edge_label_index.size(1):,} | "
        f"Val: {bundle.data.val_pos_edge_label_index.size(1):,} | "
        f"Test: {bundle.data.test_pos_edge_label_index.size(1):,}"
    )
