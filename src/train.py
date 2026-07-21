"""
Training pipeline for Yelp GraphSAGE link prediction.

Usage
-----
    py -3 -m src.train
    py -3 -m src.train --epochs 20 --max-reviews 50000 --device cuda
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam
from tqdm import tqdm

# Allow running as `python src/train.py` from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.data_loader import build_interactions
from src.evaluate import build_edge_set, full_evaluation, sample_negative_edges
from src.graph_builder import build_pyg_data
from src.model import RecommenderGNN


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Yelp GraphSAGE recommender")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--embedding-dim", type=int, default=config.EMBEDDING_DIM)
    parser.add_argument("--hidden-dim", type=int, default=config.HIDDEN_DIM)
    parser.add_argument("--num-layers", type=int, default=config.NUM_LAYERS)
    parser.add_argument("--dropout", type=float, default=config.DROPOUT)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--neg-ratio", type=int, default=config.NEG_RATIO)
    parser.add_argument("--max-reviews", type=int, default=config.MAX_REVIEWS)
    parser.add_argument("--test-ratio", type=float, default=config.TEST_RATIO)
    parser.add_argument("--val-ratio", type=float, default=config.VAL_RATIO)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--device", type=str, default=config.DEVICE)
    parser.add_argument("--k", type=int, default=config.K)
    parser.add_argument(
        "--cities",
        nargs="*",
        default=config.CITY_FILTER,
        help="City filter (default from config.py)",
    )
    return parser.parse_args()


def train_epoch(
    model: RecommenderGNN,
    data,
    optimizer: Adam,
    all_pos_edges: set[tuple[int, int]],
    batch_size: int,
    neg_ratio: int,
    device: torch.device,
    epoch: int,
) -> float:
    """One epoch of binary cross-entropy with negative sampling."""
    model.train()
    pos = data.train_pos_edge_label_index
    num_pos = pos.size(1)
    perm = torch.randperm(num_pos, device=device)

    node_ids = data.x.to(device)
    edge_index = data.edge_index.to(device)

    total_loss = 0.0
    n_batches = 0

    for start in range(0, num_pos, batch_size):
        optimizer.zero_grad()
        batch_idx = perm[start : start + batch_size]
        pos_batch = pos[:, batch_idx].to(device)

        neg_batch = sample_negative_edges(
            num_users=int(data.num_users),
            num_businesses=int(data.num_businesses),
            num_samples=pos_batch.size(1) * neg_ratio,
            existing_edges=all_pos_edges,
            device=device,
            seed=epoch * 100_000 + start,
        )

        # Encode once per batch (full-graph GraphSAGE; fine for sampled Yelp subsets).
        z = model.encode(node_ids, edge_index)
        pos_logits = model.decode(z, pos_batch)
        neg_logits = model.decode(z, neg_batch)

        logits = torch.cat([pos_logits, neg_logits], dim=0)
        labels = torch.cat(
            [
                torch.ones(pos_logits.size(0), device=device),
                torch.zeros(neg_logits.size(0), device=device),
            ],
            dim=0,
        )
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device(
        args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}")

    print("Loading interactions...")
    interactions = build_interactions(
        city_filter=list(args.cities) if args.cities else None,
        max_reviews=args.max_reviews,
    )
    print(interactions.summary())

    print("Building graph...")
    bundle = build_pyg_data(
        interactions,
        test_ratio=args.test_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    data = bundle.data
    print(
        f"Nodes: {data.num_nodes:,} | "
        f"Train MP edges: {data.edge_index.size(1):,} | "
        f"Train pos: {data.train_pos_edge_label_index.size(1):,}"
    )

    model = RecommenderGNN(
        num_nodes=data.num_nodes,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)

    optimizer = Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=config.WEIGHT_DECAY,
    )

    all_pos = build_edge_set(data.train_pos_edge_label_index)
    all_pos |= build_edge_set(data.val_pos_edge_label_index)
    all_pos |= build_edge_set(data.test_pos_edge_label_index)

    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    best_val_auc = -1.0
    best_path = config.CHECKPOINT_DIR / "best_model.pt"

    print("Training...")
    for epoch in tqdm(range(1, args.epochs + 1), desc="Epochs"):
        loss = train_epoch(
            model=model,
            data=data,
            optimizer=optimizer,
            all_pos_edges=all_pos,
            batch_size=args.batch_size,
            neg_ratio=args.neg_ratio,
            device=device,
            epoch=epoch,
        )

        if epoch % 5 == 0 or epoch == 1 or epoch == args.epochs:
            val_metrics = full_evaluation(
                model,
                data,
                split="val",
                k=args.k,
                device=device,
                seed=args.seed + epoch,
            )
            print(
                f"Epoch {epoch:03d} | loss={loss:.4f} | "
                f"val AUC={val_metrics['auc']:.4f} | "
                f"P@{args.k}={val_metrics[f'precision@{args.k}']:.4f} | "
                f"R@{args.k}={val_metrics[f'recall@{args.k}']:.4f}"
            )
            if val_metrics["auc"] > best_val_auc:
                best_val_auc = val_metrics["auc"]
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "num_nodes": data.num_nodes,
                        "num_users": int(data.num_users),
                        "num_businesses": int(data.num_businesses),
                        "args": vars(args),
                        "val_auc": best_val_auc,
                    },
                    best_path,
                )

    print(f"\nBest val AUC: {best_val_auc:.4f}")
    print(f"Loading checkpoint: {best_path}")
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])

    test_metrics = full_evaluation(
        model,
        data,
        split="test",
        k=args.k,
        device=device,
        seed=args.seed + 999,
    )
    print(
        f"Test AUC={test_metrics['auc']:.4f} | "
        f"P@{args.k}={test_metrics[f'precision@{args.k}']:.4f} | "
        f"R@{args.k}={test_metrics[f'recall@{args.k}']:.4f}"
    )


if __name__ == "__main__":
    main()
