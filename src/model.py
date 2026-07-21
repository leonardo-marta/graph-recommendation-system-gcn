"""
GraphSAGE encoder + dot-product decoder for link prediction.

Architecture
------------
1. Embedding table maps each node id → dense vector.
2. Stacked SAGEConv layers propagate neighbourhood information.
3. Link score = sigmoid( <h_u, h_v> ) for a candidate user–business pair.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv


class GraphSAGEEncoder(nn.Module):
    """Multi-layer GraphSAGE producing node embeddings."""

    def __init__(
        self,
        num_nodes: int,
        embedding_dim: int = 64,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")

        self.embedding = nn.Embedding(num_nodes, embedding_dim)
        self.dropout = dropout

        dims = [embedding_dim] + [hidden_dim] * num_layers
        self.convs = nn.ModuleList(
            [SAGEConv(dims[i], dims[i + 1]) for i in range(num_layers)]
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.embedding.weight)
        for conv in self.convs:
            conv.reset_parameters()

    def forward(self, node_ids: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        node_ids :
            LongTensor of shape [N] with global node indices (usually ``arange(N)``).
        edge_index :
            LongTensor of shape [2, E] used for message passing.

        Returns
        -------
        Tensor [N, hidden_dim]
        """
        x = self.embedding(node_ids)
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class LinkPredictor(nn.Module):
    """Dot-product decoder for bipartite link prediction."""

    def forward(self, z: torch.Tensor, edge_label_index: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        z :
            Node embeddings [N, D].
        edge_label_index :
            Candidate edges [2, E] (src, dst).

        Returns
        -------
        Raw logits [E] (apply sigmoid externally for probabilities).
        """
        src, dst = edge_label_index
        return (z[src] * z[dst]).sum(dim=-1)


class RecommenderGNN(nn.Module):
    """End-to-end GraphSAGE recommender."""

    def __init__(
        self,
        num_nodes: int,
        embedding_dim: int = 64,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.encoder = GraphSAGEEncoder(
            num_nodes=num_nodes,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.decoder = LinkPredictor()

    def encode(self, node_ids: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.encoder(node_ids, edge_index)

    def decode(self, z: torch.Tensor, edge_label_index: torch.Tensor) -> torch.Tensor:
        return self.decoder(z, edge_label_index)

    def forward(
        self,
        node_ids: torch.Tensor,
        edge_index: torch.Tensor,
        edge_label_index: torch.Tensor,
    ) -> torch.Tensor:
        z = self.encode(node_ids, edge_index)
        return self.decode(z, edge_label_index)


# Alias kept for readers who prefer a GCN naming in docs / imports.
GraphSAGERecommender = RecommenderGNN
