"""GraphSAGE and R-GCN link prediction models."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv, SAGEConv


class GraphSAGELinkPredictor(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 128,
        embedding_channels: int = 64,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.dropout = dropout
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, embedding_channels)
        self.decoder = nn.Sequential(
            nn.Linear(embedding_channels * 2, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, 1),
        )

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return F.normalize(x, p=2, dim=-1)

    def decode(
        self,
        embeddings: torch.Tensor,
        source_idx: torch.Tensor,
        target_idx: torch.Tensor,
    ) -> torch.Tensor:
        pair = torch.cat(
            [embeddings[source_idx], embeddings[target_idx]],
            dim=-1,
        )
        return self.decoder(pair).view(-1)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        source_idx: torch.Tensor,
        target_idx: torch.Tensor,
    ) -> torch.Tensor:
        embeddings = self.encode(x, edge_index)
        return self.decode(embeddings, source_idx, target_idx)


class RGCNLinkPredictor(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_relations: int,
        hidden_channels: int = 128,
        embedding_channels: int = 64,
        num_bases: int = 32,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.dropout = dropout
        self.conv1 = RGCNConv(
            in_channels,
            hidden_channels,
            num_relations,
            num_bases=num_bases,
        )
        self.conv2 = RGCNConv(
            hidden_channels,
            embedding_channels,
            num_relations,
            num_bases=num_bases,
        )
        self.decoder = nn.Sequential(
            nn.Linear(embedding_channels * 2, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, 1),
        )

    def encode(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
    ) -> torch.Tensor:
        x = self.conv1(x, edge_index, edge_type)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index, edge_type)
        return F.normalize(x, p=2, dim=-1)

    def decode(
        self,
        embeddings: torch.Tensor,
        source_idx: torch.Tensor,
        target_idx: torch.Tensor,
    ) -> torch.Tensor:
        pair = torch.cat(
            [embeddings[source_idx], embeddings[target_idx]],
            dim=-1,
        )
        return self.decoder(pair).view(-1)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        source_idx: torch.Tensor,
        target_idx: torch.Tensor,
    ) -> torch.Tensor:
        embeddings = self.encode(x, edge_index, edge_type)
        return self.decode(embeddings, source_idx, target_idx)
