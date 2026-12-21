"""The network of the learned put-away rule of the storage pilot (storage/learned.py).

Not in the thesis. The pilot asks whether a storage rule can learn where to put arriving stock
away, trained on the loaded time of the stock it places (training/storage_ppo.py). The network
is the routers' encoder family (models/gnn_encoder.py), with its own weights and its own vertex
features, run over the whole graph, since storage decides for the whole warehouse at once.

One choice picks a shelf for one SKU. The readout is the mean of h^(L) over every vertex, then
the SKU's features. A shelf's score is an MLP over the readout and the shelf's own h^(L), the
same shape as the routers' move score, so the network has one output per storage vertex and the
same weights run on a warehouse of any size. Shelves without room for one more unit are masked.
The value is an MLP over the readout.

The vertex and SKU features are built by storage/learned.py, which owns their order. The
graph's edges are fixed for an instance, so they are a buffer outside the state dict, and a
checkpoint loads on any instance.
"""

from __future__ import annotations

import torch
from pydantic import BaseModel, ConfigDict, NonNegativeInt, PositiveInt
from torch import nn

from slap_mapd_coupling.models.gnn_encoder import GNNEncoder, GNNEncoderConfig


class StoragePolicyConfig(BaseModel):
    """The network's sizes. The defaults are the routers' (L 2, width 32, head width 32 in
    every config of configs/), copied as starting values, not chosen for storage."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    num_rounds: NonNegativeInt = 2
    hidden_width: PositiveInt = 32
    head_hidden_width: PositiveInt = 32


def _network(input_dim: int, hidden_width: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(input_dim, hidden_width), nn.ReLU(), nn.Linear(hidden_width, 1))


class StoragePolicy(nn.Module):
    """Shelf logits and the value for a batch of storage choices on one instance.

    `edge_index` [E, 2] holds one row per undirected pair of vertex rows, and `storage_index`
    [S] the rows of the storage vertices, in the order the logits are given.
    """

    edge_index: torch.Tensor
    storage_index: torch.Tensor

    def __init__(
        self,
        config: StoragePolicyConfig,
        node_feature_dim: int,
        sku_feature_dim: int,
        edge_index: torch.Tensor,
        storage_index: torch.Tensor,
    ) -> None:
        super().__init__()
        self.config = config
        self.node_feature_dim = node_feature_dim
        self.sku_feature_dim = sku_feature_dim
        self.encoder = GNNEncoder(
            GNNEncoderConfig(
                num_rounds=config.num_rounds,
                hidden_width=config.hidden_width,
                communication=False,
                pooling="mean",
                node_feature_dim=node_feature_dim,
            )
        )
        embedding = self.encoder.embedding_dim
        readout = embedding + sku_feature_dim
        self.score = _network(readout + embedding, config.head_hidden_width)
        self.value_net = _network(readout, config.head_hidden_width)
        self.register_buffer("edge_index", edge_index.long(), persistent=False)
        self.register_buffer("storage_index", storage_index.long(), persistent=False)

    def bind(self, edge_index: torch.Tensor, storage_index: torch.Tensor) -> None:
        """Point the network at another warehouse of the same kind, which has its own edges and
        storage vertices. The weights do not depend on the graph, so one policy plays them all."""
        self.edge_index = edge_index.long().to(self.edge_index.device)
        self.storage_index = storage_index.long().to(self.storage_index.device)

    def forward(
        self,
        node_features: torch.Tensor,
        sku_features: torch.Tensor,
        mask: torch.Tensor,
        edge_index: torch.Tensor | None = None,
        storage_index: torch.Tensor | None = None,
        edge_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Logits [B, S], -inf where `mask` [B, S] is False, and the value [B].
        node_features [B, N, node_feature_dim], sku_features [B, sku_feature_dim]. The graph is
        the one bound to the policy, or, for a batch that mixes warehouses of one size, each
        sample's own: edge_index [B, E, 2] padded to the longest, with edge_mask [B, E] marking
        the real edges, and storage_index [B, S]."""
        batch, num_nodes, _ = node_features.shape
        node_mask = torch.ones(batch, num_nodes, device=node_features.device)
        if edge_index is None:
            edges = self.edge_index.unsqueeze(0).expand(batch, -1, -1)
        else:
            edges = edge_index
        if edge_mask is None:
            edge_mask = torch.ones(batch, edges.shape[1], device=node_features.device)
        h = self.encoder.embed_padded(node_features, node_mask, edges, edge_mask)  # [B, N, D]
        z = torch.cat([h.mean(dim=1), sku_features], dim=-1)  # [B, readout]
        if storage_index is None:
            shelves = h[:, self.storage_index]  # [B, S, D]
        else:
            rows = torch.arange(batch, device=h.device).unsqueeze(1)
            shelves = h[rows, storage_index]  # [B, S, D]
        pairs = torch.cat([z.unsqueeze(1).expand(-1, shelves.shape[1], -1), shelves], dim=-1)
        logits = self.score(pairs).squeeze(-1)
        logits = logits.masked_fill(~mask, float("-inf"))
        return logits, self.value_net(z).squeeze(-1)
