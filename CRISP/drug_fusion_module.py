"""Fusion blocks for multimodal drug encoding."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class DrugFusionConfig:
    """Configuration for the multimodal fusion block."""

    d_model: int = 128
    num_heads: int = 4
    ffn_hidden_dim: int = 256
    dropout: float = 0.1


class DrugFusionModule(nn.Module):
    """Fuse RDKit, image and graph features into one drug vector.

    Tensor shapes:
    - rdkit_token: ``[batch, d_model]``
    - image_tokens: ``[batch, image_seq_len, d_model]``
    - graph_tokens: ``[batch, graph_seq_len, d_model]``
    - output: ``[batch, d_model]``

    The module follows a lightweight Transformer-style pattern:
    1. RDKit token initializes the main query token.
    2. Cross-attention injects image information.
    3. Cross-attention injects graph information.
    4. FFN refines the final fused representation.
    """

    def __init__(self, config: DrugFusionConfig):
        super().__init__()
        self.config = config

        self.image_cross_attn = nn.MultiheadAttention(
            embed_dim=config.d_model,
            num_heads=config.num_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.graph_cross_attn = nn.MultiheadAttention(
            embed_dim=config.d_model,
            num_heads=config.num_heads,
            dropout=config.dropout,
            batch_first=True,
        )

        self.norm_img = nn.LayerNorm(config.d_model)
        self.norm_graph = nn.LayerNorm(config.d_model)
        self.norm_ffn = nn.LayerNorm(config.d_model)

        self.ffn = nn.Sequential(
            nn.Linear(config.d_model, config.ffn_hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.ffn_hidden_dim, config.d_model),
            nn.Dropout(config.dropout),
        )

    def forward(
        self,
        rdkit_token: torch.Tensor,
        image_tokens: torch.Tensor,
        graph_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Fuse multimodal tokens into a single vector."""

        main_token = rdkit_token.unsqueeze(1)

        image_update, _ = self.image_cross_attn(
            query=main_token,
            key=image_tokens,
            value=image_tokens,
            need_weights=False,
        )
        main_token = self.norm_img(main_token + image_update)

        graph_update, _ = self.graph_cross_attn(
            query=main_token,
            key=graph_tokens,
            value=graph_tokens,
            need_weights=False,
        )
        main_token = self.norm_graph(main_token + graph_update)

        ffn_update = self.ffn(main_token)
        main_token = self.norm_ffn(main_token + ffn_update)

        return main_token.squeeze(1)
