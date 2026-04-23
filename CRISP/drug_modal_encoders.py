"""Encoders and projection wrappers for multimodal drug features."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn


@dataclass
class ModalEncoderConfig:
    """Shared configuration for modal wrappers."""

    input_dim: int
    d_model: int
    dropout: float = 0.1


class RDKitDescriptorProjector(nn.Module):
    """Project descriptor vectors to the common multimodal space.

    Input shape: ``[batch, rdkit_dim]``
    Output shape: ``[batch, d_model]``
    """

    def __init__(self, config: ModalEncoderConfig):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(config.input_dim, config.d_model),
            nn.LayerNorm(config.d_model),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )

    def forward(self, rdkit_features: torch.Tensor) -> torch.Tensor:
        return self.projector(rdkit_features)


class _FrozenBackboneWrapper(nn.Module):
    """Base class for frozen external encoders with trainable projections.

    If no external encoder is provided, inputs are assumed to already be
    precomputed token features and only the trainable projection is applied.
    """

    backbone_name: str = "external-backbone"

    def __init__(
        self,
        config: ModalEncoderConfig,
        external_encoder: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.external_encoder = external_encoder
        if self.external_encoder is not None:
            self.external_encoder.eval()
            for parameter in self.external_encoder.parameters():
                parameter.requires_grad = False

        self.projector = nn.Sequential(
            nn.Linear(config.input_dim, config.d_model),
            nn.LayerNorm(config.d_model),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )

    def encode_tokens(self, inputs: torch.Tensor) -> torch.Tensor:
        if self.external_encoder is None:
            return inputs

        with torch.no_grad():
            return self.external_encoder(inputs)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        tokens = self.encode_tokens(inputs)
        if tokens.dim() != 3:
            raise ValueError(
                f"{self.backbone_name} wrapper expects token inputs with shape "
                f"[batch, seq_len, feature_dim], got {tuple(tokens.shape)}"
            )
        return self.projector(tokens)


class SwinOCSREncoderWrapper(_FrozenBackboneWrapper):
    """Wrapper for a frozen SwinOCSR image encoder."""

    backbone_name = "SwinOCSR"


class GINMoMuEncoderWrapper(_FrozenBackboneWrapper):
    """Wrapper for a frozen GIN-MoMu graph encoder."""

    backbone_name = "GIN-MoMu"
