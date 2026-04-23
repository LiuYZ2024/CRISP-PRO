"""Utilities for reproducible fake multimodal drug features.

This module is used to structurally test the multimodal drug encoder before
real molecular image and graph preprocessing is available.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, Optional

import torch


@dataclass
class FakeModalSpec:
    """Shape specification for fake modal features."""

    image_seq_len: int
    image_feature_dim: int
    graph_seq_len: int
    graph_feature_dim: int
    seed: int = 17


class DrugFakeModalProvider:
    """Create deterministic fake image/graph modal features.

    The generated tensors are deterministic per drug identity, so repeated
    training runs with the same seed and batch content are reproducible.
    """

    def __init__(self, spec: FakeModalSpec):
        self.spec = spec

    def _stable_seed(
        self,
        rdkit_row: torch.Tensor,
        drug_idx: Optional[int] = None,
    ) -> int:
        if drug_idx is not None:
            return self.spec.seed + int(drug_idx)

        payload = rdkit_row.detach().cpu().numpy().tobytes()
        digest = hashlib.sha256(payload).hexdigest()
        return self.spec.seed + int(digest[:8], 16)

    def build(
        self,
        rdkit_features: torch.Tensor,
        drugs_idx: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Create deterministic fake modal features.

        Args:
            rdkit_features: Tensor with shape ``[batch, rdkit_dim]``.
            drugs_idx: Optional tensor with shape ``[batch]``.

        Returns:
            Dictionary with:
            - ``image_features``: ``[batch, image_seq_len, image_feature_dim]``
            - ``graph_features``: ``[batch, graph_seq_len, graph_feature_dim]``
        """

        batch_size = rdkit_features.shape[0]
        device = rdkit_features.device
        dtype = rdkit_features.dtype

        image_features = []
        graph_features = []

        detached_idx = None
        if drugs_idx is not None:
            detached_idx = drugs_idx.detach().cpu().view(-1).tolist()

        for row_idx in range(batch_size):
            drug_idx = None if detached_idx is None else detached_idx[row_idx]
            seed = self._stable_seed(rdkit_features[row_idx], drug_idx)
            generator = torch.Generator(device="cpu")
            generator.manual_seed(seed)

            image_features.append(
                torch.randn(
                    self.spec.image_seq_len,
                    self.spec.image_feature_dim,
                    generator=generator,
                    dtype=dtype,
                )
            )
            graph_features.append(
                torch.randn(
                    self.spec.graph_seq_len,
                    self.spec.graph_feature_dim,
                    generator=generator,
                    dtype=dtype,
                )
            )

        return {
            "image_features": torch.stack(image_features, dim=0).to(device),
            "graph_features": torch.stack(graph_features, dim=0).to(device),
        }
