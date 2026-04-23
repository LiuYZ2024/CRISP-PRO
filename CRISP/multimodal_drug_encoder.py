"""Multimodal drug encoder with fake-data fallback."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional

import torch
from torch import nn

from CRISP.drug_fake_modal_provider import DrugFakeModalProvider, FakeModalSpec
from CRISP.drug_fusion_module import DrugFusionConfig, DrugFusionModule
from CRISP.drug_modal_cache import DrugModalCache
from CRISP.drug_modal_encoders import (
    GINMoMuEncoderWrapper,
    ModalEncoderConfig,
    RDKitDescriptorProjector,
    SwinOCSREncoderWrapper,
)


@dataclass
class MultimodalDrugEncoderConfig:
    """Configuration for the multimodal drug encoder."""

    enabled: bool = False
    use_fake_modal_data: bool = False
    d_model: int = 128
    fusion_num_heads: int = 4
    fusion_ffn_hidden_dim: int = 256
    dropout: float = 0.1
    image_seq_len: int = 16
    image_feature_dim: int = 256
    graph_seq_len: int = 12
    graph_feature_dim: int = 256
    fake_modal_seed: int = 17

    @classmethod
    def from_dict(
        cls,
        config: Optional[Dict],
        enabled: bool = False,
    ) -> "MultimodalDrugEncoderConfig":
        if config is None:
            return cls(enabled=enabled)
        payload = dict(config)
        payload.setdefault("enabled", enabled)
        return cls(**payload)

    def to_dict(self) -> Dict:
        return asdict(self)


class MultimodalDrugEncoder(nn.Module):
    """Fuse RDKit, image and graph drug features.

    Input:
    - ``rdkit_features``: ``[batch, rdkit_dim]``
    - optional ``modal_inputs`` dictionary containing:
      - ``image_features``: ``[batch, image_seq_len, image_feature_dim]``
      - ``graph_features``: ``[batch, graph_seq_len, graph_feature_dim]``

    Output:
    - ``g_d_fusion`` with shape ``[batch, rdkit_dim]``, so the original
      CRISP ``E_d`` and ``E_s`` blocks can be reused with minimal changes.
    """

    def __init__(
        self,
        rdkit_feature_dim: int,
        config: MultimodalDrugEncoderConfig,
        modal_cache: Optional[DrugModalCache] = None,
    ):
        super().__init__()
        self.rdkit_feature_dim = rdkit_feature_dim
        self.config = config
        self.modal_cache = modal_cache

        self.rdkit_projector = RDKitDescriptorProjector(
            ModalEncoderConfig(
                input_dim=rdkit_feature_dim,
                d_model=config.d_model,
                dropout=config.dropout,
            )
        )
        self.image_encoder = SwinOCSREncoderWrapper(
            ModalEncoderConfig(
                input_dim=config.image_feature_dim,
                d_model=config.d_model,
                dropout=config.dropout,
            )
        )
        self.graph_encoder = GINMoMuEncoderWrapper(
            ModalEncoderConfig(
                input_dim=config.graph_feature_dim,
                d_model=config.d_model,
                dropout=config.dropout,
            )
        )
        self.fusion = DrugFusionModule(
            DrugFusionConfig(
                d_model=config.d_model,
                num_heads=config.fusion_num_heads,
                ffn_hidden_dim=config.fusion_ffn_hidden_dim,
                dropout=config.dropout,
            )
        )
        self.output_projection = nn.Sequential(
            nn.Linear(config.d_model, rdkit_feature_dim),
            nn.LayerNorm(rdkit_feature_dim),
        )

        self.fake_provider = DrugFakeModalProvider(
            FakeModalSpec(
                image_seq_len=config.image_seq_len,
                image_feature_dim=config.image_feature_dim,
                graph_seq_len=config.graph_seq_len,
                graph_feature_dim=config.graph_feature_dim,
                seed=config.fake_modal_seed,
            )
        )

    def _resolve_modal_inputs(
        self,
        rdkit_features: torch.Tensor,
        drugs_idx: Optional[torch.Tensor] = None,
        modal_inputs: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        if modal_inputs is not None:
            return modal_inputs

        if self.config.use_fake_modal_data:
            return self.fake_provider.build(rdkit_features, drugs_idx=drugs_idx)

        if self.modal_cache is not None:
            return self.modal_cache.get_modal_features(
                drugs_idx=drugs_idx,
                rdkit_features=rdkit_features,
            )

        raise RuntimeError(
            "Multimodal drug encoder is enabled but no real modal inputs were "
            "provided and fake modal data mode is disabled."
        )

    def forward(
        self,
        rdkit_features: torch.Tensor,
        drugs_idx: Optional[torch.Tensor] = None,
        modal_inputs: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        modal_inputs = self._resolve_modal_inputs(
            rdkit_features=rdkit_features,
            drugs_idx=drugs_idx,
            modal_inputs=modal_inputs,
        )

        if "image_features" not in modal_inputs or "graph_features" not in modal_inputs:
            raise KeyError(
                "modal_inputs must contain 'image_features' and 'graph_features'."
            )
        image_features = modal_inputs["image_features"].to(rdkit_features.device)
        graph_features = modal_inputs["graph_features"].to(rdkit_features.device)

        feat_rdkit = self.rdkit_projector(rdkit_features)
        feat_img = self.image_encoder(image_features)
        feat_graph = self.graph_encoder(graph_features)

        fused = self.fusion(feat_rdkit, feat_img, feat_graph)
        return self.output_projection(fused)
