"""Stable interfaces for future multimodal drug feature caching."""

from __future__ import annotations

from typing import Dict, Optional

import torch


class DrugModalCache:
    """Placeholder cache/provider interface for real modal features.

    This v1 implementation intentionally does not provide a full caching
    backend. It exists so the multimodal encoder has a stable extension point
    once real 2D molecular images and graph features are preprocessed.
    """

    def get_modal_features(
        self,
        drugs_idx: Optional[torch.Tensor] = None,
        rdkit_features: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        raise NotImplementedError(
            "Real molecular image/graph cache is not implemented in v1. "
            "Use fake modal data mode or provide explicit modal_inputs."
        )
