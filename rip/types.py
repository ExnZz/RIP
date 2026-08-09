from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
from torch import Tensor


@dataclass
class ModelOutput:
    video_logits: Tensor
    snippet_logits: Tensor
    modality_features: Dict[str, Tensor]
    pair_features: Dict[str, Tensor]
    fusion_features: Tensor
    attention_maps: Dict[str, Tensor]
    fusion_summary: Tensor
    availability_mask: Tensor | None = None

