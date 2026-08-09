from __future__ import annotations

from typing import Dict

import torch
from torch import Tensor
import torch.nn.functional as F


def _valid(lengths: Tensor, t: int, device) -> Tensor:
    return torch.arange(t, device=device)[None, :] < lengths.to(device)[:, None]


def imcc_loss(modality_features: Dict[str, Tensor], availability_mask: Tensor,
              lengths: Tensor, eps: float = 1e-8) -> Tensor:
    names = [n for n in ("audio", "visual", "flow") if n in modality_features]
    losses = []
    valid = _valid(lengths, next(iter(modality_features.values())).shape[1], availability_mask.device)
    for i, left in enumerate(names):
        for j in range(i + 1, len(names)):
            right = names[j]
            pair_mask = availability_mask[:, i] * availability_mask[:, j]
            token_mask = valid & pair_mask[:, None].bool()
            if not token_mask.any():
                continue
            cosine = F.cosine_similarity(modality_features[left], modality_features[right], dim=-1, eps=eps)
            losses.append((1.0 - cosine)[token_mask].mean())
    return torch.stack(losses).mean() if losses else next(iter(modality_features.values())).new_zeros(())


def gram_matrix(x: Tensor, lengths: Tensor | None = None) -> Tensor:
    if lengths is not None:
        mask = _valid(lengths, x.shape[1], x.device).to(x.dtype).unsqueeze(-1)
        x = x * mask
        denom = lengths.to(x.dtype).clamp_min(1).view(-1, 1, 1)
    else:
        denom = x.new_tensor(float(x.shape[1]))
    return torch.bmm(x.transpose(1, 2), x) / denom


def fipc_loss(modality_features: Dict[str, Tensor], fusion_summary: Tensor,
              availability_mask: Tensor, lengths: Tensor) -> Tensor:
    names = [n for n in ("audio", "visual", "flow") if n in modality_features]
    fusion_gram = gram_matrix(fusion_summary, lengths)
    terms = []
    for i, name in enumerate(names):
        present = availability_mask[:, i].bool()
        if present.any():
            target = gram_matrix(modality_features[name], lengths)
            terms.append((fusion_gram[present] - target[present]).pow(2).mean())
    return torch.stack(terms).mean() if terms else fusion_summary.new_zeros(())

