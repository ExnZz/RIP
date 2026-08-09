from __future__ import annotations

from itertools import combinations

import torch
from torch import Tensor


def sample_missing_mask(
    batch_size: int,
    num_modalities: int = 3,
    dropout_prob: float = 0.5,
    generator: torch.Generator | None = None,
    allow_all_missing: bool = False,
) -> Tensor:
    if not 0.0 <= dropout_prob <= 1.0:
        raise ValueError("dropout_prob must be in [0, 1]")
    if batch_size < 1 or num_modalities < 1:
        raise ValueError("batch_size and num_modalities must be positive")
    mask = (torch.rand(batch_size, num_modalities, generator=generator) >= dropout_prob).long()
    if not allow_all_missing:
        empty = mask.sum(dim=1) == 0
        if empty.any():
            choices = torch.randint(num_modalities, (int(empty.sum()),), generator=generator)
            mask[empty, choices] = 1
    return mask


def evaluation_masks(
    batch_size: int,
    num_modalities: int,
    missing_rate: float,
    mode: str = "unimodal",
    seed: int = 0,
) -> Tensor:
    """Create deterministic masks; rate is the probability of applying a condition."""
    if mode not in {"full", "unimodal", "bimodal"}:
        raise ValueError("mode must be full, unimodal, or bimodal")
    if not 0.0 <= missing_rate <= 1.0:
        raise ValueError("missing_rate must be in [0, 1]")
    if mode == "full":
        return torch.ones(batch_size, num_modalities, dtype=torch.long)
    generator = torch.Generator().manual_seed(seed)
    mask = torch.ones(batch_size, num_modalities, dtype=torch.long)
    count = 1 if mode == "unimodal" else min(2, num_modalities - 1)
    apply = torch.rand(batch_size, generator=generator) < missing_rate
    for i in torch.where(apply)[0].tolist():
        missing = torch.randperm(num_modalities, generator=generator)[:count]
        mask[i, missing] = 0
    return mask


def masks_for_rate(num_samples: int, rate: float, mode: str, seed: int = 0) -> Tensor:
    return evaluation_masks(num_samples, 3, rate, mode, seed)

