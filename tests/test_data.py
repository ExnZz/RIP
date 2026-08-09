import sys
from pathlib import Path

import pytest
torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).parents[1]))

from rip.data.masking import sample_missing_mask, evaluation_masks


def test_mask_sampler_never_all_missing_by_default():
    mask = sample_missing_mask(512, 3, 0.5, generator=torch.Generator().manual_seed(3))
    assert mask.shape == (512, 3)
    assert torch.all(mask.sum(dim=1) >= 1)


def test_mask_sampler_boundaries():
    assert torch.all(sample_missing_mask(8, 3, 0.0) == 1)
    assert torch.all(sample_missing_mask(8, 3, 1.0).sum(dim=1) == 1)


def test_evaluation_masks_are_reproducible():
    a = evaluation_masks(12, 3, 0.75, mode="unimodal", seed=9)
    b = evaluation_masks(12, 3, 0.75, mode="unimodal", seed=9)
    assert torch.equal(a, b)
    assert torch.all(a.sum(dim=1) >= 1)

