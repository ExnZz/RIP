import sys
from pathlib import Path

import pytest
torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).parents[1]))

from rip.losses.rtp import attention_relation_matrix, focal_attention_loss, infonce_mi


def test_relation_matrix_is_invariant_to_row_scaling():
    x = torch.randn(2, 2, 4, 4)
    r1 = attention_relation_matrix(x, torch.tensor([4, 3]))
    r2 = attention_relation_matrix(x * torch.rand(2, 2, 4, 1).abs(), torch.tensor([4, 3]))
    assert torch.allclose(r1[:, :, :3, :3], r2[:, :, :3, :3], atol=1e-5)


def test_focal_attention_loss_zero_for_equal_maps():
    x = torch.softmax(torch.randn(2, 2, 4, 4), -1)
    assert focal_attention_loss(x, x, torch.tensor([4, 3])) < 1e-8


def test_infonce_mi_is_finite_for_constant_features():
    x = torch.ones(2, 4, 8)
    y = torch.ones(2, 4, 8)
    value = infonce_mi(x, y, torch.tensor([4, 3]))
    assert torch.isfinite(value)

