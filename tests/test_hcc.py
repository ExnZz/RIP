import sys
from pathlib import Path

import pytest
torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).parents[1]))

from rip.losses.hcc import imcc_loss, fipc_loss


def test_imcc_ignores_absent_modalities():
    feats = {k: torch.randn(2, 4, 8) for k in ("audio", "visual", "flow")}
    mask = torch.tensor([[1, 1, 0], [1, 0, 0]])
    loss = imcc_loss(feats, mask, torch.tensor([4, 4]))
    assert torch.isfinite(loss)
    assert loss >= 0


def test_fipc_is_finite_with_single_present_modality():
    feats = {k: torch.randn(2, 4, 8) for k in ("audio", "visual", "flow")}
    fusion = torch.randn(2, 4, 8)
    loss = fipc_loss(feats, fusion, torch.tensor([[1, 0, 0], [0, 1, 0]]), torch.tensor([4, 4]))
    assert torch.isfinite(loss)

