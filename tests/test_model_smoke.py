import sys
from pathlib import Path

import pytest
torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).parents[1]))

from rip.config import ModelConfig
from rip.models.msbt import RIPMSBT


def test_model_forward_returns_structured_output():
    cfg = ModelConfig(audio_dim=8, visual_dim=10, flow_dim=10, hidden_dim=8,
                      ffn_dim=16, n_heads=2, n_transformer_layers=1, n_bottleneck=4)
    model = RIPMSBT(cfg)
    x = torch.randn(2, 6, 8)
    v = torch.randn(2, 6, 10)
    f = torch.randn(2, 6, 10)
    out = model(x, v, f, torch.tensor([6, 4]))
    assert out.video_logits.shape == (2,)
    assert out.snippet_logits.shape[:2] == (2, 6)
    assert out.fusion_summary.shape == (2, 6, 8)
    assert set(out.modality_features) == {"audio", "visual", "flow"}

