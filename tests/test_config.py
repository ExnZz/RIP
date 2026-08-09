import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from rip.config import load_config


def test_load_default_config_resolves_paths():
    cfg = load_config(Path(__file__).parents[1] / "configs" / "xd_msbt.yaml")
    assert cfg.model.audio_dim == 128
    assert cfg.model.visual_dim == 1024
    assert cfg.loss.missing_prob == 0.5
    assert cfg.loss.queue_length == 50

