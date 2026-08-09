from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None


@dataclass
class DataConfig:
    rgb_list: str = "../list/rgb.list"
    flow_list: str = "../list/flow.list"
    audio_list: str = "../list/audio.list"
    test_rgb_list: str = "../list/rgb_test.list"
    test_flow_list: str = "../list/flow_test.list"
    test_audio_list: str = "../list/audio_test.list"
    gt: str = "../list/gt.npy"
    max_seq_len: int = 200
    snippets_per_audio: int = 5
    frames_per_snippet: int = 16
    audio_dim: int = 128
    visual_dim: int = 1024
    flow_dim: int = 1024


@dataclass
class ModelConfig:
    audio_dim: int = 128
    visual_dim: int = 1024
    flow_dim: int = 1024
    hidden_dim: int = 128
    ffn_dim: int = 128
    n_heads: int = 4
    dropout: float = 0.2
    n_transformer_layers: int = 4
    n_bottleneck: int = 16
    bottleneck_std: float = 0.15
    mil_dropout: float = 0.6
    rtp_stages: str = "last"


@dataclass
class LossConfig:
    missing_prob: float = 0.5
    queue_length: int = 50
    temperature: float = 1.0
    info_temperature: float = 0.5
    eps: float = 1e-8
    disable_modulation: bool = False
    rtp_weight: float = 1.0
    hcc_weight: float = 1.0


@dataclass
class TrainConfig:
    batch_size: int = 64
    workers: int = 0
    lr: float = 0.005
    weight_decay: float = 5e-4
    epochs: int = 50
    seed: int = 0
    device: str = "auto"
    output_dir: str = "checkpoints"
    log_dir: str = "logs"


@dataclass
class RIPConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def _merge_dataclass(cls, values: Mapping[str, Any] | None):
    values = dict(values or {})
    allowed = {f.name for f in cls.__dataclass_fields__.values()}
    return cls(**{k: v for k, v in values.items() if k in allowed})


def load_config(path: str | Path | None = None) -> RIPConfig:
    """Load YAML configuration; defaults remain usable without PyYAML."""
    if path is None:
        return RIPConfig()
    path = Path(path).expanduser().resolve()
    if yaml is None:
        raise ImportError("PyYAML is required to load a YAML configuration")
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    cfg = RIPConfig(
        data=_merge_dataclass(DataConfig, raw.get("data")),
        model=_merge_dataclass(ModelConfig, raw.get("model")),
        loss=_merge_dataclass(LossConfig, raw.get("loss")),
        train=_merge_dataclass(TrainConfig, raw.get("train")),
    )
    # Paths in the distributed config are relative to the repository root.
    root = path.parent.parent
    for field_name in ("rgb_list", "flow_list", "audio_list", "test_rgb_list",
                       "test_flow_list", "test_audio_list", "gt"):
        value = getattr(cfg.data, field_name)
        p = Path(value)
        if not p.is_absolute():
            setattr(cfg.data, field_name, str((root / p).resolve()))
    return cfg

