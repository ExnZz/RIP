from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset


@dataclass
class XDSample:
    audio: np.ndarray
    visual: np.ndarray
    flow: np.ndarray
    label: float | None
    video_id: str


def _read_list(path: str | Path) -> List[str]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"feature list does not exist: {p}")
    return [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_feature(path: str, dim: int) -> np.ndarray:
    arr = np.asarray(np.load(path), dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[1] != dim:
        raise ValueError(f"feature {path} has shape {arr.shape}, expected [T,{dim}]")
    return arr


def _resize(arr: np.ndarray, length: int, training: bool) -> tuple[np.ndarray, int]:
    if arr.shape[0] == 0:
        return np.zeros((length, arr.shape[1]), dtype=np.float32), 0
    valid = min(arr.shape[0], length)
    if arr.shape[0] <= length:
        out = np.zeros((length, arr.shape[1]), dtype=np.float32)
        out[: arr.shape[0]] = arr
        return out, valid
    indices = np.linspace(0, arr.shape[0] - 1, length, dtype=np.int64)
    return arr[indices], length


class XDDataset(Dataset):
    """XD-Violence feature-list dataset compatible with the parent repository."""

    def __init__(self, data_cfg, split: str = "train", training: bool | None = None):
        self.split = split
        self.training = split == "train" if training is None else training
        if split not in {"train", "test"}:
            raise ValueError("split must be train or test")
        rgb_key = "rgb_list" if split == "train" else "test_rgb_list"
        flow_key = "flow_list" if split == "train" else "test_flow_list"
        audio_key = "audio_list" if split == "train" else "test_audio_list"
        self.rgb = _read_list(getattr(data_cfg, rgb_key))
        self.flow = _read_list(getattr(data_cfg, flow_key))
        self.audio = _read_list(getattr(data_cfg, audio_key))
        if len(self.rgb) != len(self.flow):
            raise ValueError(f"RGB/Flow list lengths differ: {len(self.rgb)} vs {len(self.flow)}")
        if len(self.rgb) % data_cfg.snippets_per_audio != 0:
            raise ValueError("RGB list length is not divisible by snippets_per_audio")
        expected_audio = len(self.rgb) // data_cfg.snippets_per_audio
        if len(self.audio) != expected_audio:
            raise ValueError(f"Audio list has {len(self.audio)} entries; expected {expected_audio}")
        self.max_seq_len = int(data_cfg.max_seq_len)
        self.snippets_per_audio = int(data_cfg.snippets_per_audio)
        self.audio_dim = int(getattr(data_cfg, "audio_dim", 128))
        self.visual_dim = int(getattr(data_cfg, "visual_dim", 1024))
        self.flow_dim = int(getattr(data_cfg, "flow_dim", 1024))

    def __len__(self):
        return len(self.rgb)

    def __getitem__(self, index: int) -> XDSample:
        rgb_path = self.rgb[index]
        flow_path = self.flow[index]
        audio_path = self.audio[index // self.snippets_per_audio]
        visual = _load_feature(rgb_path, self.visual_dim)
        flow = _load_feature(flow_path, self.flow_dim)
        audio = _load_feature(audio_path, self.audio_dim)
        visual, _ = _resize(visual, self.max_seq_len, self.training)
        flow, _ = _resize(flow, self.max_seq_len, self.training)
        audio, _ = _resize(audio, self.max_seq_len, self.training)
        label = None if self.split == "test" else float("_label_A" not in rgb_path)
        return XDSample(audio, visual, flow, label, Path(rgb_path).stem)


def xd_collate(samples: list[XDSample]) -> Dict[str, Tensor | list[str]]:
    if not samples:
        raise ValueError("cannot collate an empty batch")
    tensors = {name: torch.from_numpy(np.stack([getattr(s, name) for s in samples]))
               for name in ("audio", "visual", "flow")}
    lengths = torch.tensor([
        next((i for i, row in enumerate(s.visual) if not np.any(row)), s.visual.shape[0])
        for s in samples
    ], dtype=torch.long)
    # A valid all-zero feature row is rare; use the longest non-zero prefix and keep at least one.
    lengths = lengths.clamp(min=1, max=tensors["visual"].shape[1])
    labels = None if any(s.label is None for s in samples) else torch.tensor([s.label for s in samples], dtype=torch.float32)
    return {**tensors, "lengths": lengths, "labels": labels, "video_ids": [s.video_id for s in samples]}

