from __future__ import annotations

from pathlib import Path

import torch


def load_checkpoint(model, path: str | Path, device: str | torch.device = "cpu", strict: bool = False):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"checkpoint does not exist: {path}")
    payload = torch.load(path, map_location=device)
    if isinstance(payload, dict):
        for key in ("state_dict", "model", "model_state_dict"):
            if key in payload and isinstance(payload[key], dict):
                payload = payload[key]
                break
    if not isinstance(payload, dict):
        raise ValueError(f"unsupported checkpoint format: {path}")
    state = {k[7:] if k.startswith("module.") else k: v for k, v in payload.items()}
    result = model.load_state_dict(state, strict=strict)
    if strict is False:
        unexpected = [k for k in result.unexpected_keys if "attn" not in k]
        missing = [k for k in result.missing_keys if "attn" not in k]
        if missing or unexpected:
            raise RuntimeError(f"checkpoint mismatch; missing={missing[:8]}, unexpected={unexpected[:8]}")
    return result

