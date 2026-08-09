from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .checkpoint import load_checkpoint
from .config import load_config
from .data import XDDataset, evaluation_masks, xd_collate
from .metrics import frame_average_precision
from .models import RIPMSBT
from .train import resolve_device


@torch.no_grad()
def predict(loader, model, device, mask):
    model.eval(); values = []
    offset = 0
    for batch in loader:
        n = batch["audio"].shape[0]
        current = mask[offset:offset + n].to(device)
        out = model(batch["audio"].to(device).float(), batch["visual"].to(device).float(),
                    batch["flow"].to(device).float(), batch["lengths"].to(device), current)
        for row, length in zip(out.snippet_logits.cpu(), batch["lengths"]):
            values.extend(row[:int(length)].tolist())
        offset += n
    return np.asarray(values)


def run(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/xd_msbt.yaml")
    parser.add_argument("--student-ckpt", required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--missing-rates", nargs="+", type=float, default=[0.99, 0.75, 0.5, 0.25])
    parser.add_argument("--output", default="evaluation.json")
    ns = parser.parse_args(args)
    cfg = load_config(ns.config)
    if ns.device: cfg.train.device = ns.device
    device = resolve_device(cfg.train.device)
    ds = XDDataset(cfg.data, "test", training=False)
    loader = DataLoader(ds, cfg.train.batch_size, shuffle=False, collate_fn=xd_collate)
    model = RIPMSBT(cfg.model).to(device)
    load_checkpoint(model, ns.student_ckpt, device, strict=False)
    gt = np.load(cfg.data.gt)
    results = {}
    for rate in ns.missing_rates:
        for mode in ("full", "unimodal", "bimodal"):
            mask = evaluation_masks(len(ds), 3, rate, mode, seed=cfg.train.seed)
            pred = predict(loader, model, device, mask)
            results[f"{mode}@{rate:g}"] = frame_average_precision(pred, gt, cfg.data.frames_per_snippet)
    Path(ns.output).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    run()

