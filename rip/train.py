from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from .checkpoint import load_checkpoint
from .config import load_config
from .data import XDDataset, sample_missing_mask, xd_collate
from .losses.objective import compute_rip_objective
from .losses.synergy import LossVarianceQueue
from .models import RIPMSBT


def seed_everything(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    return torch.device("cuda" if name == "auto" and torch.cuda.is_available() else ("cpu" if name == "auto" else name))


def train_one_epoch(loader, teacher, student, optimizer, cfg, device, logger):
    teacher.eval(); student.train()
    rtp_q, hcc_q = LossVarianceQueue(cfg.loss.queue_length), LossVarianceQueue(cfg.loss.queue_length)
    total = 0.0
    for batch in loader:
        audio, visual, flow = [batch[k].to(device).float() for k in ("audio", "visual", "flow")]
        lengths = batch["lengths"].to(device)
        labels = batch["labels"].to(device).float()
        mask = sample_missing_mask(audio.shape[0], 3, cfg.loss.missing_prob,
                                   generator=torch.Generator(device="cpu")).to(device)
        with torch.no_grad():
            teacher_out = teacher(audio, visual, flow, lengths,
                                  torch.ones_like(mask), return_aux=True)
        student_out = student(audio, visual, flow, lengths, mask, return_aux=True)
        losses = compute_rip_objective(
            teacher_out, student_out, labels, lengths, mask,
            rtp_queue=rtp_q, hcc_queue=hcc_q,
            temperature=cfg.loss.temperature,
            info_temperature=cfg.loss.info_temperature,
            eps=cfg.loss.eps, disable_modulation=cfg.loss.disable_modulation)
        optimizer.zero_grad(set_to_none=True)
        losses["total"].backward()
        optimizer.step()
        total += float(losses["total"].detach())
        logger.append({k: float(v) if not isinstance(v, float) else v for k, v in losses.items()})
    return total / max(len(loader), 1)


def run(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/xd_msbt.yaml")
    parser.add_argument("--teacher-ckpt", default="../ckpt/MSBT_best_84.32.pkl")
    parser.add_argument("--device", default=None)
    ns = parser.parse_args(args)
    cfg = load_config(ns.config)
    if ns.device: cfg.train.device = ns.device
    seed_everything(cfg.train.seed)
    device = resolve_device(cfg.train.device)
    train_data = XDDataset(cfg.data, "train")
    loader = DataLoader(train_data, cfg.train.batch_size, shuffle=True,
                        num_workers=cfg.train.workers, collate_fn=xd_collate)
    teacher, student = RIPMSBT(cfg.model).to(device), RIPMSBT(cfg.model).to(device)
    load_checkpoint(teacher, ns.teacher_ckpt, device, strict=False)
    teacher.requires_grad_(False)
    optimizer = optim.SGD(student.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    output = Path(cfg.train.output_dir); output.mkdir(parents=True, exist_ok=True)
    log_dir = Path(cfg.train.log_dir); log_dir.mkdir(parents=True, exist_ok=True)
    records = []
    best = float("-inf")
    criterion = nn.BCELoss()
    for epoch in range(cfg.train.epochs):
        mean_loss = train_one_epoch(loader, teacher, student, optimizer, cfg, device, records)
        if mean_loss < best or best == float("-inf"):
            best = mean_loss
            torch.save(student.state_dict(), output / "rip_best.pt")
        print(f"epoch={epoch + 1}/{cfg.train.epochs} loss={mean_loss:.6f}")
    with (log_dir / "train.json").open("w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    return student


if __name__ == "__main__":
    run()

