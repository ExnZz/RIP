from __future__ import annotations

from typing import Dict

import torch
from torch import Tensor
import torch.nn.functional as F


def _valid_mask(lengths: Tensor, t: int, device=None) -> Tensor:
    return torch.arange(t, device=device or lengths.device)[None, :] < lengths[:, None]


def attention_relation_matrix(attention: Tensor, lengths: Tensor) -> Tensor:
    if attention.ndim != 4:
        raise ValueError("attention must have shape [B, heads, T, T]")
    rows = F.normalize(attention, p=2, dim=-1, eps=1e-8)
    relation = rows @ rows.transpose(-1, -2)
    valid = _valid_mask(lengths.to(attention.device), attention.shape[-1], attention.device)
    pair = valid[:, None, :, None] & valid[:, None, None, :]
    return relation.masked_fill(~pair, 0.0)


def focal_attention_loss(teacher: Tensor, student: Tensor, lengths: Tensor,
                         temperature: float = 1.0) -> Tensor:
    if teacher.shape != student.shape or teacher.ndim != 4:
        raise ValueError("teacher and student attention maps must match [B, heads, T, T]")
    rel = attention_relation_matrix(teacher, lengths)
    valid = _valid_mask(lengths.to(teacher.device), teacher.shape[-1], teacher.device)
    count = valid.sum(dim=1).clamp_min(1).to(teacher.dtype)
    denom = (count - 1).clamp_min(1).view(-1, 1)
    saliency = (rel.sum(dim=-1) - 1.0) / denom[:, :, None]
    saliency = saliency.masked_fill(~valid[:, None, :], 0.0)
    scores = torch.softmax(saliency / max(temperature, 1e-6), dim=-1)
    weights = 1.0 + scores.unsqueeze(-1)
    pair = valid[:, None, :, None] & valid[:, None, None, :]
    diff2 = (teacher - student).pow(2) * weights * pair
    return diff2.sum() / pair.sum().clamp_min(1).to(diff2.dtype)


def infonce_mi(x: Tensor, y: Tensor, lengths: Tensor, temperature: float = 0.5) -> Tensor:
    if x.ndim != 3 or y.ndim != 3 or x.shape[:2] != y.shape[:2]:
        raise ValueError("x and y must be [B,T,D] with matching B,T")
    valid = _valid_mask(lengths.to(x.device), x.shape[1], x.device).reshape(-1)
    x = F.normalize(x.reshape(-1, x.shape[-1])[valid], dim=-1, eps=1e-8)
    y = F.normalize(y.reshape(-1, y.shape[-1])[valid], dim=-1, eps=1e-8)
    if x.shape[0] < 2:
        return x.new_zeros(())
    logits = x @ y.transpose(0, 1) / max(temperature, 1e-6)
    labels = torch.arange(x.shape[0], device=x.device)
    mi = torch.log(torch.tensor(float(x.shape[0]), device=x.device)) - F.cross_entropy(logits, labels)
    return mi.clamp_min(0.0)


def modality_contributions(modality_features: Dict[str, Tensor], fusion_summary: Tensor,
                           lengths: Tensor, temperature: float = 0.5) -> Dict[str, Tensor]:
    names = [n for n in ("audio", "visual", "flow") if n in modality_features]
    mi = {n: infonce_mi(fusion_summary, modality_features[n], lengths, temperature) for n in names}
    out = {}
    for name in names:
        value = mi[name]
        for other in names:
            if other == name:
                continue
            pair = (modality_features[name] + modality_features[other]) * 0.5
            value = value + mi[name] + mi[other] - infonce_mi(fusion_summary, pair, lengths, temperature)
        out[name] = value.clamp_min(0.0).detach()
    if out:
        values = torch.stack(list(out.values()))
        values = 0.25 + 0.5 * (values - values.min()) / (values.max() - values.min() + 1e-8)
        out = dict(zip(names, values))
    return out


def rtp_loss(teacher_maps: Dict[str, Tensor], student_maps: Dict[str, Tensor],
             modality_features: Dict[str, Tensor], fusion_summary: Tensor,
             lengths: Tensor, temperature: float = 1.0,
             info_temperature: float = 0.5) -> Tensor:
    contributions = modality_contributions(modality_features, fusion_summary, lengths, info_temperature)
    terms = []
    for key, teacher in teacher_maps.items():
        student = student_maps.get(key)
        if teacher.ndim == 5:
            teacher = teacher.mean(dim=1)
        if student is not None and student.ndim == 5:
            student = student.mean(dim=1)
        if student is None or teacher.shape != student.shape:
            continue
        weight = contributions.get(key.split(".")[-1], teacher.new_tensor(1.0))
        terms.append(weight * focal_attention_loss(teacher.detach(), student, lengths, temperature))
    if not terms:
        return fusion_summary.new_zeros(())
    return torch.stack(terms).mean()

