from __future__ import annotations

import torch
from torch import Tensor, nn

from .hcc import fipc_loss, imcc_loss
from .rtp import rtp_loss
from .synergy import LossVarianceQueue, synergy_weights


def compute_rip_objective(teacher_out, student_out, labels: Tensor, lengths: Tensor,
                          availability_mask: Tensor, criterion: nn.Module | None = None,
                          rtp_queue: LossVarianceQueue | None = None,
                          hcc_queue: LossVarianceQueue | None = None,
                          temperature: float = 1.0, info_temperature: float = 0.5,
                          eps: float = 1e-8, disable_modulation: bool = False):
    criterion = criterion or nn.BCELoss()
    task = criterion(student_out.video_logits, labels)
    rtp = rtp_loss(teacher_out.attention_maps, student_out.attention_maps,
                   student_out.modality_features, student_out.fusion_summary,
                   lengths, temperature, info_temperature)
    imcc = imcc_loss(student_out.modality_features, availability_mask, lengths)
    fipc = fipc_loss(student_out.modality_features, student_out.fusion_summary,
                     availability_mask, lengths)
    hcc = imcc + fipc
    if rtp_queue is not None:
        rtp_queue.append(rtp.detach().item())
    if hcc_queue is not None:
        hcc_queue.append(hcc.detach().item())
    lr, lh = (1.0, 1.0) if disable_modulation or rtp_queue is None or hcc_queue is None else synergy_weights(rtp_queue, hcc_queue, eps)
    total = task + lr * rtp + lh * hcc
    return {"total": total, "task": task, "rtp": rtp, "imcc": imcc,
            "fipc": fipc, "hcc": hcc, "lambda_rtp": lr, "lambda_hcc": lh}

