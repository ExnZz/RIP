from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
from torch import Tensor, nn

from ..config import ModelConfig
from ..types import ModelOutput
from .attention import (InspectableMultiHeadAttention, MultilayerTransformer,
                        PositionwiseFeedForward, SelfAttentionBlock,
                        TransformerLayer)


class MultiScaleBottleneckTransformer(nn.Module):
    def __init__(self, hid_dim: int, n_head: int, dropout: float,
                 n_bottleneck: int = 8, bottleneck_std: float = 0.15):
        super().__init__()
        if n_bottleneck < 1 or n_bottleneck & (n_bottleneck - 1):
            raise ValueError("n_bottleneck must be a positive power of two")
        self.n_layers = int(math.log2(n_bottleneck)) + 1
        self.sma = nn.ModuleList([
            TransformerLayer(hid_dim, InspectableMultiHeadAttention(n_head, hid_dim, dropout),
                             PositionwiseFeedForward(hid_dim, hid_dim, dropout), dropout)
            for _ in range(self.n_layers)
        ])
        self.decoder = TransformerLayer(
            hid_dim, InspectableMultiHeadAttention(n_head, hid_dim, dropout),
            PositionwiseFeedForward(hid_dim, hid_dim, dropout), dropout)
        self.bottleneck_list = nn.ParameterList([
            nn.Parameter(torch.empty(1, n_bottleneck // (2 ** i), hid_dim))
            for i in range(self.n_layers)
        ])
        for parameter in self.bottleneck_list:
            nn.init.normal_(parameter, std=bottleneck_std)

    def forward(self, source: Tensor, target: Tensor) -> Tuple[Tensor, Tensor]:
        batch, tokens = source.shape[:2]
        bottleneck = self.bottleneck_list[0].expand(batch, -1, -1)
        source_in, target_in = source, target
        source_bottleneck = bottleneck
        for i, layer in enumerate(self.sma):
            source_cat = layer(torch.cat([source_in, source_bottleneck], dim=1),
                               torch.cat([source_in, source_bottleneck], dim=1),
                               torch.cat([source_in, source_bottleneck], dim=1))
            source_in, source_bottleneck = source_cat[:, :tokens], source_cat[:, tokens:]
            if i < self.n_layers - 1:
                next_b = self.bottleneck_list[i + 1].expand(batch, -1, -1)
                source_bottleneck = self.decoder(next_b, source_bottleneck, source_bottleneck)
            target_cat = layer(torch.cat([target_in, source_bottleneck], dim=1),
                               torch.cat([target_in, source_bottleneck], dim=1),
                               torch.cat([target_in, source_bottleneck], dim=1))
            target_in = target_cat[:, :tokens]
        return target_in, source_bottleneck


class _MIL(nn.Module):
    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.regressor = nn.Sequential(
            nn.Linear(dim, 512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 32), nn.Dropout(dropout),
            nn.Linear(32, 1), nn.Sigmoid(),
        )

    def forward(self, x: Tensor, lengths: Tensor | None) -> tuple[Tensor, Tensor]:
        snippet = self.regressor(x).squeeze(-1)
        if lengths is None:
            return snippet.mean(dim=1), snippet
        video = []
        for row, length in zip(snippet, lengths.tolist()):
            length = max(1, min(int(length), row.shape[0]))
            k = max(1, min(length, math.ceil(length / 16)))
            video.append(row[:length].topk(k).values.mean())
        return torch.stack(video), snippet


class RIPMSBT(nn.Module):
    """MSBT backbone with structured auxiliary outputs for RIP training."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        h = cfg.hidden_dim
        self.fc_v = nn.Linear(cfg.visual_dim, h)
        self.fc_a = nn.Linear(cfg.audio_dim, h)
        self.fc_f = nn.Linear(cfg.flow_dim, h)
        single_layer = TransformerLayer(
            h, InspectableMultiHeadAttention(cfg.n_heads, h, cfg.dropout),
            PositionwiseFeedForward(h, cfg.ffn_dim, cfg.dropout), cfg.dropout)
        bottle_layer = TransformerLayer(
            h, InspectableMultiHeadAttention(cfg.n_heads, h, cfg.dropout),
            PositionwiseFeedForward(h, cfg.ffn_dim, cfg.dropout), cfg.dropout)
        self.msa = SelfAttentionBlock(single_layer)
        self.bottle_msa = SelfAttentionBlock(bottle_layer)
        self.MST = MultiScaleBottleneckTransformer(
            h, cfg.n_heads, cfg.dropout, cfg.n_bottleneck, cfg.bottleneck_std)
        d_mmt = h * 6
        self.mm_transformer = MultilayerTransformer(
            TransformerLayer(d_mmt, InspectableMultiHeadAttention(cfg.n_heads, d_mmt, cfg.dropout),
                             PositionwiseFeedForward(d_mmt, d_mmt, cfg.dropout), cfg.dropout),
            cfg.n_transformer_layers)
        self.MIL = _MIL(d_mmt, cfg.mil_dropout)
        self.regressor = nn.Sequential(
            nn.Linear(h, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 32), nn.Dropout(0.3),
            nn.Linear(32, 1), nn.Sigmoid())

    @staticmethod
    def _mask(x: Tensor, availability: Tensor | None, index: int) -> Tensor:
        if availability is None:
            return x
        return x * availability[:, index].view(-1, 1, 1).to(dtype=x.dtype)

    def forward(self, audio: Tensor, visual: Tensor, flow: Tensor,
                lengths: Tensor | None, availability_mask: Tensor | None = None,
                return_aux: bool = True) -> ModelOutput:
        audio = self._mask(self.fc_a(audio), availability_mask, 0)
        visual = self._mask(self.fc_v(visual), availability_mask, 1)
        flow = self._mask(self.fc_f(flow), availability_mask, 2)
        maps: Dict[str, Tensor] = {}
        features = {}
        for name, value in (("audio", audio), ("visual", visual), ("flow", flow)):
            out = self.msa(value)
            features[name] = out
            attn = self.msa.layer.self_attn.attn
            if attn is not None:
                maps[f"single.{name}"] = attn.unsqueeze(1)
        pairs = {}
        bottlenecks = []
        for name, left, right in (
            ("av", audio, visual), ("va", visual, audio), ("af", audio, flow),
            ("fa", flow, audio), ("vf", visual, flow), ("fv", flow, visual)):
            fused, bottleneck = self.MST(left, right)
            pairs[name] = fused
            bottlenecks.append(bottleneck)
        bottle_cat = self.bottle_msa(torch.cat(bottlenecks, dim=1))
        attn = self.bottle_msa.layer.self_attn.attn
        if attn is not None:
            maps["fusion.bottleneck"] = attn.unsqueeze(1)
        weights = self.regressor(bottle_cat).squeeze(-1).unsqueeze(-1)
        ordered = [pairs[k] for k in ("av", "va", "af", "fa", "vf", "fv")]
        weighted = [x * weights[:, i:i + 1] for i, x in enumerate(ordered)]
        fusion = self.mm_transformer(torch.cat(weighted, dim=-1))
        fusion_summary = fusion.view(fusion.shape[0], fusion.shape[1], 6, -1).mean(dim=2)
        video_logits, snippet_logits = self.MIL(fusion, lengths)
        return ModelOutput(video_logits, snippet_logits, features, pairs, fusion,
                           maps, fusion_summary, availability_mask)

