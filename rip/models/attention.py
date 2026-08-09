from __future__ import annotations

import copy
import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def clones(module: nn.Module, count: int) -> nn.ModuleList:
    return nn.ModuleList([copy.deepcopy(module) for _ in range(count)])


class InspectableMultiHeadAttention(nn.Module):
    """Parameter-compatible replacement for the parent MSBT attention layer."""

    def __init__(self, h: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        if d_model % h:
            raise ValueError("d_model must be divisible by h")
        self.h = h
        self.d_k = d_model // h
        self.linears = clones(nn.Linear(d_model, d_model), 4)
        self.attn: Tensor | None = None
        self.dropout = nn.Dropout(dropout)

    def forward(self, query: Tensor, key: Tensor, value: Tensor):
        b = query.shape[0]
        q, k, v = [layer(x).view(b, -1, self.h, self.d_k).transpose(1, 2)
                   for layer, x in zip(self.linears[:3], (query, key, value))]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        attn = F.softmax(scores, dim=-1)
        self.attn = attn
        x = torch.matmul(self.dropout(attn), v)
        x = x.transpose(1, 2).contiguous().view(b, -1, self.h * self.d_k)
        return self.linears[3](x), attn


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.w_2(self.dropout(F.relu(self.w_1(x))))


class TransformerLayer(nn.Module):
    def __init__(self, size: int, self_attn: InspectableMultiHeadAttention,
                 feed_forward: PositionwiseFeedForward, dropout: float):
        super().__init__()
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 2)
        self.size = size
        self.norm = nn.LayerNorm(size)

    def forward(self, q: Tensor, k: Tensor, v: Tensor):
        q, k, v = self.norm(q), self.norm(k), self.norm(v)
        q = self.sublayer[0](q, lambda value: self.self_attn(value, k, v)[0])
        return self.sublayer[1](q, self.feed_forward)


class SublayerConnection(nn.Module):
    def __init__(self, size: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, sublayer):
        return self.norm(x + self.dropout(sublayer(x)))


class SelfAttentionBlock(nn.Module):
    def __init__(self, layer: TransformerLayer):
        super().__init__()
        self.layer = layer

    def forward(self, x: Tensor) -> Tensor:
        return self.layer(x, x, x)


class MultilayerTransformer(nn.Module):
    def __init__(self, layer: TransformerLayer, n_layers: int):
        super().__init__()
        self.layer = clones(layer, n_layers)
        self.n_layers = n_layers

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layer:
            x = layer(x, x, x)
        return x

