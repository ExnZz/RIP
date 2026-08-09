from __future__ import annotations

from collections import deque

import numpy as np


class LossVarianceQueue:
    def __init__(self, max_length: int = 50):
        if max_length < 2:
            raise ValueError("max_length must be at least 2")
        self.values = deque(maxlen=max_length)

    def append(self, value: float) -> None:
        self.values.append(float(value))

    def variance(self) -> float:
        return float(np.var(list(self.values), ddof=1)) if len(self.values) >= 2 else 0.0

    def __len__(self):
        return len(self.values)


def synergy_weights(rtp_queue: LossVarianceQueue, hcc_queue: LossVarianceQueue,
                    eps: float = 1e-8) -> tuple[float, float]:
    vr, vh = rtp_queue.variance(), hcc_queue.variance()
    denom = vr + vh + eps
    return 1.0 + vh / denom, 1.0 + vr / denom

