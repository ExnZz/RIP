from __future__ import annotations

import numpy as np
from sklearn.metrics import auc, precision_recall_curve


def frame_average_precision(predictions, ground_truth, frames_per_snippet: int = 16) -> float:
    pred = np.asarray(predictions, dtype=np.float64).reshape(-1)
    gt = np.asarray(ground_truth, dtype=np.float64).reshape(-1)
    expanded = np.repeat(pred, frames_per_snippet)
    if expanded.shape[0] != gt.shape[0]:
        raise ValueError(f"prediction/ground-truth lengths differ: {expanded.shape[0]} vs {gt.shape[0]}")
    precision, recall, _ = precision_recall_curve(gt, expanded)
    return float(auc(recall, precision))

