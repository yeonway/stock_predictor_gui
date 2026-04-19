# utils.py
from __future__ import annotations
import numpy as np

def train_test_split_time_series(n: int, test_ratio: float = 0.2):
    split = int(n * (1 - test_ratio))
    train_idx = np.arange(0, split)
    test_idx = np.arange(split, n)
    return train_idx, test_idx

def mae(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    return float(np.mean(np.abs(y_true[m] - y_pred[m])))

def rmse(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    return float(np.sqrt(np.mean((y_true[m] - y_pred[m]) ** 2)))
