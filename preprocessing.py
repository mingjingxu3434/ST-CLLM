"""Dataset preprocessing for ST-CLLM reproduction.

Implements the paper's partition-local missing-value imputation, train-only
per-node z-score normalization, efficiency target standardization, and
forward-label boundary purging.
"""
from __future__ import annotations
import numpy as np


def forward_fill_limited(x: np.ndarray, limit: int = 2) -> np.ndarray:
    y = x.copy().astype(float)
    T, N, F = y.shape
    for n in range(N):
        for f in range(F):
            run = 0
            for t in range(1, T):
                if np.isnan(y[t, n, f]):
                    run += 1
                    if run <= limit and not np.isnan(y[t-1, n, f]):
                        y[t, n, f] = y[t-1, n, f]
                else:
                    run = 0
    return y


def linear_interpolate_partition(x: np.ndarray) -> np.ndarray:
    y = x.copy().astype(float)
    T, N, F = y.shape
    idx = np.arange(T)
    for n in range(N):
        for f in range(F):
            v = y[:, n, f]
            good = np.isfinite(v)
            if good.sum() == 0:
                y[:, n, f] = 0.0
            elif good.sum() == 1:
                y[:, n, f] = v[good][0]
            else:
                y[:, n, f] = np.interp(idx, idx[good], v[good])
    return y


def impute_partition(x: np.ndarray, ffill_limit: int = 2) -> np.ndarray:
    return linear_interpolate_partition(forward_fill_limited(x, ffill_limit))


def fit_node_zscore(train_x: np.ndarray, eps: float = 1e-8):
    mu = np.nanmean(train_x, axis=0, keepdims=True)
    sd = np.nanstd(train_x, axis=0, keepdims=True)
    sd = np.where(sd < eps, 1.0, sd)
    return mu, sd


def transform_node_zscore(x: np.ndarray, mu: np.ndarray, sd: np.ndarray):
    return (x - mu) / sd


def fit_target_standardizer(train_cost: np.ndarray, eps: float = 1e-8):
    mu = float(np.nanmean(train_cost))
    sd = float(np.nanstd(train_cost))
    return mu, sd if sd >= eps else 1.0


def efficiency_target(cost: np.ndarray, mu: float, sd: float):
    return 100.0 * (cost - mu) / sd


def chronological_slices(T: int, train_steps: int, val_steps: int, test_steps: int):
    assert train_steps + val_steps + test_steps <= T
    tr = slice(0, train_steps)
    va = slice(train_steps, train_steps + val_steps)
    te = slice(train_steps + val_steps, train_steps + val_steps + test_steps)
    return tr, va, te


def supervised_masks(train_steps: int, val_steps: int, test_steps: int, horizon: int = 4):
    """Masks reproducing the paper's H-step boundary-purging protocol."""
    train = np.ones(train_steps, dtype=bool)
    val = np.ones(val_steps, dtype=bool)
    test = np.ones(test_steps, dtype=bool)
    if horizon > 0:
        train[max(0, train_steps-horizon):] = False
        val[max(0, val_steps-horizon):] = False
    return train, val, test


def preprocess_splits(x, cost, train_steps, val_steps, test_steps, horizon=4):
    tr, va, te = chronological_slices(len(x), train_steps, val_steps, test_steps)
    parts = [impute_partition(x[s]) for s in (tr, va, te)]
    mu, sd = fit_node_zscore(parts[0])
    parts = [transform_node_zscore(p, mu, sd) for p in parts]
    c_mu, c_sd = fit_target_standardizer(cost[tr])
    targets = [efficiency_target(cost[s], c_mu, c_sd) for s in (tr, va, te)]
    masks = supervised_masks(train_steps, val_steps, test_steps, horizon)
    return {
        "x_train": parts[0], "x_val": parts[1], "x_test": parts[2],
        "e_train": targets[0], "e_val": targets[1], "e_test": targets[2],
        "train_label_mask": masks[0], "val_label_mask": masks[1], "test_label_mask": masks[2],
        "x_mu": mu, "x_sd": sd, "cost_mu": c_mu, "cost_sd": c_sd,
    }
