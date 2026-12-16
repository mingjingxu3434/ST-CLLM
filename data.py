from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd


@dataclass
class DatasetBundle:
    x: np.ndarray              # [T, N, F]
    efficiency: np.ndarray     # [T, N]
    intervention: np.ndarray   # [T, N]
    market_names: list[str]
    feature_names: list[str]


def _partition_impute(a: np.ndarray) -> np.ndarray:
    """Forward fill <=2 then linear interpolation inside one split only."""
    t, n, f = a.shape
    out = a.copy()
    for i in range(n):
        for j in range(f):
            s = pd.Series(out[:, i, j])
            s = s.ffill(limit=2).interpolate(limit_direction="both")
            out[:, i, j] = s.to_numpy()
    return out


def chronological_preprocess(bundle: DatasetBundle, cfg: dict):
    tr = cfg["train_steps"]
    va = cfg["val_steps"]
    a, b = 0, tr
    c = tr + va
    x = bundle.x.copy()
    x[a:b] = _partition_impute(x[a:b])
    x[b:c] = _partition_impute(x[b:c])
    x[c:] = _partition_impute(x[c:])

    mu = np.nanmean(x[:tr], axis=0, keepdims=True)
    sd = np.nanstd(x[:tr], axis=0, keepdims=True)
    sd[sd < 1e-6] = 1.0
    x = (x - mu) / sd

    eff = bundle.efficiency.copy()
    e_mu = float(np.mean(eff[:tr]))
    e_sd = float(np.std(eff[:tr]) + 1e-8)
    eff = 100.0 * (eff - e_mu) / e_sd

    return DatasetBundle(x, eff, bundle.intervention.copy(), bundle.market_names, bundle.feature_names), {
        "x_mean": mu.squeeze(0), "x_std": sd.squeeze(0), "eff_mean": e_mu, "eff_std": e_sd
    }


def split_masks(cfg: dict):
    T = cfg["num_steps"]
    tr = cfg["train_steps"]
    va = cfg["val_steps"]
    H = cfg["purge_horizon"]
    idx = np.arange(T)
    return {
        "train": idx[:tr],
        "val": idx[tr:tr+va],
        "test": idx[tr+va:],
        "train_supervised": idx[:max(0, tr-H)],
        "val_threshold": idx[tr:max(tr, tr+va-H)],
    }


def make_synthetic_dataset(cfg: dict, seed: int = 0) -> DatasetBundle:
    """Causally structured surrogate with the same tensor dimensions as the paper.

    This is a runnable surrogate, not the paper's official CNASC/GFMD data.
    """
    rng = np.random.default_rng(seed)
    T, N, F = cfg["num_steps"], cfg["num_nodes"], cfg["num_features"]
    x = rng.normal(0, 0.45, size=(T, N, F)).astype(np.float32)
    # sparse directed market graph
    A = (rng.random((N, N)) < min(0.04, 5/max(N,1))).astype(np.float32)
    np.fill_diagonal(A, 0)
    A *= rng.uniform(0.15, 0.55, size=(N, N)).astype(np.float32)
    # explicit feature causal channels: weather->supply->price, policy->logistics->price, demand->price
    for t in range(2, T):
        parent = A.T @ x[t-1] / np.maximum(A.sum(0)[:, None], 1.0)
        x[t, :, 1] += 0.35*x[t-1, :, 4] + 0.15*parent[:, 4]          # w -> s
        x[t, :, 0] += -0.30*x[t-1, :, 1] + 0.30*x[t-1, :, 2]       # s,d -> p
        x[t, :, 3] += -0.28*x[t-1, :, 5] + 0.16*parent[:, 5]       # policy -> logistics
        x[t, :, 0] += 0.22*x[t-1, :, 3] + 0.12*parent[:, 3]        # logistics -> price
    # inject missingness close to paper levels
    miss_rate = 0.028 if cfg["name"].lower() == "cnasc" else 0.034
    miss = rng.random(x.shape) < miss_rate
    x[miss] = np.nan
    x0 = np.nan_to_num(x, nan=0.0)
    raw_cost = 0.55*x0[:, :, 3] + 0.28*x0[:, :, 0] - 0.15*x0[:, :, 1] + rng.normal(0,0.18,(T,N))
    # future-looking intervention surrogate
    score = raw_cost + 0.35*np.abs(x0[:, :, 4]) + 0.2*np.maximum(x0[:, :, 2], 0)
    q = 0.77 if cfg["name"].lower() == "cnasc" else 0.81
    threshold = np.quantile(score[:cfg["train_steps"]], q)
    y = (score > threshold).astype(np.int64)
    names = [f"Market_{i:03d}" for i in range(N)]
    return DatasetBundle(x, raw_cost.astype(np.float32), y, names, cfg["feature_names"])


def load_npz(path: str | Path, feature_names=None) -> DatasetBundle:
    d = np.load(path, allow_pickle=True)
    x = d["x"].astype(np.float32)
    eff = d["efficiency"].astype(np.float32)
    y = d["intervention"].astype(np.int64)
    names = d["market_names"].tolist() if "market_names" in d else [f"Market_{i}" for i in range(x.shape[1])]
    fn = d["feature_names"].tolist() if "feature_names" in d else (feature_names or [f"f{i}" for i in range(x.shape[2])])
    return DatasetBundle(x, eff, y, names, fn)


def save_npz(bundle: DatasetBundle, path: str | Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, x=bundle.x, efficiency=bundle.efficiency,
                        intervention=bundle.intervention,
                        market_names=np.array(bundle.market_names, dtype=object),
                        feature_names=np.array(bundle.feature_names, dtype=object))
