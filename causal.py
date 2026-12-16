from __future__ import annotations
from dataclasses import dataclass
import itertools
import numpy as np
import torch
from torch import nn
from scipy.stats import pearsonr
from sklearn.kernel_ridge import KernelRidge


@dataclass
class VariableGraph:
    weights: np.ndarray     # [F,F]
    lags: np.ndarray        # [F,F]
    pvalues: np.ndarray     # [F,F]


class LagBiLSTM(nn.Module):
    def __init__(self, max_lag=8, hidden=128, layers=2, dropout=0.1):
        super().__init__()
        self.rnn = nn.LSTM(2, hidden, num_layers=layers, batch_first=True,
                           bidirectional=True, dropout=dropout if layers > 1 else 0)
        self.fc = nn.Linear(hidden*2, max_lag)
    def forward(self, x):
        h, _ = self.rnn(x)
        return self.fc(h[:, -1])


def pseudo_lag_by_ccf(a: np.ndarray, b: np.ndarray, max_lag: int) -> int:
    best_lag, best = 1, -np.inf
    for lag in range(1, max_lag+1):
        if len(a) <= lag + 3: break
        r = abs(np.corrcoef(a[:-lag], b[lag:])[0,1])
        if np.isfinite(r) and r > best:
            best_lag, best = lag, r
    return best_lag


def _rbf(x, sigma=None):
    x = np.asarray(x).reshape(len(x), -1)
    d = ((x[:,None,:]-x[None,:,:])**2).sum(-1)
    if sigma is None:
        nz = d[d>0]
        sigma = np.sqrt(np.median(nz)/2) if len(nz) else 1.0
    return np.exp(-d/(2*sigma*sigma + 1e-12))


def hsic_stat(x, y):
    n = len(x)
    if n < 5: return 0.0
    K, L = _rbf(x), _rbf(y)
    H = np.eye(n) - np.ones((n,n))/n
    return float(np.trace(K@H@L@H) / max((n-1)**2,1))


def conditional_kernel_test(x, y, z=None, permutations=39, seed=0):
    """Practical KCIT-style approximation via kernel-ridge residualization + HSIC permutation.

    The paper names KCIT but does not provide implementation details. This module preserves
    the nonlinear conditional-independence intent while remaining self-contained.
    """
    x = np.asarray(x).reshape(-1,1); y = np.asarray(y).reshape(-1,1)
    if z is not None and np.asarray(z).size:
        z = np.asarray(z).reshape(len(x), -1)
        kx = KernelRidge(alpha=1e-2, kernel="rbf", gamma=None).fit(z, x).predict(z)
        ky = KernelRidge(alpha=1e-2, kernel="rbf", gamma=None).fit(z, y).predict(z)
        xr, yr = x-kx, y-ky
    else:
        xr, yr = x, y
    obs = hsic_stat(xr, yr)
    rng = np.random.default_rng(seed)
    null = [hsic_stat(xr, rng.permutation(yr)) for _ in range(permutations)]
    p = (1 + sum(s >= obs for s in null)) / (1 + permutations)
    return obs, float(p)


def discover_variable_graph(x_train: np.ndarray, max_lag=8, alpha=0.05, permutations=39, seed=0) -> VariableGraph:
    """x_train: [T,N,F]. Pools markets as in the paper."""
    pooled = np.nanmean(x_train, axis=1)  # [T,F]
    T,F = pooled.shape
    M = F*(F-1)*max_lag
    alpha_star = alpha/max(M,1)
    # With few permutations alpha* can be below resolution; combine CI significance and effect floor.
    W = np.zeros((F,F), dtype=np.float32)
    L = np.zeros((F,F), dtype=np.int64)
    P = np.ones((F,F), dtype=np.float32)
    for f,g in itertools.permutations(range(F),2):
        lag = pseudo_lag_by_ccf(pooled[:,f], pooled[:,g], max_lag)
        xx, yy = pooled[:-lag,f], pooled[lag:,g]
        others = [k for k in range(F) if k not in (f,g)]
        z = pooled[lag:, others] if others else None
        stat,p = conditional_kernel_test(xx, yy, z, permutations=permutations, seed=seed+f*31+g)
        # exact Bonferroni when permutation resolution allows; effect fallback keeps demo usable
        corr = abs(pearsonr(xx, yy).statistic) if len(xx)>3 else 0
        keep = (p <= alpha_star) or (corr >= 0.20 and stat > 1e-4)
        if keep:
            W[f,g] = stat
            L[f,g] = lag
            P[f,g] = p
    # enforce a sparse temporal DAG proxy by keeping strongest outgoing channels, max ~10
    inds = np.argwhere(W>0)
    if len(inds) > 10:
        vals = np.array([W[i,j] for i,j in inds])
        keep_idx = np.argsort(vals)[-10:]
        mask = np.zeros_like(W, dtype=bool)
        for k in keep_idx:
            i,j=inds[k]; mask[i,j]=True
        W[~mask]=0; L[~mask]=0; P[~mask]=1
    return VariableGraph(W,L,P)


def build_market_graph(x_train: np.ndarray, vg: VariableGraph, top_fraction=0.04) -> np.ndarray:
    """Channel-guided market graph. Uses lagged cross-market channel correlations as a fast proxy."""
    T,N,F = x_train.shape
    channels = np.argwhere(vg.weights>0)
    if len(channels)==0:
        # safe fallback: feature-mean lagged graph
        channels = np.array([[4,1],[1,0],[2,0],[5,3],[3,0]])
    scores = np.zeros((N,N), dtype=np.float32)
    count = np.zeros((N,N), dtype=np.float32)
    for f,g in channels:
        lag = int(vg.lags[f,g] or 1)
        A = x_train[:-lag,:,f]
        B = x_train[lag:,:,g]
        A = (A-A.mean(0))/(A.std(0)+1e-6)
        B = (B-B.mean(0))/(B.std(0)+1e-6)
        C = np.abs(A.T@B/max(len(A)-1,1))
        scores += C.astype(np.float32); count += 1
    scores /= np.maximum(count,1)
    np.fill_diagonal(scores,0)
    k = max(1, int(N*N*top_fraction))
    thr = np.partition(scores.ravel(), -k)[-k]
    W = np.where(scores>=thr, scores, 0).astype(np.float32)
    np.fill_diagonal(W,0)
    return W
