"""Compact baseline wrappers used by the reproduction pipeline."""
from __future__ import annotations
import numpy as np

class PersistenceBaseline:
    def fit(self, X, y): return self
    def predict(self, X):
        # node/time regression fallback: last feature mean -> scalar target proxy
        return np.mean(X[..., 0], axis=-1)

class MeanBaseline:
    def fit(self, X, y): self.mean=float(np.mean(y)); return self
    def predict(self, X): return np.full(X.shape[0], self.mean)
