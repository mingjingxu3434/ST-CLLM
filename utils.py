from __future__ import annotations
import json, random
from pathlib import Path
import numpy as np
import torch
import yaml


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_json(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def spectral_radius(a: np.ndarray) -> float:
    vals = np.linalg.eigvals(a)
    return float(np.max(np.abs(vals))) if vals.size else 0.0


def renormalize_spectral_radius(a: np.ndarray, target: float | None = None) -> np.ndarray:
    r = spectral_radius(a)
    if r <= 1e-12:
        return a.copy()
    if target is None:
        target = min(r, 1.0)
    return a * (target / r)
