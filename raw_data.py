"""Raw-data adapters.

The paper assembles CNASC/GFMD from multiple public portals. Those exact merged
matrices are not contained in the manuscript, so this module defines a stable
schema and adapters for user-downloaded CSV/Parquet files.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np

FEATURES = ["price", "supply", "demand", "logistics", "weather", "policy"]


def load_long_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported file: {path}")


def validate_long_schema(df: pd.DataFrame):
    needed = {"time", "node", *FEATURES, "logistics_cost"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")


def long_to_tensor(df: pd.DataFrame):
    validate_long_schema(df)
    df = df.copy()
    df["time"] = pd.to_datetime(df["time"])
    times = np.array(sorted(df["time"].unique()))
    nodes = np.array(sorted(df["node"].unique()))
    ti = {v:i for i,v in enumerate(times)}
    ni = {v:i for i,v in enumerate(nodes)}
    X = np.full((len(times), len(nodes), len(FEATURES)), np.nan, dtype=np.float32)
    C = np.full((len(times), len(nodes)), np.nan, dtype=np.float32)
    Y = None
    if "intervention_label" in df.columns:
        Y = np.full((len(times), len(nodes)), np.nan, dtype=np.float32)
    for r in df.itertuples(index=False):
        t = ti[getattr(r, "time")]
        n = ni[getattr(r, "node")]
        X[t,n] = [getattr(r, f) for f in FEATURES]
        C[t,n] = getattr(r, "logistics_cost")
        if Y is not None:
            Y[t,n] = getattr(r, "intervention_label")
    return {"X":X, "cost":C, "labels":Y, "times":times, "nodes":nodes}


def save_npz(bundle, path):
    kwargs = {k:v for k,v in bundle.items() if v is not None}
    np.savez_compressed(path, **kwargs)
