#!/usr/bin/env python
from pathlib import Path
import argparse, json
import numpy as np
from src.raw_data import load_long_table, long_to_tensor, save_npz
from src.preprocessing import preprocess_splits

SPECS = {
    "cnasc": dict(train_steps=72, val_steps=15, test_steps=9, horizon=4),
    "gfmd": dict(train_steps=374, val_steps=100, test_steps=150, horizon=4),
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=SPECS, required=True)
    ap.add_argument("--input", required=True, help="Long-format CSV/Parquet")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    raw = long_to_tensor(load_long_table(args.input))
    spec = SPECS[args.dataset]
    proc = preprocess_splits(raw["X"], raw["cost"], **spec)
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **proc,
                        labels=raw["labels"] if raw["labels"] is not None else np.array([]),
                        nodes=raw["nodes"], times=raw["times"])
    print(json.dumps({"saved": str(out), "shape": raw["X"].shape, **spec}, indent=2, default=str))
if __name__ == "__main__": main()
