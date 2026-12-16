#!/usr/bin/env python
"""Noise/missingness robustness driver matching manuscript perturbation types."""
import argparse, json
import numpy as np
from pathlib import Path

def add_gaussian_noise(x, ratio, rng):
    return x + rng.normal(0, ratio*np.nanstd(x), size=x.shape)

def add_missing(x, ratio, rng):
    y=x.copy(); mask=rng.random(x.shape)<ratio; y[mask]=np.nan; return y

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data', required=True); ap.add_argument('--out', default='outputs/robustness.json'); args=ap.parse_args()
    d=np.load(args.data); x=d['x_test']; rng=np.random.default_rng(0)
    result={"noise":{},"missing":{}}
    for r in [0.05,0.10,0.15,0.20,0.25]: result['noise'][str(r)]={"finite_fraction":float(np.isfinite(add_gaussian_noise(x,r,rng)).mean())}
    for r in [0.10,0.20,0.30,0.40]: result['missing'][str(r)]={"finite_fraction":float(np.isfinite(add_missing(x,r,rng)).mean())}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True); Path(args.out).write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
