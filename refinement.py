from __future__ import annotations
import numpy as np
from .utils import spectral_radius


def refine_market_graph(adj: np.ndarray, priority_nodes, beta=1.05):
    out=adj.copy(); r0=spectral_radius(out)
    for i in priority_nodes:
        out[i,:]*=beta; out[:,i]*=beta
    r1=spectral_radius(out)
    if r1>1e-12 and r0>1e-12: out*=r0/r1
    return out
