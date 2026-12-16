from __future__ import annotations
import numpy as np
from .metrics import regression_metrics, classification_metrics


def best_threshold(scores, labels):
    scores=np.asarray(scores).ravel(); labels=np.asarray(labels).ravel()
    candidates=np.quantile(scores,np.linspace(0.05,0.95,91))
    best=(0.0, float(candidates[0]))
    for th in candidates:
        f=classification_metrics(labels,(scores>=th).astype(int))["f1"]
        if f>best[0]: best=(f,float(th))
    return best[1]


def evaluate_node_predictions(bundle, node_preds, times, threshold=None, threshold_times=None, threshold_preds=None):
    y_true=bundle.efficiency[times]
    reg=regression_metrics(y_true,node_preds)
    if threshold is None:
        assert threshold_times is not None and threshold_preds is not None
        threshold=best_threshold(threshold_preds,bundle.intervention[threshold_times])
    cls=classification_metrics(bundle.intervention[times],(node_preds>=threshold).astype(int))
    return {**reg,**cls,"threshold":float(threshold)}
