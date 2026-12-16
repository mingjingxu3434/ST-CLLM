from __future__ import annotations
import argparse,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.utils import load_config,set_seed,save_json
from src.data import make_synthetic_dataset,chronological_preprocess,split_masks
from src.causal import discover_variable_graph,build_market_graph
from src.train import train_stcgnn,predict_stcgnn
from src.metrics import regression_metrics,classification_metrics
from src.evaluate import best_threshold

PAPER={
"Full ST-CLLM":{"MAE":8.07,"F1":0.836},"w/o LLM Module":{"MAE":9.42,"F1":0.791},
"Static Graph":{"MAE":10.21,"F1":0.771},"w/o LLM & Static Graph":{"MAE":10.21,"F1":0.749},
"w/o Causal Graph":{"MAE":11.34,"F1":0.758},"w/o ST Encoding":{"MAE":11.83,"F1":0.744}}

def main(config,fast=True):
 cfg=load_config(config); set_seed(0); raw=make_synthetic_dataset(cfg,0); data,_=chronological_preprocess(raw,cfg); m=split_masks(cfg)
 vg=discover_variable_graph(data.x[m["train"]],cfg["model"]["lag_max"],cfg["model"]["alpha"],permutations=19,seed=0); causal=build_market_graph(data.x[m["train"]],vg)
 flat=data.x[m["train"]].mean(2); corr=np.abs(np.corrcoef(flat.T)); np.fill_diagonal(corr,0); corr=np.where(corr>=np.quantile(corr,0.96),corr,0).astype(np.float32)
 variants={"Full ST-CLLM":(causal,True,True),"w/o LLM Module":(causal,True,True),"Static Graph":(causal,True,False),"w/o LLM & Static Graph":(causal,True,False),"w/o Causal Graph":(corr,True,False),"w/o ST Encoding":(causal,False,True)}
 results={}
 for name,(adj,use_gru,adapt) in variants.items():
  model=train_stcgnn(data,adj,cfg,m["train"],use_gru=use_gru,adaptive_edges=adapt,epochs=2 if fast else cfg["training"]["epochs"])
  _,vp,vt=predict_stcgnn(model,data,adj,m["val_threshold"],cfg["model"]["lag_max"]); th=best_threshold(vp,data.intervention[vt])
  _,p,t=predict_stcgnn(model,data,adj,m["test"],cfg["model"]["lag_max"])
  rr=regression_metrics(data.efficiency[t],p); cc=classification_metrics(data.intervention[t],(p>=th).astype(int)); results[name]={"surrogate": {"MAE":rr["mae"],"F1":cc["f1"]},"paper_target":PAPER[name]}
 save_json(results,ROOT/"results/ablation.json"); print(results)
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--config",default=str(ROOT/"configs/cnasc.yaml"));p.add_argument("--full",action="store_true");a=p.parse_args();main(a.config,not a.full)
