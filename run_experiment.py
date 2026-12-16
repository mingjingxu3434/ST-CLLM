from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.utils import load_config,set_seed,save_json
from src.data import make_synthetic_dataset,load_npz,chronological_preprocess,split_masks,save_npz
from src.causal import discover_variable_graph,build_market_graph
from src.train import train_stcgnn,predict_stcgnn
from src.evaluate import best_threshold
from src.metrics import regression_metrics,classification_metrics
from src.llm_reasoner import causal_summary,HeuristicReasoner,QwenReasoner
from src.refinement import refine_market_graph


def run(cfg_path,data_path=None,seed=0,fast=False,use_llm=False):
    cfg=load_config(cfg_path); set_seed(seed)
    raw=load_npz(data_path,cfg["feature_names"]) if data_path else make_synthetic_dataset(cfg,seed)
    data,_=chronological_preprocess(raw,cfg); masks=split_masks(cfg)
    # graph construction strictly on train split
    vg=discover_variable_graph(data.x[masks["train"]],cfg["model"]["lag_max"],cfg["model"]["alpha"],permutations=19 if fast else 39,seed=seed)
    adj=build_market_graph(data.x[masks["train"]],vg,top_fraction=0.03 if fast else 0.04)
    epochs=3 if fast else cfg["training"]["epochs"]
    model=train_stcgnn(data,adj,cfg,masks["train"],seed=seed,epochs=epochs)
    _,val_node,val_t=predict_stcgnn(model,data,adj,masks["val_threshold"],cfg["model"]["lag_max"])
    th=best_threshold(val_node,data.intervention[val_t])
    _,test_node,test_t=predict_stcgnn(model,data,adj,masks["test"],cfg["model"]["lag_max"])
    reg=regression_metrics(data.efficiency[test_t],test_node)
    # Optional semantic reasoning/refinement. Numerical classifier defaults to calibrated node head.
    reasoner=QwenReasoner(cfg["llm"]["model_name"]) if use_llm else HeuristicReasoner()
    final_scores=test_node.copy(); recommendations=[]
    cur_adj=adj.copy()
    for k,t in enumerate(test_t):
        s,b=causal_summary(cur_adj,vg.weights,vg.lags,float(test_node[k].mean()),data.market_names,data.feature_names,cfg["model"]["top_k_edges"])
        rec,conf=reasoner.decide(s,b,cfg["num_nodes"]); recommendations.append(rec)
        # Blend calibrated numeric score with semantic confidence in rank space
        z=(test_node[k]-test_node[k].mean())/(test_node[k].std()+1e-6)
        final_scores[k]=test_node[k]+0.25*conf*z.std()
        if use_llm or not fast:
            priority=np.argsort(conf)[-3:]
            cur_adj=refine_market_graph(cur_adj,priority,cfg["model"]["beta"])
    cls=classification_metrics(data.intervention[test_t],(final_scores>=th).astype(int))
    result={"dataset":cfg["name"],"seed":seed,"surrogate_data":data_path is None,"mae":reg["mae"],"rmse":reg["rmse"],**cls,"threshold":th,
            "variable_edges":int((vg.weights>0).sum()),"market_edges":int((adj>0).sum()),"recommendation_example":recommendations[0] if recommendations else ""}
    out=ROOT/"results"/f"{cfg['name']}_seed{seed}.json"; save_json(result,out)
    print(result); return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--config",default=str(ROOT/"configs/cnasc.yaml"))
    p.add_argument("--data",default=None,help="NPZ with x[T,N,6], efficiency[T,N], intervention[T,N]")
    p.add_argument("--seed",type=int,default=0); p.add_argument("--fast",action="store_true"); p.add_argument("--use-llm",action="store_true")
    a=p.parse_args(); run(a.config,a.data,a.seed,a.fast,a.use_llm)
