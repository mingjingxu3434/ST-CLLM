from __future__ import annotations
import re
import numpy as np


def causal_summary(adj, variable_weights, variable_lags, efficiency_score, market_names, feature_names, top_k=5):
    edges = np.argwhere(adj>0)
    ranked = sorted(edges.tolist(), key=lambda ij: adj[ij[0],ij[1]], reverse=True)[:top_k]
    channels = np.argwhere(variable_weights>0)
    best_channel = None
    if len(channels):
        f,g = max(channels.tolist(), key=lambda fg: variable_weights[fg[0],fg[1]])
        best_channel = (f,g,int(variable_lags[f,g] or 1))
    indeg = (adj>0).sum(0)
    bottlenecks = np.argsort(indeg)[-3:][::-1]
    lines=[]
    for i,j in ranked:
        if best_channel:
            f,g,lag=best_channel
            ch=f"{feature_names[f]} -> {feature_names[g]} at lag {lag}"
        else: ch="validated causal channel"
        lines.append(f"{market_names[i]} causally influences {market_names[j]} through {ch} with strength {adj[i,j]:.4f}.")
    lines.append(f"Predicted standardized logistics-cost efficiency score: {efficiency_score:.4f} (higher means lower efficiency).")
    lines.append("Top bottleneck markets: " + ", ".join(market_names[i] for i in bottlenecks) + ".")
    return "\n".join(lines), bottlenecks.tolist()


class HeuristicReasoner:
    """Offline substitute preserving the LLM interface when a 7B model is unavailable."""
    def decide(self, summary: str, bottlenecks: list[int], num_nodes: int):
        m = re.search(r"score: ([\-\d\.]+)", summary)
        score = float(m.group(1)) if m else 0.0
        conf = np.zeros(num_nodes, dtype=np.float32)
        base = 1/(1+np.exp(-score/25.0))
        conf[:] = 0.25*base
        for rank,i in enumerate(bottlenecks):
            conf[i] = min(0.99, base + 0.18 - 0.04*rank)
        recommendation = "Prioritize capacity and cold-chain interventions at the highest causal bottleneck markets." if base>=0.5 else "Maintain current routing while monitoring the highest in-degree causal bottlenecks."
        return recommendation, conf


class QwenReasoner:
    def __init__(self, model_name="Qwen/Qwen2.5-7B-Instruct", max_new_tokens=256):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        import torch
        self.tok=AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model=AutoModelForCausalLM.from_pretrained(model_name, torch_dtype="auto", device_map="auto", trust_remote_code=True)
        self.max_new_tokens=max_new_tokens
    def decide(self, summary: str, bottlenecks: list[int], num_nodes: int):
        prompt=("You are a logistics decision assistant. Based only on the causal summary below, "
                "return: (1) primary drivers, (2) interventions, (3) ranked final recommendation.\n"+summary)
        msgs=[{"role":"user","content":prompt}]
        text=self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp=self.tok(text, return_tensors="pt").to(self.model.device)
        out=self.model.generate(**inp, max_new_tokens=self.max_new_tokens, do_sample=False)
        ans=self.tok.decode(out[0][inp.input_ids.shape[1]:], skip_special_tokens=True)
        # A production reproduction should add a calibrated classifier head; here use bottleneck prior.
        conf=np.zeros(num_nodes,dtype=np.float32)+0.15
        for rank,i in enumerate(bottlenecks): conf[i]=0.8-0.08*rank
        return ans,conf
