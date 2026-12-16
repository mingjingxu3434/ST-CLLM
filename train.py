from __future__ import annotations
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from .model import STCGNN


class WindowDataset(Dataset):
    def __init__(self, x, efficiency, indices, window=8):
        self.samples=[]
        for t in indices:
            if t-window+1 < 0: continue
            self.samples.append((x[t-window+1:t+1], efficiency[t].mean(), efficiency[t]))
    def __len__(self): return len(self.samples)
    def __getitem__(self,i):
        x,g,n=self.samples[i]
        return torch.tensor(x,dtype=torch.float32), torch.tensor(g,dtype=torch.float32), torch.tensor(n,dtype=torch.float32)


def train_stcgnn(bundle, adj_np, cfg, train_indices, seed=0, use_gru=True, adaptive_edges=True, epochs=None):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mcfg=cfg["model"]; tcfg=cfg["training"]
    model=STCGNN(cfg["num_features"], mcfg["gru_hidden"], mcfg["gru_layers"], mcfg["gnn_layers"],
                  mcfg["dropout"], mcfg["mlp_hidden"], adaptive_edges=adaptive_edges, use_gru=use_gru).to(device)
    ds=WindowDataset(bundle.x,bundle.efficiency,train_indices,window=mcfg["lag_max"])
    dl=DataLoader(ds,batch_size=min(tcfg["batch_size"],max(len(ds),1)),shuffle=True)
    opt=torch.optim.AdamW(model.parameters(),lr=tcfg["lr"],weight_decay=tcfg["weight_decay"])
    total_epochs=epochs or tcfg["epochs"]
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=max(total_epochs,1))
    adj=torch.tensor(adj_np,dtype=torch.float32,device=device)
    lossfn=nn.SmoothL1Loss()
    model.train()
    for _ in range(total_epochs):
        for xb,yg,yn in dl:
            xb,yg,yn=xb.to(device),yg.to(device),yn.to(device)
            out=model(xb,adj)
            loss=lossfn(out["graph_eff"],yg)+0.5*lossfn(out["node_eff"],yn)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.0); opt.step()
        sched.step()
    return model


def predict_stcgnn(model,bundle,adj_np,indices,window=8):
    device=next(model.parameters()).device
    adj=torch.tensor(adj_np,dtype=torch.float32,device=device)
    preds=[]; node_preds=[]; times=[]
    model.eval()
    with torch.no_grad():
        for t in indices:
            if t-window+1<0: continue
            xb=torch.tensor(bundle.x[t-window+1:t+1][None],dtype=torch.float32,device=device)
            out=model(xb,adj)
            preds.append(float(out["graph_eff"].cpu().item()))
            node_preds.append(out["node_eff"][0].cpu().numpy()); times.append(int(t))
    return np.array(preds), np.array(node_preds), np.array(times)
