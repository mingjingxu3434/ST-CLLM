from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F


class CausalGraphLayer(nn.Module):
    def __init__(self, dim: int, adaptive_edges: bool = True):
        super().__init__()
        self.self_proj = nn.Linear(dim, dim, bias=False)
        self.causal_proj = nn.Linear(dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim)
        self.adaptive_edges = adaptive_edges
        self.edge_scale = nn.Parameter(torch.zeros(1)) if adaptive_edges else None

    def forward(self, h, adj):
        # h [B,N,D], adj [N,N], adj[j,i] means j -> i
        if self.adaptive_edges:
            adj_eff = adj * (1.0 + torch.tanh(self.edge_scale))
        else:
            adj_eff = adj
        denom = adj_eff.sum(0, keepdim=True).clamp_min(1e-6)
        msg = torch.einsum('ji,bjd->bid', adj_eff/denom, self.causal_proj(h))
        out = F.gelu(self.self_proj(h) + msg)
        return self.norm(out)


class STCGNN(nn.Module):
    def __init__(self, n_features=6, hidden=256, gru_layers=2, gnn_layers=3,
                 dropout=0.1, mlp_hidden=128, adaptive_edges=True, use_gru=True):
        super().__init__()
        self.use_gru = use_gru
        if use_gru:
            self.temporal = nn.GRU(n_features, hidden, num_layers=gru_layers,
                                   batch_first=True, dropout=dropout if gru_layers>1 else 0)
        else:
            self.temporal = nn.Linear(n_features, hidden)
        self.gnn = nn.ModuleList([CausalGraphLayer(hidden, adaptive_edges) for _ in range(gnn_layers)])
        self.attn = nn.Linear(hidden, 1)
        self.mlp = nn.Sequential(nn.Linear(hidden, mlp_hidden), nn.ReLU(), nn.Linear(mlp_hidden,1))
        self.node_head = nn.Sequential(nn.Linear(hidden, mlp_hidden), nn.ReLU(), nn.Linear(mlp_hidden,1))

    def encode_temporal(self, x):
        # x [B,W,N,F]
        B,W,N,Fdim = x.shape
        if self.use_gru:
            z = x.permute(0,2,1,3).reshape(B*N,W,Fdim)
            _, h = self.temporal(z)
            return h[-1].reshape(B,N,-1)
        return self.temporal(x[:,-1])

    def forward(self, x, adj):
        h = self.encode_temporal(x)
        for layer in self.gnn:
            h = layer(h, adj)
        a = torch.softmax(self.attn(h).squeeze(-1), dim=1)
        z = (a.unsqueeze(-1)*h).sum(1)
        graph_eff = self.mlp(z).squeeze(-1)
        node_eff = self.node_head(h).squeeze(-1)
        return {"graph_eff":graph_eff, "node_eff":node_eff, "embeddings":h, "attention":a}
