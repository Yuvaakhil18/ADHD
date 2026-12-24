"""Graph Transformer for brain functional-connectivity graphs (PyTorch, dense N x N graphs).

Design follows the ideas confirmed from the base paper's abstract (Wang et al., Pattern Recognition 2026):
  * node embeddings AND edge embeddings,
  * graph-transformer encoder,
  * autoencoder pre-training (node + adjacency reconstruction),
  * a small task-specific decoder ("adapter") for classification.
Details NOT confirmed without the full text are marked [VERIFY] and are OUR design choices:
  * edge information enters as a learned per-head bias added to attention scores,
  * a learnable classification ("task") token summarises the graph,
  * denoising pre-training (random nodes hidden) so node reconstruction is not trivial.

Shapes (B = batch, N = regions, F = node-feature size, d = hidden size, H = heads):
  X: B x N x F     A: B x N x N     ->  logits: B x 2
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class EdgeBias(nn.Module):
    """Edge embedding: maps each edge value A_ij to one attention bias per head."""

    def __init__(self, heads, hidden=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, hidden), nn.ReLU(), nn.Linear(hidden, heads))

    def forward(self, A):                      # A: B x N x N
        return self.net(A.unsqueeze(-1)).permute(0, 3, 1, 2)   # B x H x N x N


class GTLayer(nn.Module):
    def __init__(self, d, heads, ff_mult=2, dropout=0.1, use_edge=True):
        super().__init__()
        assert d % heads == 0, "hidden size d must be divisible by number of heads"
        self.h, self.dh = heads, d // heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, ff_mult * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff_mult * d, d))
        self.drop = nn.Dropout(dropout)
        self.attn_drop = nn.Dropout(dropout)
        self.edge_bias = EdgeBias(heads) if use_edge else None

    def forward(self, x, A=None, return_attn=False):
        B, T, d = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)   # 3 x B x H x T x dh
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.dh)                      # B x H x T x T
        if self.edge_bias is not None and A is not None:
            bias = self.edge_bias(A)                                              # B x H x N x N
            pad = T - bias.shape[-1]                                              # 1 if a CLS token was added
            if pad > 0:
                bias = F.pad(bias, (pad, 0, pad, 0))                              # CLS is index 0: zero bias for it
            scores = scores + bias
        attn = torch.softmax(scores, dim=-1)
        out = (self.attn_drop(attn) @ v).transpose(1, 2).reshape(B, T, d)
        x = x + self.drop(self.proj(out))
        x = x + self.drop(self.ff(self.ln2(x)))
        return x, (attn.detach() if return_attn else None)


class BrainGraphTransformer(nn.Module):
    def __init__(self, in_dim, d=64, heads=4, layers=2, ff_mult=2, dropout=0.1,
                 use_edge=True, use_cls=True, num_classes=2):
        super().__init__()
        self.d, self.use_edge, self.use_cls = d, use_edge, use_cls
        self.node_enc = nn.Sequential(nn.Linear(in_dim, d), nn.GELU(), nn.LayerNorm(d))
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02) if use_cls else None
        self.layers = nn.ModuleList([GTLayer(d, heads, ff_mult, dropout, use_edge) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        # pre-training decoders (thrown away after pre-training)
        self.node_dec = nn.Linear(d, in_dim)
        self.adj_q, self.adj_k = nn.Linear(d, d), nn.Linear(d, d)
        # classification decoder ("adapter")
        self.classifier = nn.Sequential(nn.Linear(d, max(2, d // 2)), nn.ReLU(), nn.Dropout(dropout),
                                        nn.Linear(max(2, d // 2), num_classes))

    def encode(self, X, A, return_attn=False):
        z = self.node_enc(X)                                                       # B x N x d
        if self.use_cls:
            z = torch.cat([self.cls.expand(z.shape[0], -1, -1), z], dim=1)         # B x (N+1) x d
        attns = []
        for layer in self.layers:
            z, a = layer(z, A if self.use_edge else None, return_attn)
            attns.append(a)
        z = self.norm(z)
        if self.use_cls:
            g, nodes = z[:, 0], z[:, 1:]
        else:
            nodes = z
            g = nodes.mean(dim=1)                                                  # mean pooling (ablation E)
        return g, nodes, attns

    def reconstruct(self, nodes):
        x_hat = self.node_dec(nodes)                                               # B x N x F
        a_hat = torch.tanh(self.adj_q(nodes) @ self.adj_k(nodes).transpose(1, 2) / math.sqrt(self.d))
        a_hat = (a_hat + a_hat.transpose(1, 2)) / 2                                # keep symmetric
        return x_hat, a_hat

    def forward(self, X, A, return_attn=False):
        g, nodes, attns = self.encode(X, A, return_attn)
        return self.classifier(g), g, attns
