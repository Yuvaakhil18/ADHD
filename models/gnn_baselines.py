"""Simple dense GCN and GAT baselines (plain PyTorch, no torch_geometric needed).

They use |A| (absolute edge weights) for message passing because normalisation needs non-negative weights.
Same interface as the Graph Transformer: forward(X, A) -> (logits, graph_vector, None).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseGCNLayer(nn.Module):
    def __init__(self, din, dout):
        super().__init__()
        self.lin = nn.Linear(din, dout)

    def forward(self, x, A):
        a = A.abs()
        eye = torch.eye(a.shape[-1], device=a.device).unsqueeze(0)
        a = a + eye                                                    # self loops
        deg = a.sum(-1).clamp(min=1e-6)
        dinv = deg.pow(-0.5)
        a_norm = dinv.unsqueeze(-1) * a * dinv.unsqueeze(-2)           # D^-1/2 (A+I) D^-1/2
        return a_norm @ self.lin(x)


class DenseGCN(nn.Module):
    def __init__(self, in_dim, d=64, layers=2, dropout=0.1, num_classes=2):
        super().__init__()
        dims = [in_dim] + [d] * layers
        self.convs = nn.ModuleList([DenseGCNLayer(dims[i], dims[i + 1]) for i in range(layers)])
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Sequential(nn.Linear(d, max(2, d // 2)), nn.ReLU(), nn.Dropout(dropout),
                                        nn.Linear(max(2, d // 2), num_classes))

    def forward(self, X, A, return_attn=False):
        h = X
        for conv in self.convs:
            h = self.drop(F.relu(conv(h, A)))
        g = h.mean(dim=1)
        return self.classifier(g), g, None


class DenseGATLayer(nn.Module):
    def __init__(self, din, dout, heads=4):
        super().__init__()
        assert dout % heads == 0
        self.h, self.dh = heads, dout // heads
        self.lin = nn.Linear(din, dout, bias=False)
        self.a_src = nn.Parameter(torch.randn(heads, self.dh) * 0.1)
        self.a_dst = nn.Parameter(torch.randn(heads, self.dh) * 0.1)

    def forward(self, x, A):
        B, N, _ = x.shape
        wh = self.lin(x).view(B, N, self.h, self.dh)                           # B N H dh
        e_src = (wh * self.a_src).sum(-1)                                      # B N H
        e_dst = (wh * self.a_dst).sum(-1)                                      # B N H
        e = F.leaky_relu(e_src.permute(0, 2, 1).unsqueeze(-1) + e_dst.permute(0, 2, 1).unsqueeze(-2), 0.2)  # B H N N
        mask = (A.abs() > 0) | torch.eye(N, dtype=torch.bool, device=x.device).unsqueeze(0)
        e = e.masked_fill(~mask.unsqueeze(1), float("-inf"))
        att = torch.softmax(e, dim=-1)                                         # B H N N
        out = att @ wh.permute(0, 2, 1, 3)                                     # B H N dh
        return out.permute(0, 2, 1, 3).reshape(B, N, self.h * self.dh)


class DenseGAT(nn.Module):
    def __init__(self, in_dim, d=64, layers=2, heads=4, dropout=0.1, num_classes=2):
        super().__init__()
        dims = [in_dim] + [d] * layers
        self.convs = nn.ModuleList([DenseGATLayer(dims[i], dims[i + 1], heads) for i in range(layers)])
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Sequential(nn.Linear(d, max(2, d // 2)), nn.ReLU(), nn.Dropout(dropout),
                                        nn.Linear(max(2, d // 2), num_classes))

    def forward(self, X, A, return_attn=False):
        h = X
        for conv in self.convs:
            h = self.drop(F.elu(conv(h, A)))
        g = h.mean(dim=1)
        return self.classifier(g), g, None
