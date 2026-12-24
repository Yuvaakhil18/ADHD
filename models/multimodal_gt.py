"""Separate anatomical and functional tokens. No assumed anatomical correspondence."""
import torch
from torch import nn

class MultimodalGT(nn.Module):
    def __init__(self, mode, d=16, heads=2):
        super().__init__()
        assert mode in ('functional','pooled','cross')
        self.mode=mode
        self.fc=nn.Linear(116,d)
        self.roi=nn.Parameter(torch.randn(116,d)*.1)
        self.edge_gain=nn.Parameter(torch.linspace(-.3,.3,heads))
        self.functional_attention=nn.MultiheadAttention(d,heads,batch_first=True)
        self.norm=nn.LayerNorm(d)
        self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))
        self.anatomy=nn.Linear(3,d)
        self.region=nn.Parameter(torch.randn(82,d)*.25)
        self.anorm=nn.LayerNorm(d)
        self.cross=nn.MultiheadAttention(d,heads,batch_first=True)
        self.readout=nn.Sequential(nn.LayerNorm(2*d),nn.Dropout(.15),nn.Linear(2*d,2))

    def forward(self, edges, anatomy):
        h=self.fc(edges)+self.roi
        q=self.norm(h)
        bias=(edges[:,None]*self.edge_gain[None,:,None,None]).flatten(0,1)
        h=h+self.functional_attention(q,q,q,attn_mask=bias,need_weights=False)[0]
        h=h+self.ff(h)
        f=h.mean(1)
        if self.mode=='functional':
            a=torch.zeros_like(f)
        else:
            s=self.anorm(self.anatomy(anatomy)+self.region)
            if self.mode=='cross':
                # Each structural node attends to all 116 contextualized functional nodes.
                s=s+self.cross(s,h,h,need_weights=False)[0]
            a=s.mean(1)
        return self.readout(torch.cat([f,a],dim=1))
