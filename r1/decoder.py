"""R1 reference patch. Only explicit calls construct modules. No launcher."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def rms(x, gain=None):
    z = x.float()
    z = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-6)
    return (z if gain is None else z * gain).to(x.dtype)


def rotate(x, c, s):
    a, b = x.float().chunk(2, dim=-1)
    return torch.cat((a*c-b*s, b*c+a*s), -1).to(x.dtype)


class Block(nn.Module):
    def __init__(self, d, h, f):
        super().__init__()
        self.h = h
        self.n1 = nn.Parameter(torch.ones(d))
        self.n2 = nn.Parameter(torch.ones(d))
        self.qkv = nn.Linear(d, 3*d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, 2*f, bias=False)
        self.down = nn.Linear(f, d, bias=False)

    def forward(self, x, bounds, c, s, layout):
        q, k, v = self.qkv(rms(x, self.n1)).view(len(x), 3, self.h, 64).unbind(1)
        q, k = rotate(rms(q), c, s), rotate(rms(k), c, s)
        if layout is not None:
            from torch.nn.attention.varlen import varlen_attn
            offsets, maximum = layout
            out = varlen_attn(q.contiguous(), k.contiguous(), v.contiguous(),
                              offsets, offsets, maximum, maximum, window_size=(-1,0))
        else:
            parts = []
            for a,b in zip(bounds, bounds[1:]):
                args = [t[a:b].transpose(0,1).unsqueeze(0) for t in (q,k,v)]
                y = F.scaled_dot_product_attention(*args, is_causal=True, dropout_p=0.0)
                parts.append(y.squeeze(0).transpose(0,1))
            out = torch.cat(parts)
        x = x + self.out(out.reshape_as(x))
        gate, value = self.up(rms(x, self.n2)).chunk(2, -1)
        return x + self.down(F.silu(gate) * value)


class Decoder(nn.Module):
    def __init__(self, profile):
        super().__init__()
        self.backend = profile['device']['backend']
        if self.backend not in ('sdpa_per_segment','torch_varlen'):
            raise ValueError('unknown attention backend')
        m = profile['model']
        d,h,f,l = (m[k] for k in ('width','heads','ffn','layers'))
        if (d != h*64 or h != m['kv_heads'] or m['head_dim'] != 64 or
            not m['tied'] or m['eps'] != 1e-6 or m['dropout'] != 0 or
            m['qk_rms'] != 'unit_no_gain' or m['mlp'] != 'swiglu' or
            m['attention'] != 'full_segment_causal'):
            raise ValueError('unsupported decoder')
        self.context, self.theta = m['context'], m['theta']
        self.w = nn.Embedding(profile['tokenizer']['vocab'],d)
        self.blocks = nn.ModuleList(Block(d,h,f) for _ in range(l))
        self.norm = nn.Parameter(torch.ones(d))
        nn.init.normal_(self.w.weight, std=0.02)
        for block in self.blocks:
            for proj in (block.qkv, block.up, block.down, block.out):
                factor = math.sqrt(2*l) if proj in (block.down, block.out) else 1
                nn.init.normal_(proj.weight, std=0.02/factor)

    def forward(self, x, bounds):
        if (x.ndim != 1 or len(bounds)<2 or bounds[0]!=0 or bounds[-1]!=len(x)
            or any(type(i) is not int for i in bounds)
            or any(not 0<b-a<=self.context for a,b in zip(bounds,bounds[1:]))):
            raise ValueError('invalid offsets')
        lengths = [b-a for a,b in zip(bounds,bounds[1:])]
        offsets = torch.tensor(bounds, device=x.device, dtype=torch.int32)
        layout = (offsets,max(lengths)) if self.backend=='torch_varlen' else None
        positions = torch.arange(len(x),device=x.device) - torch.repeat_interleave(
            offsets[:-1], offsets.diff(), output_size=len(x))
        angles = positions.float()[:,None,None] * self.theta**(
            -torch.arange(32,device=x.device,dtype=torch.float32)/32)
        c,s = angles.cos(),angles.sin()
        z = self.w(x)
        if torch.is_autocast_enabled(x.device.type):
            z = z.to(torch.get_autocast_dtype(x.device.type))
        for block in self.blocks:
            z = block(z,bounds,c,s,layout)
        return F.linear(rms(z,self.norm), self.w.weight).float()


def objective(logits, y):
    if logits.ndim != 2 or y.shape != logits.shape[:1]:
        raise ValueError('expected pre-shifted flat labels')
    return F.cross_entropy(logits.float(), y, reduction='sum', ignore_index=-100)


def groups(model, decay):
    matrices = [p for p in model.parameters() if p.ndim==2 and p is not model.w.weight]
    other = [p for p in model.parameters() if p.ndim==1 or p is model.w.weight]
    if len(set(matrices+other)) != len(list(model.parameters())):
        raise ValueError('unassigned parameter')
    return [dict(params=matrices,weight_decay=decay),dict(params=other,weight_decay=0.)]
