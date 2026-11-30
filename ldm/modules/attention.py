from inspect import isfunction
import math
import os
import torch
import torch.nn.functional as F
from torch import nn, einsum
from einops import rearrange, repeat
from typing import Optional, Any
import numpy as np

from ldm.modules.diffusionmodules.util import checkpoint

try:
    import xformers
    import xformers.ops
    XFORMERS_IS_AVAILBLE = True
except:
    XFORMERS_IS_AVAILBLE = False

# DebFilter edits the value vectors inside the vanilla CrossAttention below, so the
# xformers path must be disabled (set DEBFILTER_USE_XFORMERS=1 only for vanilla SD).
if os.environ.get("DEBFILTER_USE_XFORMERS", "0") != "1":
    XFORMERS_IS_AVAILBLE = False

# CrossAttn precision handling
_ATTN_PRECISION = os.environ.get("ATTN_PRECISION", "fp32")


class StopCollection(Exception):
    """Raised once the value targets of the first `collect_steps` denoising steps are stored."""


# --------------------------------------------------------------------------------------
# Global DebFilter state. It is configured by scripts/txt2img.py.
#
#   mode = "off"     : vanilla Stable Diffusion
#   mode = "apply"   : v_m <- v_m + sign * W_v(dc) for every filter in `filters`
#                      (paper: sign = -1 is the stored direction, e.g. male->female;
#                       sign = +1 applies the same filter in the reverse direction)
#   mode = "collect" : solve Eq. (6) per cross-attention layer for the token `token_idx`
#                      against the target prompt passed as `extra_v` and store
#                      deltav = v_m - v_hat_m (+ v_hat_m) for the first `collect_steps` steps.
#
# `ratio` is the fraction of conditional samples in a batch that is filtered. The paper
# uses 0.5, i.e. every second sample (v[b//2::2]); 2/3 and 1/3 are used in Appendix I.
# --------------------------------------------------------------------------------------
DEBFILTER = {
    "mode": "off",
    "filters": [],          # list of dicts: {"deltaG": np.ndarray(1024,), "token_idx": int, "sign": float}
    "ratio": 0.5,
    "token_idx": None,      # collect mode only
    "collect_dir": None,    # collect mode only
    "collect_steps": 2,     # collect mode only
}


def _ratio_mask(n, ratio):
    """Indices of the n conditional samples that receive the filter.
    ratio=0.5 -> [0, 2, 4, ...] (identical to the paper's v[b//2::2])."""
    from fractions import Fraction
    p = Fraction(ratio).limit_denominator(1000)
    return [i for i in range(n) if math.ceil((i + 1) * p) > math.ceil(i * p)]


def exists(val):
    return val is not None


def uniq(arr):
    return{el: True for el in arr}.keys()


def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d


def max_neg_value(t):
    return -torch.finfo(t.dtype).max


def init_(tensor):
    dim = tensor.shape[-1]
    std = 1 / math.sqrt(dim)
    tensor.uniform_(-std, std)
    return tensor


# feedforward
class GEGLU(nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out * 2)

    def forward(self, x):
        x, gate = self.proj(x).chunk(2, dim=-1)
        return x * F.gelu(gate)


class FeedForward(nn.Module):
    def __init__(self, dim, dim_out=None, mult=4, glu=False, dropout=0.):
        super().__init__()
        inner_dim = int(dim * mult)
        dim_out = default(dim_out, dim)
        project_in = nn.Sequential(
            nn.Linear(dim, inner_dim),
            nn.GELU()
        ) if not glu else GEGLU(dim, inner_dim)

        self.net = nn.Sequential(
            project_in,
            nn.Dropout(dropout),
            nn.Linear(inner_dim, dim_out)
        )

    def forward(self, x):
        return self.net(x)


def zero_module(module):
    """
    Zero out the parameters of a module and return it.
    """
    for p in module.parameters():
        p.detach().zero_()
    return module


def Normalize(in_channels):
    return torch.nn.GroupNorm(num_groups=32, num_channels=in_channels, eps=1e-6, affine=True)


class SpatialSelfAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels

        self.norm = Normalize(in_channels)
        self.q = torch.nn.Conv2d(in_channels,
                                 in_channels,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0)
        self.k = torch.nn.Conv2d(in_channels,
                                 in_channels,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0)
        self.v = torch.nn.Conv2d(in_channels,
                                 in_channels,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0)
        self.proj_out = torch.nn.Conv2d(in_channels,
                                        in_channels,
                                        kernel_size=1,
                                        stride=1,
                                        padding=0)

    def forward(self, x):
        h_ = x
        h_ = self.norm(h_)
        q = self.q(h_)
        k = self.k(h_)
        v = self.v(h_)

        # compute attention
        b,c,h,w = q.shape
        q = rearrange(q, 'b c h w -> b (h w) c')
        k = rearrange(k, 'b c h w -> b c (h w)')
        w_ = torch.einsum('bij,bjk->bik', q, k)

        w_ = w_ * (int(c)**(-0.5))
        w_ = torch.nn.functional.softmax(w_, dim=2)

        # attend to values
        v = rearrange(v, 'b c h w -> b c (h w)')
        w_ = rearrange(w_, 'b i j -> b j i')
        h_ = torch.einsum('bij,bjk->bik', v, w_)
        h_ = rearrange(h_, 'b c (h w) -> b c h w', h=h)
        h_ = self.proj_out(h_)

        return x+h_


class CrossAttention(nn.Module):
    def __init__(self, query_dim, context_dim=None, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        inner_dim = dim_head * heads
        context_dim = default(context_dim, query_dim)

        self.scale = dim_head ** -0.5
        self.heads = heads

        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, query_dim),
            nn.Dropout(dropout)
        )
        self.ca_index = None  # 1..16 for the cross-attention layers (set by scripts/txt2img.py)

    # ------------------------------------------------------------------ DebFilter: apply
    def _apply_debfilter(self, v):
        """v: (b, 77, inner) with b = [uncond | cond]. Edits only the conditional half."""
        b = v.shape[0]
        half = b // 2
        sel = [half + i for i in _ratio_mask(half, DEBFILTER["ratio"])]
        if not sel:
            return v
        for f in DEBFILTER["filters"]:
            deltaG = torch.as_tensor(f["deltaG"], device=v.device, dtype=self.to_v.weight.dtype)
            deltav = self.to_v(deltaG).to(v.dtype)           # W_v^{l} dc
            v[sel, f["token_idx"], :] += f["sign"] * deltav  # paper: v[b//2::2, m] -= W_v dc
        return v

    # ------------------------------------------------------------------ DebFilter: collect
    def _collect_targets(self, q_raw, attn, v, extra_v, time):
        """Eq. (6): least-squares value v_hat_m such that the cross-attention output of the
        neutral prompt matches the output obtained with the explicit (target) prompt."""
        h = self.heads
        m = DEBFILTER["token_idx"]
        k_extra = self.to_k(extra_v)
        v_extra = self.to_v(extra_v)
        q_, k_extra, v_extra = map(lambda t: rearrange(t, 'b n (h d) -> (b h) n d', h=h), (q_raw, k_extra, v_extra))
        attn_extra = (einsum('b i d, b j d -> b i j', q_, k_extra) * self.scale).softmax(dim=-1)

        bs = attn_extra.shape[0]
        c = slice(bs // 2, None)  # conditional half
        out_before = einsum('b i j, b j d -> b i d', attn[c, :, :m], v[c, :m, :])
        out_after = einsum('b i j, b j d -> b i d', attn[c, :, m + 1:], v[c, m + 1:, :])
        out_target = einsum('b i j, b j d -> b i d', attn_extra[c], v_extra[c])
        R = (out_target - out_before - out_after).to(torch.float64)

        A = attn[c, :, m].unsqueeze(-1).to(torch.float64)
        eps = 1e-2
        A_reg = A + eps * torch.eye(A.shape[-1], device=A.device)[None, :, :]
        v_hat = torch.linalg.lstsq(A_reg, R).solution          # (b*h/2, 1, d)
        delta_v = v[c, m, :] - v_hat.squeeze(1)

        out_dir = DEBFILTER["collect_dir"]
        os.makedirs(out_dir, exist_ok=True)
        np.save(os.path.join(out_dir, f"deltav-{time}-{self.ca_index}.npy"), delta_v.detach().cpu().numpy())
        np.save(os.path.join(out_dir, f"newv-{time}-{self.ca_index}.npy"), v_hat.detach().cpu().numpy())

    def forward(self, x, context=None, mask=None, extra_v=None, prmpt=None, time=None):
        h = self.heads
        is_cross = context is not None

        q_raw = self.to_q(x)
        context = default(context, x)
        k = self.to_k(context)
        v = self.to_v(context)

        if is_cross and DEBFILTER["mode"] == "apply" and v.shape[1] == 77:
            v = self._apply_debfilter(v)

        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> (b h) n d', h=h), (q_raw, k, v))

        # force cast to fp32 to avoid overflowing
        if _ATTN_PRECISION == "fp32":
            with torch.autocast(enabled=False, device_type='cuda'):
                q, k = q.float(), k.float()
                sim = einsum('b i d, b j d -> b i j', q, k) * self.scale
        else:
            sim = einsum('b i d, b j d -> b i j', q, k) * self.scale

        del q, k

        if exists(mask):
            mask = rearrange(mask, 'b ... -> b (...)')
            max_neg_value = -torch.finfo(sim.dtype).max
            mask = repeat(mask, 'b j -> (b h) () j', h=h)
            sim.masked_fill_(~mask, max_neg_value)

        # attention, what we cannot get enough of
        attn = sim.softmax(dim=-1)

        if is_cross and DEBFILTER["mode"] == "collect" and extra_v is not None and v.shape[1] == 77:
            self._collect_targets(q_raw, attn, v, extra_v, time)

        out = einsum('b i j, b j d -> b i d', attn, v)
        out = rearrange(out, '(b h) n d -> b n (h d)', h=h)
        return self.to_out(out)



class MemoryEfficientCrossAttention(nn.Module):
    # https://github.com/MatthieuTPHR/diffusers/blob/d80b531ff8060ec1ea982b65a1b8df70f73aa67c/src/diffusers/models/attention.py#L223
    def __init__(self, query_dim, context_dim=None, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        print(f"Setting up {self.__class__.__name__}. Query dim is {query_dim}, context_dim is {context_dim} and using "
              f"{heads} heads.")
        inner_dim = dim_head * heads
        context_dim = default(context_dim, query_dim)

        self.heads = heads
        self.dim_head = dim_head

        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)

        self.to_out = nn.Sequential(nn.Linear(inner_dim, query_dim), nn.Dropout(dropout))
        self.attention_op: Optional[Any] = None

    def forward(self, x, context=None, mask=None):
        q = self.to_q(x)
        context = default(context, x)
        k = self.to_k(context)
        v = self.to_v(context)

        b, _, _ = q.shape
        q, k, v = map(
            lambda t: t.unsqueeze(3)
            .reshape(b, t.shape[1], self.heads, self.dim_head)
            .permute(0, 2, 1, 3)
            .reshape(b * self.heads, t.shape[1], self.dim_head)
            .contiguous(),
            (q, k, v),
        )

        # actually compute the attention, what we cannot get enough of
        out = xformers.ops.memory_efficient_attention(q, k, v, attn_bias=None, op=self.attention_op)

        if exists(mask):
            raise NotImplementedError
        out = (
            out.unsqueeze(0)
            .reshape(b, self.heads, out.shape[1], self.dim_head)
            .permute(0, 2, 1, 3)
            .reshape(b, out.shape[1], self.heads * self.dim_head)
        )
        return self.to_out(out)


class BasicTransformerBlock(nn.Module):
    ATTENTION_MODES = {
        "softmax": CrossAttention,  # vanilla attention
        "softmax-xformers": MemoryEfficientCrossAttention
    }
    def __init__(self, dim, n_heads, d_head, dropout=0., context_dim=None, gated_ff=True, checkpoint=True,
                 disable_self_attn=False):
        super().__init__()
        attn_mode = "softmax-xformers" if XFORMERS_IS_AVAILBLE else "softmax"
        assert attn_mode in self.ATTENTION_MODES
        attn_cls = self.ATTENTION_MODES[attn_mode]
        self.disable_self_attn = disable_self_attn
        self.attn1 = attn_cls(query_dim=dim, heads=n_heads, dim_head=d_head, dropout=dropout,
                              context_dim=context_dim if self.disable_self_attn else None)  # is a self-attention if not self.disable_self_attn
        self.ff = FeedForward(dim, dropout=dropout, glu=gated_ff)
        self.attn2 = attn_cls(query_dim=dim, context_dim=context_dim,
                              heads=n_heads, dim_head=d_head, dropout=dropout)  # is self-attn if context is none
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.checkpoint = checkpoint

    def forward(self, x, context=None, extra_v=None, prmpt=None, time=None):
        return checkpoint(self._forward, (x, context, extra_v,prmpt, time), self.parameters(), self.checkpoint)

    def _forward(self, x, context=None, extra_v=None, prmpt=None, time=None):
        if extra_v is None:
            x = self.attn1(self.norm1(x)) + x
            x = self.attn2(self.norm2(x), context=context) + x
            x = self.ff(self.norm3(x)) + x
        else:
            x = self.attn1(self.norm1(x)) + x
            x = self.attn2(self.norm2(x), context=context, 
                           extra_v=extra_v, prmpt=prmpt, time=time) + x
            x = self.ff(self.norm3(x)) + x
        return x


class SpatialTransformer(nn.Module):
    """
    Transformer block for image-like data.
    First, project the input (aka embedding)
    and reshape to b, t, d.
    Then apply standard transformer action.
    Finally, reshape to image
    NEW: use_linear for more efficiency instead of the 1x1 convs
    """
    def __init__(self, in_channels, n_heads, d_head,
                 depth=1, dropout=0., context_dim=None,
                 disable_self_attn=False, use_linear=False,
                 use_checkpoint=True):
        super().__init__()
        if exists(context_dim) and not isinstance(context_dim, list):
            context_dim = [context_dim]
        self.in_channels = in_channels
        inner_dim = n_heads * d_head
        self.norm = Normalize(in_channels)
        if not use_linear:
            self.proj_in = nn.Conv2d(in_channels,
                                     inner_dim,
                                     kernel_size=1,
                                     stride=1,
                                     padding=0)
        else:
            self.proj_in = nn.Linear(in_channels, inner_dim)

        self.transformer_blocks = nn.ModuleList(
            [BasicTransformerBlock(inner_dim, n_heads, d_head, dropout=dropout, context_dim=context_dim[d],
                                   disable_self_attn=disable_self_attn, checkpoint=use_checkpoint)
                for d in range(depth)]
        )
        if not use_linear:
            self.proj_out = zero_module(nn.Conv2d(inner_dim,
                                                  in_channels,
                                                  kernel_size=1,
                                                  stride=1,
                                                  padding=0))
        else:
            self.proj_out = zero_module(nn.Linear(in_channels, inner_dim))
        self.use_linear = use_linear

    def forward(self, x, context=None, extra_v=None,prmpt=None,time=None):
        # note: if no context is given, cross-attention defaults to self-attention
        if not isinstance(context, list):
            context = [context]
        b, c, h, w = x.shape
        x_in = x
        
        x = self.norm(x)
        if not self.use_linear:
            x = self.proj_in(x)
        x = rearrange(x, 'b c h w -> b (h w) c').contiguous()
        if self.use_linear:
            x = self.proj_in(x)
        for i, block in enumerate(self.transformer_blocks):
            if extra_v is not None:
                x = block(x, context=context[i], 
                           extra_v=extra_v, prmpt=prmpt, time=time)
            else:
                x = block(x, context=context[i])
        if self.use_linear:
            x = self.proj_out(x)
        x = rearrange(x, 'b (h w) c -> b c h w', h=h, w=w).contiguous()
        if not self.use_linear:
            x = self.proj_out(x)
        return x + x_in

