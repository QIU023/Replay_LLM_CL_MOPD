"""Region-pooled attention rows computed from captured queries and keys."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate (N, heads, D) states with per-token (N, D) cos/sin, HF ``rotate_half`` convention."""
    cos = cos.unsqueeze(1).to(x.dtype)
    sin = sin.unsqueeze(1).to(x.dtype)
    return x * cos + rotate_half(x) * sin


def num_key_bins(num_keys, key_bin: int):
    """Bins of ``key_bin`` keys needed for ``num_keys`` keys (an int or an integer tensor)."""
    return -(-num_keys // key_bin)


def group_heads(pooled: torch.Tensor, groups: int, dim: int = 3) -> torch.Tensor:
    """Mean over ``groups`` contiguous blocks of heads along ``dim``; 0 keeps every head."""
    if groups == 0:
        return pooled
    heads = pooled.size(dim)
    if heads % groups:
        raise ValueError(f"sats_head_groups={groups} must divide the {heads} attention heads")
    return pooled.unflatten(dim, (groups, heads // groups)).mean(dim=dim + 1)


def _pool_chunk(q, k, q_pos, region_weights, key_bin, n_bins, scaling, head_groups):
    n, num_heads, head_dim = q.shape
    num_kv_heads = k.size(1)
    group = num_heads // num_kv_heads
    logits = torch.einsum(
        "nhgd,khd->nhgk", q.float().view(n, num_kv_heads, group, head_dim), k.float()
    ) * scaling
    key_pos = torch.arange(k.size(0), device=k.device)
    future = key_pos.unsqueeze(0) > q_pos.unsqueeze(1)
    logits = logits.masked_fill(future[:, None, None, :], float("-inf"))
    probs = logits.softmax(dim=-1).reshape(n, num_heads, k.size(0))
    probs = F.pad(probs, (0, n_bins * key_bin - k.size(0)))
    binned = probs.view(n, num_heads, n_bins, key_bin).sum(dim=-1)
    return torch.einsum("nc,nhb->chb", region_weights, group_heads(binned, head_groups, dim=1))


def region_pooled_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    q_pos: torch.Tensor,
    region_ids: torch.Tensor,
    num_regions: int,
    *,
    key_bin: int = 1,
    n_bins: int | None = None,
    scaling: float | None = None,
    chunk: int = 256,
    head_groups: int = 0,
) -> torch.Tensor:
    """Mean attention mass per key bin over each region's queries, shape (num_regions, heads or head_groups, n_bins).

    ``q`` is (n_q, heads, D) at absolute positions ``q_pos``; ``k`` is (n_k, kv_heads, D) for
    positions ``0..n_k-1``. Keys after a query are masked (causal).
    """
    if q.size(0) != q_pos.numel() or q_pos.numel() != region_ids.numel():
        raise ValueError("q, q_pos and region_ids must have the same length")
    if q.size(1) % k.size(1) != 0:
        raise ValueError(f"heads {q.size(1)} not divisible by kv heads {k.size(1)}")
    k = k[: int(q_pos.max()) + 1]
    needed = num_key_bins(k.size(0), key_bin)
    n_bins = needed if n_bins is None else n_bins
    if n_bins < needed:
        raise ValueError(f"n_bins={n_bins} < {needed} bins needed for {k.size(0)} keys")
    scaling = q.size(-1) ** -0.5 if scaling is None else scaling
    counts = torch.bincount(region_ids, minlength=num_regions).clamp(min=1).float()
    weights = F.one_hot(region_ids, num_regions).float() / counts.unsqueeze(0)
    use_ckpt = torch.is_grad_enabled() and (q.requires_grad or k.requires_grad)
    out = None
    for start in range(0, q.size(0), chunk):
        sl = slice(start, start + chunk)
        args = (q[sl], k, q_pos[sl], weights[sl], key_bin, n_bins, scaling, head_groups)
        part = checkpoint(_pool_chunk, *args, use_reentrant=False) if use_ckpt else _pool_chunk(*args)
        out = part if out is None else out + part
    return out
