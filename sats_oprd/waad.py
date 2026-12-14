"""WAAD chunk regions: windowed average attention distance over the teacher's most local heads."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from sats_oprd.capture import QKCapture, query_positions, sample_qk, token_layout

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_local_heads(path: str, share: float) -> dict[int, list[int]]:
    """The ``share`` most local heads of a head ranking such as ``data/latent_mopd/waad/head_ranking.json``, by layer."""
    file = Path(path) if Path(path).is_absolute() else REPO_ROOT / path
    ranking = json.loads(file.read_text())["ranked_heads"]
    by_layer: dict[int, list[int]] = {}
    for layer, head in ranking[: max(1, round(share * len(ranking)))]:
        by_layer.setdefault(int(layer), []).append(int(head))
    return {layer: sorted(heads) for layer, heads in sorted(by_layer.items())}


def head_waad(q, k, q_pos, heads, scaling: float, window: int, chunk: int) -> torch.Tensor:
    """Sum over ``heads`` of each query's attention-weighted backward distance, clipped at ``window``."""
    group = q.size(1) // k.size(1)
    head_idx = torch.tensor(heads, device=q.device)
    q_sel = q[:, head_idx].float()
    k_sel = k[:, head_idx // group].float()
    key_pos = torch.arange(k.size(0), device=q.device)
    total = torch.zeros(q.size(0), device=q.device)
    for start in range(0, q.size(0), chunk):
        sl = slice(start, start + chunk)
        back = q_pos[sl].unsqueeze(1) - key_pos.unsqueeze(0)
        logits = torch.einsum("nhd,khd->nhk", q_sel[sl], k_sel) * scaling
        probs = logits.masked_fill((back < 0).unsqueeze(1), float("-inf")).softmax(-1)
        total[sl] = (probs * back.clamp(min=0, max=window).unsqueeze(1).float()).sum(-1).sum(-1)
    return total


def waad_regions(
    store: dict[int, dict],
    capture: QKCapture,
    heads_by_layer: dict[int, list[int]],
    attention_mask: torch.Tensor,
    response_mask: torch.Tensor,
    region_ids: torch.Tensor,
    *,
    window: int,
    packed: bool,
    chunk: int = 256,
) -> torch.Tensor:
    """Re-cut each sample's queried span into as many chunks as it has regions, starting chunks at the highest WAAD."""
    layout = token_layout(attention_mask, packed)
    positions = query_positions(attention_mask, response_mask, region_ids)
    num_heads = sum(len(heads) for heads in heads_by_layer.values())
    out = torch.full_like(region_ids, -1)
    with torch.no_grad():
        for b, q_pos in enumerate(positions):
            if q_pos.numel() == 0:
                continue
            waad = None
            for layer, heads in heads_by_layer.items():
                q, k = sample_qk(store[layer], capture, layout[b], q_pos)
                part = head_waad(q, k, q_pos.to(q.device), heads, capture.scaling, window, chunk)
                waad = part if waad is None else waad + part
            waad = waad / num_heads
            starts = torch.zeros(q_pos.numel(), dtype=torch.bool, device=waad.device)
            starts[0] = True
            num_regions = int(region_ids[b].max()) + 1
            if num_regions > 1 and q_pos.numel() > 1:
                starts[torch.topk(waad[1:], min(num_regions - 1, q_pos.numel() - 1)).indices + 1] = True
            out[b, region_ids[b] >= 0] = (torch.cumsum(starts.long(), 0) - 1).to(out.device)
    return out
