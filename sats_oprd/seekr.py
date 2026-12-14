"""SEEKR head-wise attention distillation (He et al., EMNLP 2024) on sampled query rows of the SATS capture."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import torch

from sats_oprd.loss import _kl


@lru_cache(maxsize=8)
def _load_heads(path: str) -> dict:
    return json.loads(Path(path).read_text())["heads"]


def load_pairs(path: str, domain: str) -> list[tuple[int, int]]:
    """Selected (layer, head) pairs for ``domain``, sorted, from a ``seekr_heads.py`` file."""
    heads = _load_heads(path)
    if domain not in heads:
        raise ValueError(f"{path} selects no heads for domain {domain!r}; it has {sorted(heads)}")
    return sorted((int(layer), int(head)) for layer, head in heads[domain])


def head_layers(path: str) -> list[int]:
    """Layers holding a selected head of any domain in a ``seekr_heads.py`` file."""
    return sorted({int(layer) for pairs in _load_heads(path).values() for layer, _ in pairs})


def select_pairs(pooled: torch.Tensor, layers: list[int], pairs: list[tuple[int, int]]) -> torch.Tensor:
    """Rows of ``pairs`` as (B, 1, queries, pairs, keys) from (B, len(layers), queries, heads, keys)."""
    position = {layer: i for i, layer in enumerate(layers)}
    missing = sorted({layer for layer, _ in pairs if layer not in position})
    if missing:
        raise ValueError(f"SEEKR heads in layers {missing} are not captured; captured layers are {layers}")
    layer_idx = torch.tensor([position[layer] for layer, _ in pairs], device=pooled.device)
    head_idx = torch.tensor([head for _, head in pairs], device=pooled.device)
    return pooled[:, layer_idx, :, head_idx, :].permute(1, 2, 0, 3).unsqueeze(1)


def seekr_attention_loss(
    student: torch.Tensor,
    teacher: torch.Tensor,
    valid: torch.Tensor,
    pairs: list[tuple[int, int]],
    eps: float = 1e-8,
) -> tuple[torch.Tensor, dict[str, float]]:
    """KL(teacher || student) per attention row of (B, 1, queries, pairs, keys), averaged over each layer's rows, then over layers."""
    teacher = teacher.detach().to(device=student.device, dtype=student.dtype)
    rows = _kl(teacher[:, 0], student[:, 0], eps)
    weight = valid[:, :, None].to(rows.dtype).expand_as(rows)
    pair_layer = torch.tensor([layer for layer, _ in pairs], device=rows.device)
    layer_of_pair = (pair_layer[:, None] == pair_layer.unique()[None, :]).to(rows.dtype)
    totals = torch.einsum("bqp,pl->l", rows * weight, layer_of_pair)
    counts = torch.einsum("bqp,pl->l", weight, layer_of_pair)
    present = counts > 0
    loss = (totals[present] / counts[present]).mean() if present.any() else student.sum() * 0.0
    with torch.no_grad():
        s, t = student[:, 0], teacher[:, 0]
        mid = 0.5 * (s + t)
        js = 0.5 * _kl(s, mid, eps) + 0.5 * _kl(t, mid, eps)
        metrics = {
            "seekr/loss": loss.item(),
            "seekr/num_queries": valid.sum(dim=-1).float().mean().item(),
            "seekr/js": (js * weight).sum().item() / max(weight.sum().item(), 1.0),
        }
    return loss, metrics


def select_heads(importance: torch.Tensor, layer_budget: int, head_budget: int) -> list[tuple[int, int]]:
    """SEEKR's selection: the ``layer_budget`` layers of largest summed importance, then the ``head_budget`` largest (layer, head) cells inside them."""
    layers = importance.sum(dim=1).topk(layer_budget).indices.sort().values
    cells = importance[layers].flatten().topk(head_budget).indices
    heads = importance.size(1)
    return sorted((int(layers[i // heads]), int(i % heads)) for i in cells.tolist())
