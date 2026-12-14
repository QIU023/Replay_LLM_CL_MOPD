"""SATS self-attention transfer loss on region-pooled attention."""

from __future__ import annotations

import torch
import torch.nn.functional as F

SATS_LOSS_TYPES = ("mse", "kl", "seekr")
HEAD_ALIGNS = ("index", "amad")


def region_valid_mask(region_ids: torch.Tensor, num_regions_max: int) -> torch.Tensor:
    """(B, num_regions_max) mask of the regions present in each sample."""
    num_regions = (region_ids.max(dim=-1).values + 1).clamp(min=0)
    return torch.arange(num_regions_max, device=region_ids.device).unsqueeze(0) < num_regions.unsqueeze(1)


def _kl(p: torch.Tensor, q: torch.Tensor, eps: float) -> torch.Tensor:
    return (p * (p.clamp_min(eps).log() - q.clamp_min(eps).log())).sum(dim=-1)


def amad_align(student: torch.Tensor, teacher: torch.Tensor, temperature: float = 1.0) -> tuple[torch.Tensor, dict[str, float]]:
    """Student heads mixed for each teacher head by the softmax of their cosine similarities over ``temperature`` (AMAD at 1), shaped like ``teacher``."""
    t = F.normalize(teacher.detach().to(student.dtype).transpose(2, 3).flatten(3), dim=-1)
    s = F.normalize(student.transpose(2, 3).flatten(3), dim=-1)
    weights = (torch.einsum("blin,bljn->blij", t, s) / temperature).softmax(dim=-1)
    with torch.no_grad():
        present = t.abs().sum(dim=-1) > 0
        entropy = -(weights * weights.clamp_min(1e-12).log()).sum(dim=-1)
        metrics = {
            "sats/amad_weight_max": weights.max(dim=-1).values[present].mean().item() if present.any() else 0.0,
            "sats/amad_heads_effective": entropy.exp()[present].mean().item() if present.any() else 0.0,
        }
    return torch.einsum("blij,blrjk->blrik", weights, student), metrics


def sats_distillation_loss(
    student: torch.Tensor,
    teacher: torch.Tensor,
    valid: torch.Tensor,
    *,
    loss_type: str = "mse",
    eps: float = 1e-8,
) -> tuple[torch.Tensor, dict[str, float]]:
    """SATS Eq. 2 over (B, layers, regions, heads, bins): layers concatenated, mean over heads and regions."""
    if loss_type not in ("mse", "kl"):
        raise ValueError(f"loss_type must be mse or kl, got {loss_type!r}")
    teacher = teacher.detach().to(device=student.device, dtype=student.dtype)
    if loss_type == "mse":
        # layer by layer: the whole squared difference would be one more tensor the size of the pooled attention
        per_layer = torch.stack([((s - t) ** 2).sum(dim=-1) for s, t in zip(student.unbind(1), teacher.unbind(1))], dim=1)
    else:
        per_layer = _kl(teacher, student, eps)
    per_region = per_layer.sum(dim=1).mean(dim=-1)
    weight = valid.to(per_region.dtype)
    counts = weight.sum(dim=-1)
    per_sample = (per_region * weight).sum(dim=-1) / counts.clamp(min=1)
    has_regions = counts > 0
    loss = per_sample[has_regions].mean() if has_regions.any() else student.sum() * 0.0

    with torch.no_grad():
        metrics = {"sats/loss": loss.item(), "sats/num_regions": counts.float().mean().item()}
        js_sum = js_count = 0.0
        for i in range(student.size(1)):
            s, t = student[:, i], teacher[:, i]
            mid = 0.5 * (s + t)
            js = 0.5 * _kl(s, mid, eps) + 0.5 * _kl(t, mid, eps)
            cell = valid[:, :, None].expand_as(js)
            js_sum += float(js[cell].sum())
            js_count += int(cell.sum())
            del mid, js
            layer_mse = ((s - t) ** 2).sum(dim=-1)
            metrics[f"sats/mse_layer{i}"] = layer_mse[cell].mean().item() if cell.any() else 0.0
        metrics["sats/js"] = js_sum / js_count if js_count else 0.0
    return loss, metrics
