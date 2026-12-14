"""Region-pooled representation loss on OPRD's compact last-k hidden states."""

from __future__ import annotations

import torch


def compact_last_k_region_ids(region_ids: torch.Tensor, response_mask: torch.Tensor, width: int) -> torch.Tensor:
    """Region id of each slot in OPRD's (B, width) last-k layout; -1 for padded slots and unassigned tokens."""
    valid_len = response_mask.long().sum(dim=-1)
    k_eff = valid_len.clamp(max=width)
    lower = valid_len - k_eff
    slots = torch.arange(width, device=region_ids.device).unsqueeze(0)
    positions = (lower.unsqueeze(1) + slots).clamp(max=region_ids.size(1) - 1)
    labels = torch.gather(region_ids, 1, positions)
    return torch.where(slots < k_eff.unsqueeze(1), labels, torch.full_like(labels, -1))


def region_means(repr: torch.Tensor, labels: torch.Tensor, num_regions: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean of (B, [L,] T, D) over each region's slots -> (B, [L,] C, D), plus the (B, C) presence mask."""
    one_hot = torch.nn.functional.one_hot(labels.clamp(min=0), num_regions).to(repr.dtype)
    one_hot = one_hot * (labels >= 0).unsqueeze(-1).to(repr.dtype)
    counts = one_hot.sum(dim=1)
    weights = one_hot / counts.clamp(min=1).unsqueeze(1)
    if repr.dim() == 4:
        pooled = torch.einsum("btc,bltd->blcd", weights, repr)
    else:
        pooled = torch.einsum("btc,btd->bcd", weights, repr)
    return pooled, counts > 0


def pooled_rep_loss(student: torch.Tensor, teacher: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """OPRD's (1/d)-scaled MSE between region means, averaged over present regions, layers and samples."""
    num_regions = max(int(labels.max()) + 1, 1)
    pooled_s, present = region_means(student, labels, num_regions)
    pooled_t, _ = region_means(teacher.detach().to(student.dtype), labels, num_regions)
    per_region = ((pooled_s - pooled_t) ** 2).mean(dim=-1)
    if per_region.dim() == 3:
        per_region = per_region.mean(dim=1)
    weight = present.to(per_region.dtype)
    counts = weight.sum(dim=-1)
    per_sample = (per_region * weight).sum(dim=-1) / counts.clamp(min=1)
    has = counts > 0
    loss = per_sample[has].mean() if has.any() else student.sum() * 0.0
    with torch.no_grad():
        cos = torch.nn.functional.cosine_similarity(pooled_s, pooled_t, dim=-1)
        cos = cos.mean(dim=1) if cos.dim() == 3 else cos
        metrics = {
            "rep_pool/loss": loss.item(),
            "rep_pool/cosine_similarity": cos[present].mean().item() if present.any() else 0.0,
            "rep_pool/num_regions": counts.float().mean().item(),
        }
    return loss, metrics
