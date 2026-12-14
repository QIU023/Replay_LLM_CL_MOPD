"""Glue called from OPRD's verl: region ids on the driver, capture and loss on the workers."""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import numpy as np
import torch

from sats_oprd.attention import num_key_bins
from sats_oprd.capture import QKCapture, pool_captured_attention
from sats_oprd.config import SatsConfig, resolve_layers
from sats_oprd.loss import amad_align, region_valid_mask, sats_distillation_loss
from sats_oprd.rep_pool import compact_last_k_region_ids, pooled_rep_loss
from sats_oprd.regions import assign_regions
from sats_oprd.seekr import load_pairs, seekr_attention_loss, select_pairs
from sats_oprd.waad import load_local_heads, waad_regions

REGION_KEY = "sats_region_ids"
TEACHER_REGION_KEY = "sats_region_ids_teacher"
TEACHER_KEY = "teacher_sats_attn"
TEACHER_VREL_KEY = "teacher_sats_vrel"


def attach_regions(batch, tables, cfg: SatsConfig) -> None:
    """Add ``sats_region_ids`` to ``batch.batch`` and the SATS knobs to ``meta_info``."""
    region_ids, _ = assign_regions(
        batch.batch["responses"],
        batch.batch["response_mask"],
        mode="step" if cfg.regions == "waad" else cfg.regions,
        tables=tables,
        positions=cfg.positions,
        last_k=cfg.last_k,
        window=cfg.window,
        min_region_tokens=cfg.min_region_tokens,
        sample_queries=cfg.sample_queries,
        sample_seed=cfg.sample_seed,
    )
    batch.batch[REGION_KEY] = region_ids
    batch.meta_info.update(cfg.to_meta())
    if cfg.loss == "seekr":
        domains = set(batch.non_tensor_batch["domain"].tolist())
        if len(domains) != 1:
            raise ValueError(f"sats_loss=seekr picks heads per domain and needs domain-pure batches, got {sorted(domains)}")
        batch.meta_info["sats_seekr_domain"] = domains.pop()


def actor_config(config, meta_info) -> SatsConfig:
    """The actor's SATS config, with the batch's SEEKR domain from ``meta_info``."""
    cfg = SatsConfig.from_mapping(config)
    domain = meta_info.get("sats_seekr_domain")
    return replace(cfg, seekr_domain=domain) if domain else cfg


def region_extent(region_ids: torch.Tensor, attention_mask: torch.Tensor, key_bin: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-sample number of regions and of key bins (keys from the first real token to the last query)."""
    prompt_len = attention_mask[:, : attention_mask.size(1) - region_ids.size(1)].sum(dim=-1)
    response_pos = torch.arange(region_ids.size(1), device=region_ids.device).expand_as(region_ids)
    last_query = torch.where(region_ids >= 0, response_pos, torch.full_like(response_pos, -1)).max(dim=-1).values
    num_keys = torch.where(last_query >= 0, prompt_len + last_query + 1, torch.zeros_like(prompt_len))
    return region_ids.max(dim=-1).values + 1, num_key_bins(num_keys, key_bin)


def region_starts(region_ids: torch.Tensor) -> torch.Tensor:
    """Positions where a region begins (the first query position or a change of id)."""
    previous = torch.cat([torch.full_like(region_ids[:, :1], -1), region_ids[:, :-1]], dim=1)
    return (region_ids >= 0) & (region_ids != previous)


def adopt_teacher_regions(batch) -> dict[str, float]:
    """Give the student the regions the teacher re-cut (regions=waad); report the share of old region starts kept."""
    if TEACHER_REGION_KEY not in batch.batch.keys():
        return {}
    old = region_starts(batch.batch[REGION_KEY])
    batch.batch[REGION_KEY] = batch.batch.pop(TEACHER_REGION_KEY)
    kept = (old & region_starts(batch.batch[REGION_KEY])).sum() / old.sum().clamp(min=1)
    return {"sats/teacher_regions_kept_starts": float(kept)}


def build_capture(model, cfg: SatsConfig, teacher: bool = False) -> QKCapture:
    """Capture the SATS layers, plus the layers holding WAAD's local heads on the teacher when regions=waad."""
    layers = set(resolve_layers(cfg.layers, _resolve_num_layers(model)))
    if teacher and cfg.regions == "waad":
        layers |= set(_local_heads(cfg))
    return QKCapture(model, sorted(layers), values=cfg.value_relation)


@lru_cache(maxsize=4)
def _cached_local_heads(path: str, share: float) -> dict[int, list[int]]:
    return load_local_heads(path, share)


def _local_heads(cfg: SatsConfig) -> dict[int, list[int]]:
    return _cached_local_heads(cfg.waad_heads, cfg.waad_head_share)


def _resolve_num_layers(model) -> int:
    current = model
    for _ in range(8):
        config = getattr(current, "config", None)
        if config is not None and hasattr(config, "num_hidden_layers"):
            return config.num_hidden_layers
        current = getattr(current, "_fsdp_wrapped_module", None) or getattr(current, "module", None)
        if current is None:
            break
    raise ValueError("could not find num_hidden_layers on the model config")


def _pool(store, capture: QKCapture, micro_batch, region_ids, cfg: SatsConfig, packed: bool, values: bool = False) -> torch.Tensor:
    num_regions, num_bins = region_extent(region_ids, micro_batch["attention_mask"], cfg.key_bin)
    layers = resolve_layers(cfg.layers, capture.num_model_layers)

    def pool(pool_layers):
        return pool_captured_attention(
            store,
            capture,
            micro_batch["attention_mask"],
            micro_batch["response_mask"],
            region_ids,
            num_regions_max=max(int(num_regions.max()), 1),
            n_bins=max(int(num_bins.max()), 1),
            key_bin=cfg.key_bin,
            packed=packed,
            chunk=cfg.chunk,
            layers=pool_layers,
            head_groups=cfg.head_groups,
            values=values,
        )

    if values or cfg.loss != "seekr":
        return pool(layers)
    pairs = load_pairs(cfg.seekr_heads, cfg.seekr_domain)
    missing = sorted({layer for layer, _ in pairs} - set(layers))
    if missing:
        raise ValueError(f"SEEKR heads in layers {missing} are not in sats_layers {cfg.layers!r}")
    pair_layers = sorted({layer for layer, _ in pairs})
    return torch.cat([select_pairs(pool([layer]), [layer], [p for p in pairs if p[0] == layer]) for layer in pair_layers], dim=3)


def pooled_from_capture(capture: QKCapture, micro_batch, cfg: SatsConfig, packed: bool) -> torch.Tensor:
    """Pooled attention padded only to this micro-batch's largest region count and key range."""
    return _pool(capture.take(), capture, micro_batch, micro_batch[REGION_KEY], cfg, packed)


def teacher_pooled(capture: QKCapture, micro_batch, cfg: SatsConfig, packed: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """The regions the teacher pools over (WAAD chunks when regions=waad), its pooled attention and, with value_relation, its pooled value relation."""
    store = capture.take()
    region_ids = micro_batch[REGION_KEY]
    if cfg.regions == "waad":
        region_ids = waad_regions(
            store, capture, _local_heads(cfg), micro_batch["attention_mask"], micro_batch["response_mask"], region_ids,
            window=cfg.waad_window, packed=packed, chunk=cfg.chunk,
        )
    vrel = _pool(store, capture, micro_batch, region_ids, cfg, packed, values=True) if cfg.value_relation else None
    return region_ids, _pool(store, capture, micro_batch, region_ids, cfg, packed), vrel


def teacher_sats(capture: QKCapture, micro_batch, cfg: SatsConfig, packed: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """The regions the teacher pools over (WAAD chunks when regions=waad) and its pooled attention."""
    region_ids, pooled, _ = teacher_pooled(capture, micro_batch, cfg, packed)
    return region_ids, pooled


def teacher_targets(pooled: torch.Tensor, region_ids: torch.Tensor, attention_mask: torch.Tensor, cfg: SatsConfig) -> list:
    """Each sample's pooled teacher attention cut to its own regions and key bins, as float32 arrays, or bfloat16 CPU tensors when sats_target_dtype=bfloat16."""
    num_regions, num_bins = region_extent(region_ids, attention_mask, cfg.key_bin)
    bf16 = cfg.target_dtype == "bfloat16"
    pooled = pooled.to(torch.bfloat16 if bf16 else torch.float32).cpu()
    cut = [pooled[b, :, :c, :, :n].contiguous() for b, (c, n) in enumerate(zip(num_regions.tolist(), num_bins.tolist()))]
    return cut if bf16 else [t.numpy() for t in cut]


def object_array(items: list) -> np.ndarray:
    """1-D object array holding ``items`` as they are (numpy would stack equal-shaped arrays)."""
    out = np.empty(len(items), dtype=object)
    for i, item in enumerate(items):
        out[i] = item
    return out


def restore_order(items: list, batch_idx_list: list[list[int]]) -> list:
    """Undo dynamic batching for a list built micro-batch by micro-batch."""
    flat = [i for idx in batch_idx_list for i in idx]
    restored = [None] * len(flat)
    for item, i in zip(items, flat):
        restored[i] = item
    return restored


def stack_teacher_targets(targets, like: torch.Tensor, own_heads: bool = False) -> torch.Tensor:
    """Zero-pad per-sample teacher targets to the shape, dtype and device of ``like``, keeping the teacher's head count if ``own_heads``."""
    heads = targets[0].shape[2] if own_heads and len(targets) else like.size(3)
    out = like.new_zeros(like.shape[:3] + (heads,) + like.shape[4:])
    if len(targets) and targets[0].shape[0] != like.size(1):
        raise ValueError(f"teacher targets have {targets[0].shape[0]} layers, the student {like.size(1)}; pick sats_layers giving both the same count")
    if len(targets) and targets[0].shape[2] != heads:
        raise ValueError(
            f"teacher targets have {targets[0].shape[2]} heads, the student {heads}; pick a common sats_head_groups or sats_head_align=amad"
        )
    for b, target in enumerate(targets):
        # bfloat16 targets cross to the device before the cast, moving half the bytes over PCIe
        source = target.to(out.device) if isinstance(target, torch.Tensor) else torch.from_numpy(target).to(out)
        out[b, :, : target.shape[1], :, : target.shape[3]] = source
    return out


class StepWeights:
    """Loss weights for one optimizer step: ``coef`` on SATS, or with coef_mode=match the smaller of the step's reference (OPRD or OPD) and SATS magnitudes scaled to the larger."""

    def __init__(self, cfg: SatsConfig):
        self.match = cfg.coef_mode == "match"
        self.coef = cfg.coef
        self.rep_scale = 1.0
        self.sats_coef = cfg.coef
        self._totals = None

    def schedule(self, micro_batches):
        """Yield ``(measuring, micro_batch)``; with coef_mode=match a measuring pass over the step precedes the update pass."""
        if self.match:
            for micro_batch in micro_batches:
                yield True, micro_batch
            self._settle()
        for micro_batch in micro_batches:
            yield False, micro_batch

    def add(self, rep_term: torch.Tensor | None, sats_loss: torch.Tensor, scale: float) -> None:
        """Add one measured micro-batch, weighted by its loss scale."""
        if rep_term is None:
            raise ValueError("sats_coef_mode=match needs the OPRD representation loss or the OPD policy loss in the same update")
        measured = torch.stack([rep_term.detach().double(), sats_loss.detach().double()]) * scale
        self._totals = measured if self._totals is None else self._totals + measured

    def _settle(self) -> None:
        if self._totals is None:
            raise RuntimeError("sats_coef_mode=match measured no micro-batch before the update pass")
        totals, self._totals = self._totals, None
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(totals)
        rep_total, sats_total = totals.abs().clamp_min(1e-30).tolist()
        larger = max(rep_total, sats_total)
        self.rep_scale = larger / rep_total
        self.sats_coef = self.coef * larger / sats_total


def student_loss(capture: QKCapture, micro_batch, cfg: SatsConfig, packed: bool, anchor=None):
    student = pooled_from_capture(capture, micro_batch, cfg, packed)
    amad = cfg.head_align == "amad"
    teacher = stack_teacher_targets(micro_batch[TEACHER_KEY], student.detach().float(), own_heads=amad)
    valid = region_valid_mask(micro_batch[REGION_KEY], student.size(2))
    align_metrics = {}
    if amad:
        student, align_metrics = amad_align(student, teacher, cfg.amad_temperature)
    if cfg.loss == "seekr":
        loss, metrics = seekr_attention_loss(student, teacher, valid, load_pairs(cfg.seekr_heads, cfg.seekr_domain))
    else:
        loss, metrics = sats_distillation_loss(student, teacher, valid, loss_type=cfg.loss)
    metrics.update(align_metrics)
    if anchor is not None:
        # FSDP unshards a unit only once its output receives a gradient; this gives every unit one.
        loss = loss + 0.0 * anchor.float().sum()
    return loss, metrics


def student_vrel_loss(capture: QKCapture, micro_batch, cfg: SatsConfig, packed: bool, anchor=None, keep: bool = False):
    """Value-relation loss against the teacher's pooled maps, with the SATS loss and metrics renamed to ``vrel/``; ``keep`` leaves the capture for the attention loss."""
    student = _pool(capture.take(keep=keep), capture, micro_batch, micro_batch[REGION_KEY], cfg, packed, values=True)
    teacher = stack_teacher_targets(micro_batch[TEACHER_VREL_KEY], student.detach().float())
    loss, metrics = sats_distillation_loss(student, teacher, region_valid_mask(micro_batch[REGION_KEY], student.size(2)), loss_type=cfg.loss)
    if anchor is not None:
        loss = loss + 0.0 * anchor.float().sum()
    return loss, {k.replace("sats/", "vrel/", 1): v for k, v in metrics.items()}


def region_pooled_rep_loss(student_repr, teacher_repr, region_ids, response_mask):
    labels = compact_last_k_region_ids(region_ids, response_mask, student_repr.size(-2))
    return pooled_rep_loss(student_repr, teacher_repr, labels)
