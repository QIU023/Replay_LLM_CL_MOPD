"""Capture queries, keys and rotary tables of selected decoder layers with module hooks."""

from __future__ import annotations

import re
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import nn

from sats_oprd.attention import apply_rope, region_pooled_attention

_LAYER_ATTN = re.compile(r"(?:^|\.)layers\.(\d+)\.self_attn$")
_WRAPPER_SEGMENTS = ("_fsdp_wrapped_module.", "_checkpoint_wrapped_module.", "_orig_mod.")


def find_attention_modules(model: nn.Module) -> dict[int, nn.Module]:
    """Map decoder layer index to its ``self_attn`` module, looking through FSDP/checkpoint wrappers."""
    found = {}
    for name, module in model.named_modules():
        for segment in _WRAPPER_SEGMENTS:
            name = name.replace(segment, "")
        match = _LAYER_ATTN.search(name)
        if match:
            found[int(match.group(1))] = module
    return found


class QKCapture:
    """Record q/k projections and rotary cos/sin of ``layers`` (and v projections if ``values``) during forwards run under ``recording()``."""

    def __init__(self, model: nn.Module, layers: list[int], values: bool = False):
        attn_modules = find_attention_modules(model)
        missing = [i for i in layers if i not in attn_modules]
        if missing:
            raise ValueError(f"no self_attn module for layers {missing}; found {sorted(attn_modules)}")
        config = attn_modules[layers[0]].config
        if getattr(config, "use_sliding_window", False):
            raise ValueError("region-pooled attention assumes full causal attention (no sliding window)")
        if getattr(config, "partial_rotary_factor", 1.0) != 1.0:
            raise ValueError("region-pooled attention assumes full rotary embeddings")
        self.layers = list(layers)
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = attn_modules[layers[0]].head_dim
        self.scaling = attn_modules[layers[0]].scaling
        self.num_model_layers = config.num_hidden_layers
        self.values = values
        self._recording = False
        self._store: dict[int, dict] = {}
        self._handles = []
        for layer in self.layers:
            attn = attn_modules[layer]
            q_module = attn.q_norm if getattr(attn, "q_norm", None) is not None else attn.q_proj
            k_module = attn.k_norm if getattr(attn, "k_norm", None) is not None else attn.k_proj
            self._handles.append(attn.register_forward_pre_hook(self._rope_hook(layer), with_kwargs=True))
            self._handles.append(q_module.register_forward_hook(self._state_hook(layer, "q")))
            self._handles.append(k_module.register_forward_hook(self._state_hook(layer, "k")))
            if values:
                self._handles.append(attn.v_proj.register_forward_hook(self._state_hook(layer, "v")))

    def _state_hook(self, layer, key):
        def hook(module, args, output):
            if self._recording:
                self._store[layer][key] = output

        return hook

    def _rope_hook(self, layer):
        def hook(module, args, kwargs):
            if self._recording:
                rope = kwargs.get("position_embeddings")
                if rope is None and len(args) > 1:
                    rope = args[1]
                self._store[layer]["rope"] = rope

        return hook

    @contextmanager
    def recording(self):
        self._store = {layer: {} for layer in self.layers}
        self._recording = True
        try:
            yield self
        finally:
            self._recording = False

    def has_data(self) -> bool:
        return all(len(self._store.get(layer, {})) == 3 + self.values for layer in self.layers)

    def take(self, keep: bool = False) -> dict[int, dict]:
        """The recorded forward; ``keep`` leaves it in place for another reader."""
        if not self.has_data():
            raise RuntimeError("QKCapture holds no complete forward; run the model under recording()")
        store = self._store
        if not keep:
            self._store = {}
        return store

    def remove(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


def token_layout(attention_mask: torch.Tensor, packed: bool) -> list[torch.Tensor]:
    """Per-sample indices of valid tokens into the forward's flattened token axis, in order."""
    batch_size, seqlen = attention_mask.shape
    valid = attention_mask.bool()
    if packed:
        lengths = valid.sum(dim=-1)
        starts = torch.cumsum(lengths, dim=0) - lengths
        return [
            torch.arange(int(s), int(s) + int(n), device=attention_mask.device)
            for s, n in zip(starts, lengths)
        ]
    return [b * seqlen + torch.nonzero(valid[b]).squeeze(-1) for b in range(batch_size)]


def sample_qk(entry: dict, capture: "QKCapture", idx: torch.Tensor, q_pos: torch.Tensor):
    """RoPE'd queries at ``q_pos`` and keys from the first token to the last query, for one sample of one layer."""
    cos, sin = entry["rope"]
    q_all = entry["q"].reshape(-1, capture.num_heads, capture.head_dim)
    k_all = entry["k"].reshape(-1, capture.num_kv_heads, capture.head_dim)
    cos = cos.reshape(-1, cos.size(-1))
    sin = sin.reshape(-1, sin.size(-1))
    q_idx = idx[q_pos]
    k_idx = idx[: int(q_pos.max()) + 1]
    return apply_rope(q_all[q_idx], cos[q_idx], sin[q_idx]), apply_rope(k_all[k_idx], cos[k_idx], sin[k_idx])


def sample_vv(entry: dict, capture: "QKCapture", idx: torch.Tensor, q_pos: torch.Tensor):
    """Values at ``q_pos`` and values from the first token to the last query, per KV head, for one sample of one layer."""
    v_all = entry["v"].reshape(-1, capture.num_kv_heads, capture.head_dim)
    return v_all[idx[q_pos]], v_all[idx[: int(q_pos.max()) + 1]]


def query_positions(attention_mask: torch.Tensor, response_mask: torch.Tensor, region_ids: torch.Tensor):
    """Per-sample positions (in valid-token order) of the response tokens that carry a region id."""
    prompt_len = attention_mask[:, : attention_mask.size(1) - response_mask.size(1)].sum(dim=-1)
    return [prompt_len[b] + torch.nonzero(region_ids[b] >= 0).squeeze(-1) for b in range(region_ids.size(0))]


def pool_captured_attention(
    store: dict[int, dict],
    capture: QKCapture,
    attention_mask: torch.Tensor,
    response_mask: torch.Tensor,
    region_ids: torch.Tensor,
    *,
    num_regions_max: int,
    n_bins: int,
    key_bin: int,
    packed: bool,
    chunk: int = 256,
    layers: list[int] | None = None,
    head_groups: int = 0,
    values: bool = False,
) -> torch.Tensor:
    """Region-pooled attention (B, layers, num_regions_max, heads or head_groups, n_bins) from one captured forward; with ``values`` the value relation softmax(v v^T / sqrt(d)) per KV head instead."""
    layout = token_layout(attention_mask, packed)
    positions = query_positions(attention_mask, response_mask, region_ids)
    per_layer = []
    for layer in capture.layers if layers is None else layers:
        samples = []
        for b, q_pos in enumerate(positions):
            if q_pos.numel() == 0:
                heads = capture.num_kv_heads if values else head_groups or capture.num_heads
                samples.append(store[layer]["q"].new_zeros(num_regions_max, heads, n_bins, dtype=torch.float32))
                continue
            q, k = (sample_vv if values else sample_qk)(store[layer], capture, layout[b], q_pos)
            sample_regions = region_ids[b][region_ids[b] >= 0]
            num_regions = int(sample_regions.max()) + 1
            pooled = region_pooled_attention(
                q,
                k,
                q_pos,
                sample_regions,
                num_regions,
                key_bin=key_bin,
                n_bins=n_bins,
                scaling=capture.head_dim**-0.5 if values else capture.scaling,
                chunk=chunk,
                head_groups=0 if values else head_groups,
            )
            samples.append(F.pad(pooled, (0, 0, 0, 0, 0, num_regions_max - num_regions)))
        per_layer.append(torch.stack(samples))
    return torch.stack(per_layer, dim=1)
