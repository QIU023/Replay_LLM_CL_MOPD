"""Query regions for class-specific region pooling on LLM rollouts."""

from __future__ import annotations

import torch

REGION_MODES = ("step", "token_class", "window", "global", "token", "sampled", "sampled_last_k")
QUERY_POSITIONS = ("last_k", "all")
TOKEN_CLASSES = ("word", "number", "math", "punct", "special")
_MATH_CHARS = set("\\^_{}=+-*/<>|()[]$%!")


def classify_token_text(text: str, is_special: bool) -> int:
    """Map a decoded token to an index into ``TOKEN_CLASSES``."""
    if is_special:
        return TOKEN_CLASSES.index("special")
    if any(ch.isdigit() for ch in text):
        return TOKEN_CLASSES.index("number")
    if any(ch in _MATH_CHARS for ch in text):
        return TOKEN_CLASSES.index("math")
    if any(ch.isalpha() for ch in text):
        return TOKEN_CLASSES.index("word")
    return TOKEN_CLASSES.index("punct")


def build_vocab_tables(tokenizer) -> dict[str, torch.Tensor]:
    """Per-token-id lookup tables: ``step_break`` (bool) and ``token_class`` (long)."""
    vocab_size = len(tokenizer)
    special_ids = set(tokenizer.all_special_ids)
    special_ids.update(getattr(tokenizer, "added_tokens_decoder", {}).keys())
    step_break = torch.zeros(vocab_size, dtype=torch.bool)
    token_class = torch.zeros(vocab_size, dtype=torch.long)
    for token_id in range(vocab_size):
        text = tokenizer.decode([token_id])
        is_special = token_id in special_ids
        step_break[token_id] = "\n\n" in text or text.strip() == "</think>"
        token_class[token_id] = classify_token_text(text, is_special)
    return {"step_break": step_break, "token_class": token_class}


def select_query_positions(response_mask: torch.Tensor, positions: str, last_k: int) -> torch.Tensor:
    """Boolean (B, T) mask of the response positions used as queries."""
    if positions not in QUERY_POSITIONS:
        raise ValueError(f"positions must be one of {QUERY_POSITIONS}, got {positions!r}")
    valid = response_mask.bool()
    if positions == "all":
        return valid
    rank_from_end = valid.long().flip(-1).cumsum(-1).flip(-1)
    return valid & (rank_from_end <= last_k)


def _lookup(table: torch.Tensor, ids: torch.Tensor, fill) -> torch.Tensor:
    """Per-token table value; ids past the tokenizer (padded embedding rows the sampler can emit) get ``fill``."""
    table = table.to(ids.device)
    values = table[ids.clamp(max=table.numel() - 1)]
    return torch.where(ids < table.numel(), values, torch.full_like(values, fill))


def _raw_region_ids(responses, selected, mode, tables, window):
    if mode == "step":
        breaks = _lookup(tables["step_break"], responses, False).long()
        return torch.cumsum(breaks, dim=-1) - breaks
    if mode == "token_class":
        return _lookup(tables["token_class"], responses, TOKEN_CLASSES.index("special"))
    span_index = torch.cumsum(selected.long(), dim=-1) - 1
    if mode == "window":
        return span_index // window
    if mode == "global":
        return torch.zeros_like(responses)
    return span_index


def sample_regions(responses: torch.Tensor, response_mask: torch.Tensor, queries: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """One region per response position for ``queries`` positions per sample drawn uniformly without replacement, seeded by ``seed`` and the sample's tokens."""
    region_ids = torch.full_like(responses, -1, dtype=torch.long)
    num_regions = torch.zeros(responses.size(0), dtype=torch.long, device=responses.device)
    for b in range(responses.size(0)):
        pos = torch.nonzero(response_mask[b].bool()).squeeze(-1)
        if pos.numel() == 0:
            continue
        gen = torch.Generator().manual_seed(seed * 1_000_003 + int(responses[b][pos].sum()) + pos.numel())
        pick = torch.randperm(pos.numel(), generator=gen)[:queries].sort().values.to(pos.device)
        region_ids[b, pos[pick]] = torch.arange(pick.numel(), device=responses.device)
        num_regions[b] = pick.numel()
    return region_ids, num_regions


def assign_regions(
    responses: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    mode: str,
    tables: dict[str, torch.Tensor] | None = None,
    positions: str = "last_k",
    last_k: int = 2000,
    window: int = 64,
    min_region_tokens: int = 1,
    sample_queries: int = 100,
    sample_seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(region_ids, num_regions)``: (B, T) ids in ``[0, num_regions[b])``, -1 off-query."""
    if mode not in REGION_MODES:
        raise ValueError(f"mode must be one of {REGION_MODES}, got {mode!r}")
    if mode == "sampled":
        return sample_regions(responses, response_mask, sample_queries, sample_seed)
    if mode == "sampled_last_k":
        return sample_regions(responses, select_query_positions(response_mask, positions, last_k).long(), sample_queries, sample_seed)
    if mode in ("step", "token_class") and tables is None:
        raise ValueError(f"mode {mode!r} needs vocab tables from build_vocab_tables")
    selected = select_query_positions(response_mask, positions, last_k)
    raw = _raw_region_ids(responses, selected, mode, tables, window)
    region_ids = torch.full_like(responses, -1, dtype=torch.long)
    num_regions = torch.zeros(responses.size(0), dtype=torch.long, device=responses.device)
    for b in range(responses.size(0)):
        sel = selected[b]
        if not sel.any():
            continue
        values, inverse, counts = torch.unique(raw[b][sel], return_inverse=True, return_counts=True)
        keep = counts >= min_region_tokens
        remap = torch.cumsum(keep.long(), dim=0) - 1
        remap[~keep] = -1
        region_ids[b, sel] = remap[inverse]
        num_regions[b] = int(keep.sum())
    return region_ids, num_regions
