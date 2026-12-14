import os

import pytest
import torch

from sats_oprd.config import SatsConfig, resolve_layers
from sats_oprd.regions import TOKEN_CLASSES, assign_regions, build_vocab_tables, select_query_positions

BREAK = 5


def _tables(vocab_size=20):
    step_break = torch.zeros(vocab_size, dtype=torch.bool)
    step_break[BREAK] = True
    token_class = torch.arange(vocab_size) % 3
    return {"step_break": step_break, "token_class": token_class}


def _batch():
    responses = torch.tensor(
        [
            [1, 2, BREAK, 3, 4, BREAK, 6, 7, 0, 0],
            [8, BREAK, 9, 1, 2, 3, 4, 6, 7, 1],
        ]
    )
    response_mask = torch.tensor([[1] * 8 + [0] * 2, [1] * 10])
    return responses, response_mask


def test_select_last_k_counts_from_last_valid_token():
    _, response_mask = _batch()
    selected = select_query_positions(response_mask, "last_k", 3)
    assert selected[0].nonzero().squeeze(-1).tolist() == [5, 6, 7]
    assert selected[1].nonzero().squeeze(-1).tolist() == [7, 8, 9]
    assert torch.equal(select_query_positions(response_mask, "all", 3), response_mask.bool())


def test_step_regions_break_token_closes_its_step():
    responses, response_mask = _batch()
    region_ids, num_regions = assign_regions(
        responses, response_mask, mode="step", tables=_tables(), positions="all"
    )
    assert region_ids[0].tolist() == [0, 0, 0, 1, 1, 1, 2, 2, -1, -1]
    assert region_ids[1].tolist() == [0, 0, 1, 1, 1, 1, 1, 1, 1, 1]
    assert num_regions.tolist() == [3, 2]


def test_step_regions_are_compacted_inside_last_k():
    responses, response_mask = _batch()
    region_ids, num_regions = assign_regions(
        responses, response_mask, mode="step", tables=_tables(), positions="last_k", last_k=4
    )
    assert region_ids[0].tolist() == [-1, -1, -1, -1, 0, 0, 1, 1, -1, -1]
    assert num_regions.tolist() == [2, 1]


def test_sampled_last_k_draws_single_positions_inside_the_window():
    responses, response_mask = _batch()
    window = select_query_positions(response_mask, "last_k", 6)
    region_ids, num_regions = assign_regions(responses, response_mask, mode="sampled_last_k", last_k=6, sample_queries=4, sample_seed=2)
    assert num_regions.tolist() == [4, 4]
    for b in range(2):
        picked = region_ids[b] >= 0
        assert window[b][picked].all() and region_ids[b][picked].tolist() == [0, 1, 2, 3]
    assert torch.equal(region_ids, assign_regions(responses, response_mask, mode="sampled_last_k", last_k=6, sample_queries=4, sample_seed=2)[0])
    all_ids, all_num = assign_regions(responses, response_mask, mode="sampled_last_k", last_k=3, sample_queries=50)
    assert torch.equal(all_ids >= 0, select_query_positions(response_mask, "last_k", 3)) and all_num.tolist() == [3, 3]


def test_min_region_tokens_drops_small_regions():
    responses, response_mask = _batch()
    region_ids, num_regions = assign_regions(
        responses, response_mask, mode="step", tables=_tables(), positions="all", min_region_tokens=3
    )
    assert region_ids[0].tolist() == [0, 0, 0, 1, 1, 1, -1, -1, -1, -1]
    assert region_ids[1].tolist() == [-1, -1, 0, 0, 0, 0, 0, 0, 0, 0]
    assert num_regions.tolist() == [2, 1]


def test_token_class_window_global_and_token_modes():
    responses, response_mask = _batch()
    tables = _tables()
    ids, _ = assign_regions(responses, response_mask, mode="token_class", tables=tables, positions="all")
    raw = tables["token_class"][responses[0, :8]]
    assert torch.equal(ids[0, :8], torch.unique(raw, return_inverse=True)[1])
    ids, n = assign_regions(responses, response_mask, mode="window", window=3, positions="last_k", last_k=5)
    assert ids[0].tolist() == [-1, -1, -1, 0, 0, 0, 1, 1, -1, -1]
    ids, n = assign_regions(responses, response_mask, mode="global", positions="all")
    assert n.tolist() == [1, 1] and ids[0, :8].eq(0).all()
    ids, n = assign_regions(responses, response_mask, mode="token", positions="last_k", last_k=2)
    assert ids[1].tolist() == [-1] * 8 + [0, 1] and n.tolist() == [2, 2]


def test_resolve_layers_matches_sats_block_ends():
    assert resolve_layers("quartiles", 28) == [6, 13, 20, 27]
    assert resolve_layers("quartiles:2", 28) == [20, 27]
    assert resolve_layers("last", 28) == [27]
    assert resolve_layers("3,7", 28) == [3, 7]
    assert len(resolve_layers("all", 28)) == 28
    with pytest.raises(ValueError):
        resolve_layers("30", 28)


def test_config_from_mapping_casts_and_validates():
    cfg = SatsConfig.from_mapping({"sats_coef": "2.5", "sats_last_k": "64", "sats_regions": "window"})
    assert cfg.coef == 2.5 and cfg.last_k == 64 and cfg.regions == "window"
    with pytest.raises(ValueError):
        SatsConfig(regions="pixels")


R1_TOKENIZER = os.environ.get(
    "SATS_TOKENIZER", os.path.join(os.path.dirname(__file__), "..", "models", "DeepSeek-R1-Distill-Qwen-1.5B")
)


@pytest.mark.skipif(not os.path.isdir(R1_TOKENIZER), reason="R1-distill tokenizer not downloaded")
def test_vocab_tables_on_r1_tokenizer():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(R1_TOKENIZER)
    tables = build_vocab_tables(tokenizer)
    text = "Let x = 12.\n\nThen 2x = 24.</think>\n\nAnswer"
    ids = torch.tensor(tokenizer(text, add_special_tokens=False)["input_ids"])
    pieces = [tokenizer.decode([i]) for i in ids.tolist()]
    breaks = [p for p, b in zip(pieces, tables["step_break"][ids].tolist()) if b]
    assert all("\n\n" in p or p.strip() == "</think>" for p in breaks) and len(breaks) >= 2
    classes = {p: TOKEN_CLASSES[c] for p, c in zip(pieces, tables["token_class"][ids].tolist())}
    assert classes["1"] == classes["2"] == "number"
    think_id = tokenizer.convert_tokens_to_ids("</think>")
    assert TOKEN_CLASSES[int(tables["token_class"][think_id])] == "special"


def test_ids_past_the_tokenizer_are_not_breaks():
    tables = _tables(vocab_size=10)
    responses = torch.tensor([[1, 12, BREAK, 15, 2]])
    mask = torch.ones_like(responses)
    step_ids, num = assign_regions(responses, mask, mode="step", tables=tables, positions="all", last_k=5)
    assert step_ids[0].tolist() == [0, 0, 0, 1, 1]
    class_ids, _ = assign_regions(responses, mask, mode="token_class", tables=tables, positions="all", last_k=5)
    assert class_ids.min() >= 0 and int(num[0]) == 2
