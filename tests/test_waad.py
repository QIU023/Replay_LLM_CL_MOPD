import json

import pytest
import torch

transformers = pytest.importorskip("transformers")

from sats_oprd.capture import QKCapture, query_positions, sample_qk, token_layout  # noqa: E402
from sats_oprd.config import SatsConfig  # noqa: E402
from sats_oprd.integration import REGION_KEY, build_capture, teacher_sats  # noqa: E402
from sats_oprd.waad import head_waad, load_local_heads, waad_regions  # noqa: E402
from test_capture import _tiny_model, _uneven_batch  # noqa: E402

HEADS = {1: [0, 2], 3: [1]}
WINDOW = 3


def _eager_waad(model, ids, q_pos):
    with torch.no_grad():
        attn = model(input_ids=ids.unsqueeze(0), output_attentions=True).attentions
    keys = torch.arange(ids.numel())
    back = (q_pos.unsqueeze(1) - keys.unsqueeze(0)).clamp(min=0, max=WINDOW).float()
    total = torch.zeros(q_pos.numel())
    for layer, heads in HEADS.items():
        for head in heads:
            total += (attn[layer][0, head][q_pos] * back).sum(-1)
    return total / sum(len(h) for h in HEADS.values())


def _ranking(tmp_path):
    path = tmp_path / "ranking.json"
    path.write_text(json.dumps({"ranked_heads": [[1, 0], [3, 1], [1, 2], [0, 0], [2, 3], [3, 0]]}))
    return str(path)


def test_load_local_heads_takes_the_most_local_share(tmp_path):
    assert load_local_heads(_ranking(tmp_path), 0.5) == HEADS


def test_head_waad_matches_eager_attention():
    model = _tiny_model("qwen2").eval()
    input_ids, attention_mask, position_ids, response_mask, region_ids = _uneven_batch()
    capture = QKCapture(model, sorted(HEADS))
    with torch.no_grad(), capture.recording():
        model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids)
    store = capture.take()
    layout = token_layout(attention_mask, packed=False)
    for b, q_pos in enumerate(query_positions(attention_mask, response_mask, region_ids)):
        got = sum(head_waad(*sample_qk(store[layer], capture, layout[b], q_pos), q_pos, heads, capture.scaling, WINDOW, 2)
                  for layer, heads in HEADS.items()) / 3
        want = _eager_waad(model, input_ids[b][attention_mask[b].bool()], q_pos)
        torch.testing.assert_close(got, want, atol=2e-6, rtol=1e-5)


def test_waad_regions_keep_counts_and_start_at_the_highest_waad():
    model = _tiny_model("qwen2").eval()
    input_ids, attention_mask, position_ids, response_mask, region_ids = _uneven_batch()
    capture = QKCapture(model, sorted(HEADS))
    with torch.no_grad(), capture.recording():
        model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids)
    new = waad_regions(capture.take(), capture, HEADS, attention_mask, response_mask, region_ids, window=WINDOW, packed=False, chunk=2)
    for b, q_pos in enumerate(query_positions(attention_mask, response_mask, region_ids)):
        selected = region_ids[b] >= 0
        assert torch.equal(new[b] >= 0, selected)
        ids = new[b][selected]
        assert int(ids.max()) + 1 == int(region_ids[b].max()) + 1
        assert ids[0] == 0 and bool((ids.diff() >= 0).all()) and bool((ids.diff() <= 1).all())
        waad = _eager_waad(model, input_ids[b][attention_mask[b].bool()], q_pos)
        starts = (ids.diff() == 1).nonzero().squeeze(-1) + 1
        k = int(region_ids[b].max())
        assert set(starts.tolist()) == set((torch.topk(waad[1:], k).indices + 1).tolist())


def test_teacher_sats_pools_over_waad_regions(tmp_path):
    model = _tiny_model("qwen2").eval()
    input_ids, attention_mask, position_ids, response_mask, region_ids = _uneven_batch()
    cfg = SatsConfig(key_bin=2, layers="1,3", regions="waad", waad_heads=_ranking(tmp_path), waad_head_share=0.5, waad_window=WINDOW)
    capture = build_capture(model, cfg, teacher=True)
    assert capture.layers == [1, 3]
    assert build_capture(model, SatsConfig(key_bin=2, layers="2", regions="waad", waad_heads=_ranking(tmp_path)), teacher=True).layers == [1, 2, 3]
    mb = {"attention_mask": attention_mask, "response_mask": response_mask, REGION_KEY: region_ids}
    with torch.no_grad(), capture.recording():
        model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids)
    regions, pooled = teacher_sats(capture, mb, cfg, packed=False)
    assert torch.equal(regions >= 0, region_ids >= 0)
    assert pooled.shape[:3] == (2, 2, int(regions.max()) + 1)


def test_waad_regions_need_a_head_ranking():
    with pytest.raises(ValueError):
        SatsConfig(regions="waad")
