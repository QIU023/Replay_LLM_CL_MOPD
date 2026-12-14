import pytest
import torch

transformers = pytest.importorskip("transformers")

from sats_oprd.capture import QKCapture, pool_captured_attention, token_layout  # noqa: E402
from sats_oprd.loss import region_valid_mask, sats_distillation_loss  # noqa: E402

LAYERS = [1, 3]
KEY_BIN = 2


def _tiny_model(kind, seed=0):
    torch.manual_seed(seed)
    common = dict(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    if kind == "qwen2":
        config = transformers.Qwen2Config(**common)
        model = transformers.Qwen2ForCausalLM(config)
    else:
        config = transformers.Qwen3Config(head_dim=16, **common)
        model = transformers.Qwen3ForCausalLM(config)
    model.config._attn_implementation = "eager"
    return model.float()


def _verl_batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    prompt_lens, resp_lens, max_prompt, max_resp = [3, 5], [7, 5], 5, 8
    input_ids, attention_mask = [], []
    for p, r in zip(prompt_lens, resp_lens):
        prompt = [0] * (max_prompt - p) + torch.randint(1, 97, (p,), generator=g).tolist()
        resp = torch.randint(1, 97, (r,), generator=g).tolist() + [0] * (max_resp - r)
        input_ids.append(prompt + resp)
        attention_mask.append([0] * (max_prompt - p) + [1] * (p + r) + [0] * (max_resp - r))
    input_ids = torch.tensor(input_ids)
    attention_mask = torch.tensor(attention_mask)
    position_ids = (attention_mask.cumsum(-1) - 1).clamp(min=0)
    response_mask = attention_mask[:, max_prompt:]
    region_ids = torch.tensor([[0, 0, 1, 1, 1, 2, 2, -1], [-1, 0, 0, 1, 1, -1, -1, -1]])
    return input_ids, attention_mask, position_ids, response_mask, region_ids


def _reference(model, input_ids, attention_mask, response_mask, region_ids, num_regions_max, n_bins):
    max_prompt = input_ids.size(1) - response_mask.size(1)
    out = torch.zeros(input_ids.size(0), len(LAYERS), num_regions_max, 4, n_bins, dtype=torch.float64)
    for b in range(input_ids.size(0)):
        valid = attention_mask[b].bool()
        ids = input_ids[b][valid].unsqueeze(0)
        with torch.no_grad():
            attn = model(input_ids=ids, output_attentions=True).attentions
        prompt_len = int(attention_mask[b, :max_prompt].sum())
        selected = (region_ids[b] >= 0).nonzero().squeeze(-1)
        q_pos = prompt_len + selected
        regions = region_ids[b][selected]
        for li, layer in enumerate(LAYERS):
            rows = attn[layer][0][:, q_pos, :].permute(1, 0, 2).double()
            rows = torch.nn.functional.pad(rows, (0, n_bins * KEY_BIN - rows.size(-1)))
            binned = rows.view(rows.size(0), rows.size(1), n_bins, KEY_BIN).sum(-1)
            for c in range(int(regions.max()) + 1):
                out[b, li, c] = binned[regions == c].mean(0)
    return out


@pytest.mark.parametrize("kind", ["qwen2", "qwen3"])
def test_padded_capture_matches_eager_attentions(kind):
    model = _tiny_model(kind).eval()
    input_ids, attention_mask, position_ids, response_mask, region_ids = _verl_batch()
    num_regions_max, n_bins = 3, 7
    capture = QKCapture(model, LAYERS)
    with torch.no_grad(), capture.recording():
        model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids)
    got = pool_captured_attention(
        capture.take(), capture, attention_mask, response_mask, region_ids,
        num_regions_max=num_regions_max, n_bins=n_bins, key_bin=KEY_BIN, packed=False,
    )
    want = _reference(model, input_ids, attention_mask, response_mask, region_ids, num_regions_max, n_bins)
    torch.testing.assert_close(got.double(), want, atol=2e-5, rtol=1e-4)


def test_packed_capture_matches_padded_for_single_sequence():
    model = _tiny_model("qwen2").eval()
    input_ids, attention_mask, position_ids, response_mask, region_ids = _verl_batch()
    sl = slice(1, 2)
    capture = QKCapture(model, LAYERS)
    kwargs = dict(num_regions_max=2, n_bins=7, key_bin=KEY_BIN)
    with torch.no_grad(), capture.recording():
        model(input_ids=input_ids[sl], attention_mask=attention_mask[sl], position_ids=position_ids[sl])
    padded = pool_captured_attention(
        capture.take(), capture, attention_mask[sl], response_mask[sl], region_ids[sl], packed=False, **kwargs
    )
    valid = attention_mask[sl].bool()
    with torch.no_grad(), capture.recording():
        model(input_ids=input_ids[sl][valid].unsqueeze(0), position_ids=position_ids[sl][valid].unsqueeze(0))
    packed = pool_captured_attention(
        capture.take(), capture, attention_mask[sl], response_mask[sl], region_ids[sl], packed=True, **kwargs
    )
    torch.testing.assert_close(packed, padded, atol=2e-5, rtol=1e-4)


def test_token_layout_packed_and_padded():
    attention_mask = torch.tensor([[0, 1, 1, 0], [1, 1, 1, 1]])
    assert [t.tolist() for t in token_layout(attention_mask, packed=True)] == [[0, 1], [2, 3, 4, 5]]
    assert [t.tolist() for t in token_layout(attention_mask, packed=False)] == [[1, 2], [4, 5, 6, 7]]


def _grad_after_sats_loss(checkpointing):
    model = _tiny_model("qwen2", seed=3)
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    input_ids, attention_mask, position_ids, response_mask, region_ids = _verl_batch()
    teacher = torch.rand(2, len(LAYERS), 3, 4, 7, generator=torch.Generator().manual_seed(5)).softmax(-1)
    capture = QKCapture(model, LAYERS)
    with capture.recording():
        model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids)
    student = pool_captured_attention(
        capture.take(), capture, attention_mask, response_mask, region_ids,
        num_regions_max=3, n_bins=7, key_bin=KEY_BIN, packed=False,
    )
    loss, _ = sats_distillation_loss(student, teacher, region_valid_mask(region_ids, 3))
    loss.backward()
    assert not capture.has_data()
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def test_gradients_identical_with_gradient_checkpointing():
    plain = _grad_after_sats_loss(checkpointing=False)
    ckpt = _grad_after_sats_loss(checkpointing=True)
    assert plain.keys() == ckpt.keys()
    assert any("layers.3.self_attn.k_proj" in n for n in plain)
    assert not any("layers.3.mlp" in n for n in plain)
    for name in plain:
        torch.testing.assert_close(ckpt[name], plain[name], atol=1e-6, rtol=1e-5, msg=name)


def _uneven_batch(pad_token=0):
    g = torch.Generator().manual_seed(11)
    prompt_lens, resp_lens, max_prompt, max_resp = [2, 5], [3, 8], 5, 8
    input_ids, attention_mask = [], []
    for p, r in zip(prompt_lens, resp_lens):
        prompt = [pad_token] * (max_prompt - p) + torch.randint(1, 97, (p,), generator=g).tolist()
        resp = torch.randint(1, 97, (r,), generator=g).tolist() + [pad_token] * (max_resp - r)
        input_ids.append(prompt + resp)
        attention_mask.append([0] * (max_prompt - p) + [1] * (p + r) + [0] * (max_resp - r))
    input_ids, attention_mask = torch.tensor(input_ids), torch.tensor(attention_mask)
    position_ids = (attention_mask.cumsum(-1) - 1).clamp(min=0)
    response_mask = attention_mask[:, max_prompt:]
    region_ids = torch.tensor([[0, 0, 1, -1, -1, -1, -1, -1], [0, 0, 1, 1, 2, 2, 2, 3]])
    return input_ids, attention_mask, position_ids, response_mask, region_ids


def _pool(model, input_ids, attention_mask, position_ids, response_mask, region_ids, n_bins, packed=False):
    capture = QKCapture(model, LAYERS)
    with torch.no_grad(), capture.recording():
        if packed:
            valid = attention_mask.bool()
            model(input_ids=input_ids[valid].unsqueeze(0), position_ids=position_ids[valid].unsqueeze(0))
        else:
            model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids)
    return pool_captured_attention(
        capture.take(), capture, attention_mask, response_mask, region_ids,
        num_regions_max=4, n_bins=n_bins, key_bin=KEY_BIN, packed=packed,
    )


def test_padding_token_ids_do_not_reach_pooled_attention():
    model = _tiny_model("qwen2").eval()
    a = _pool(model, *_uneven_batch(pad_token=0), n_bins=7)
    b = _pool(model, *_uneven_batch(pad_token=42), n_bins=7)
    assert torch.equal(a, b)


def _varlen_store(model, input_ids, attention_mask, position_ids):
    stores, capture = [], None
    for b in range(input_ids.size(0)):
        valid = attention_mask[b].bool()
        capture = QKCapture(model, LAYERS)
        with torch.no_grad(), capture.recording():
            model(input_ids=input_ids[b][valid].unsqueeze(0), position_ids=position_ids[b][valid].unsqueeze(0))
        stores.append(capture.take())
    merged = {
        layer: {
            "q": torch.cat([st[layer]["q"] for st in stores], dim=1),
            "k": torch.cat([st[layer]["k"] for st in stores], dim=1),
            "rope": tuple(torch.cat([st[layer]["rope"][i] for st in stores], dim=1) for i in range(2)),
        }
        for layer in LAYERS
    }
    return merged, capture


@pytest.mark.parametrize("packed", [False, True])
def test_each_sample_matches_its_unpadded_run_and_tail_bins_are_zero(packed):
    model = _tiny_model("qwen2").eval()
    input_ids, attention_mask, position_ids, response_mask, region_ids = _uneven_batch()
    if packed:
        store, capture = _varlen_store(model, input_ids, attention_mask, position_ids)
        batched = pool_captured_attention(
            store, capture, attention_mask, response_mask, region_ids,
            num_regions_max=4, n_bins=7, key_bin=KEY_BIN, packed=True,
        )
    else:
        batched = _pool(model, input_ids, attention_mask, position_ids, response_mask, region_ids, n_bins=7)
    for b, own_keys in ((0, 2 + 2 + 1), (1, 5 + 7 + 1)):
        own_bins = -(-own_keys // KEY_BIN)
        valid = attention_mask[b].bool()
        sl = slice(b, b + 1)
        alone = _pool(model, input_ids[sl], attention_mask[sl], position_ids[sl], response_mask[sl], region_ids[sl],
                      n_bins=own_bins, packed=True)
        torch.testing.assert_close(batched[b, ..., :own_bins], alone[0], atol=2e-6, rtol=1e-5)
        assert torch.equal(batched[b, ..., own_bins:], torch.zeros_like(batched[b, ..., own_bins:]))
        assert int(valid.sum()) >= own_keys


def test_tail_bins_add_nothing_to_the_loss():
    student_model = _tiny_model("qwen2", seed=0).eval()
    teacher_model = _tiny_model("qwen2", seed=1).eval()
    batch = _uneven_batch()
    region_ids = batch[-1]
    s_wide, t_wide = _pool(student_model, *batch, n_bins=7), _pool(teacher_model, *batch, n_bins=7)
    wide, _ = sats_distillation_loss(s_wide, t_wide, region_valid_mask(region_ids, 4))
    per_sample = []
    for b, own_bins in ((0, 3), (1, 7)):
        sl = slice(b, b + 1)
        part = [x[sl] for x in batch]
        s, t = _pool(student_model, *part, n_bins=own_bins), _pool(teacher_model, *part, n_bins=own_bins)
        loss, _ = sats_distillation_loss(s, t, region_valid_mask(part[-1], 4))
        per_sample.append(loss)
    torch.testing.assert_close(wide, torch.stack(per_sample).mean(), atol=1e-7, rtol=1e-6)
