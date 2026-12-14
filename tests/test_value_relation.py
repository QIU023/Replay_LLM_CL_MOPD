import pytest
import torch

transformers = pytest.importorskip("transformers")

from test_capture import KEY_BIN, LAYERS, _tiny_model, _verl_batch  # noqa: E402

from sats_oprd.capture import QKCapture, pool_captured_attention  # noqa: E402
from sats_oprd.config import SatsConfig  # noqa: E402
from sats_oprd.integration import (  # noqa: E402
    REGION_KEY,
    TEACHER_VREL_KEY,
    build_capture,
    object_array,
    student_vrel_loss,
    teacher_pooled,
    teacher_targets,
)


def _value_reference(model, input_ids, attention_mask, response_mask, region_ids, num_regions_max, n_bins):
    max_prompt = input_ids.size(1) - response_mask.size(1)
    kv_heads = model.config.num_key_value_heads
    head_dim = model.config.hidden_size // model.config.num_attention_heads
    out = torch.zeros(input_ids.size(0), len(LAYERS), num_regions_max, kv_heads, n_bins, dtype=torch.float64)
    for b in range(input_ids.size(0)):
        values = {}
        hooks = [
            model.model.layers[layer].self_attn.v_proj.register_forward_hook(
                lambda m, a, o, layer=layer: values.__setitem__(layer, o.detach())
            )
            for layer in LAYERS
        ]
        valid = attention_mask[b].bool()
        with torch.no_grad():
            model(input_ids=input_ids[b][valid].unsqueeze(0))
        for h in hooks:
            h.remove()
        prompt_len = int(attention_mask[b, :max_prompt].sum())
        selected = (region_ids[b] >= 0).nonzero().squeeze(-1)
        q_pos = prompt_len + selected
        regions = region_ids[b][selected]
        for li, layer in enumerate(LAYERS):
            v = values[layer][0].double().view(-1, kv_heads, head_dim)
            logits = torch.einsum("qhd,khd->qhk", v[q_pos], v) * head_dim**-0.5
            future = torch.arange(v.size(0)).unsqueeze(0) > q_pos.unsqueeze(1)
            rows = logits.masked_fill(future[:, None, :], float("-inf")).softmax(-1)
            rows = torch.nn.functional.pad(rows, (0, n_bins * KEY_BIN - rows.size(-1)))
            binned = rows.view(rows.size(0), kv_heads, n_bins, KEY_BIN).sum(-1)
            for c in range(int(regions.max()) + 1):
                out[b, li, c] = binned[regions == c].mean(0)
    return out


def test_value_relation_matches_naive_softmax_of_value_products():
    model = _tiny_model("qwen2").eval()
    input_ids, attention_mask, position_ids, response_mask, region_ids = _verl_batch()
    capture = QKCapture(model, LAYERS, values=True)
    with torch.no_grad(), capture.recording():
        model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids)
    pooled = pool_captured_attention(
        capture.take(), capture, attention_mask, response_mask, region_ids,
        num_regions_max=3, n_bins=7, key_bin=KEY_BIN, packed=False, values=True,
    )
    assert pooled.shape == (2, len(LAYERS), 3, model.config.num_key_value_heads, 7)
    reference = _value_reference(model, input_ids, attention_mask, response_mask, region_ids, 3, 7)
    torch.testing.assert_close(pooled.double(), reference, atol=1e-5, rtol=1e-4)


def _micro_batch(attention_mask, response_mask, region_ids):
    return {"attention_mask": attention_mask, "response_mask": response_mask, REGION_KEY: region_ids}


def _forward(model, capture, input_ids, attention_mask, position_ids):
    with capture.recording():
        return model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids)


def test_value_relation_loss_is_zero_against_itself_and_reaches_v_proj_under_checkpointing():
    cfg = SatsConfig(layers="1,3", key_bin=KEY_BIN, value_relation=True)
    input_ids, attention_mask, position_ids, response_mask, region_ids = _verl_batch()
    teacher = _tiny_model("qwen2", seed=1).eval()
    student = _tiny_model("qwen2", seed=0)
    batch = _micro_batch(attention_mask, response_mask, region_ids)

    def targets(model):
        capture = build_capture(model, cfg, teacher=True)
        with torch.no_grad():
            _forward(model, capture, input_ids, attention_mask, position_ids)
        regions, _, vrel = teacher_pooled(capture, batch, cfg, packed=False)
        capture.remove()
        return object_array(teacher_targets(vrel, regions, attention_mask, cfg))

    own = targets(student.eval())
    capture = build_capture(student, cfg)
    with torch.no_grad():
        _forward(student, capture, input_ids, attention_mask, position_ids)
    loss, metrics = student_vrel_loss(capture, {**batch, TEACHER_VREL_KEY: own}, cfg, packed=False)
    assert loss.item() == pytest.approx(0.0, abs=1e-10) and "vrel/loss" in metrics and "sats/loss" not in metrics

    student.train()
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    _forward(student, capture, input_ids, attention_mask, position_ids)
    assert capture.has_data() and capture.take(keep=True) is capture.take(keep=True)
    loss, _ = student_vrel_loss(capture, {**batch, TEACHER_VREL_KEY: targets(teacher)}, cfg, packed=False)
    assert loss.item() > 0
    loss.backward()
    attn = student.model.layers[3].self_attn
    assert attn.v_proj.weight.grad is not None and attn.v_proj.weight.grad.abs().sum() > 0
    assert attn.q_proj.weight.grad is None or attn.q_proj.weight.grad.abs().sum() == 0
    capture.remove()


def test_value_relation_knob_parses_and_refuses_seekr():
    assert SatsConfig.from_mapping({"sats_value_relation": "true"}).value_relation is True
    assert SatsConfig.from_mapping({"sats_value_relation": False}).value_relation is False
    with pytest.raises(ValueError):
        SatsConfig.from_mapping({"sats_value_relation": "maybe"})
    with pytest.raises(ValueError):
        SatsConfig(value_relation=True, head_align="amad")


def test_packed_value_relation_matches_padded_for_single_sequence():
    model = _tiny_model("qwen3").eval()
    input_ids, attention_mask, position_ids, response_mask, region_ids = (t[:1] for t in _verl_batch())
    capture = QKCapture(model, LAYERS, values=True)
    pooled = []
    for packed in (False, True):
        with torch.no_grad(), capture.recording():
            if packed:
                valid = attention_mask.bool()
                model(input_ids=input_ids[valid].unsqueeze(0), position_ids=position_ids[valid].unsqueeze(0))
            else:
                model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids)
        pooled.append(pool_captured_attention(
            capture.take(), capture, attention_mask, response_mask, region_ids,
            num_regions_max=3, n_bins=7, key_bin=KEY_BIN, packed=packed, values=True,
        ))
    torch.testing.assert_close(pooled[1], pooled[0], atol=1e-5, rtol=1e-4)


def test_mse_loss_layer_by_layer_matches_the_whole_tensor_bitwise():
    from sats_oprd.loss import sats_distillation_loss

    torch.manual_seed(0)
    student = torch.rand(3, 5, 4, 2, 7, dtype=torch.float32, requires_grad=True)
    teacher = torch.rand(3, 5, 4, 2, 7)
    valid = torch.rand(3, 4) > 0.3
    loss, _ = sats_distillation_loss(student, teacher, valid)
    loss.backward()
    whole = student.detach().clone().requires_grad_(True)
    per_layer = ((whole - teacher) ** 2).sum(dim=-1)
    per_region = per_layer.sum(dim=1).mean(dim=-1)
    weight = valid.float()
    counts = weight.sum(dim=-1)
    ref = ((per_region * weight).sum(dim=-1) / counts.clamp(min=1))[counts > 0].mean()
    ref.backward()
    assert torch.equal(loss, ref) and torch.equal(student.grad, whole.grad)
