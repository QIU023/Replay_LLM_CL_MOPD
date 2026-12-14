import pytest
import torch
import torch.nn.functional as F

transformers = pytest.importorskip("transformers")

from sats_oprd.attention import group_heads  # noqa: E402
from sats_oprd.config import SatsConfig  # noqa: E402
from sats_oprd.loss import amad_align  # noqa: E402
from sats_oprd.integration import (  # noqa: E402
    REGION_KEY,
    TEACHER_KEY,
    build_capture,
    object_array,
    pooled_from_capture,
    student_loss,
    teacher_sats,
    teacher_targets,
)
from test_capture import _uneven_batch  # noqa: E402


def _model(hidden, layers, heads, kv_heads, seed, kind="qwen2"):
    torch.manual_seed(seed)
    common = dict(
        vocab_size=97,
        hidden_size=hidden,
        intermediate_size=2 * hidden,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        max_position_embeddings=128,
    )
    if kind == "qwen2":
        model = transformers.Qwen2ForCausalLM(transformers.Qwen2Config(**common))
    else:
        model = transformers.Qwen3ForCausalLM(transformers.Qwen3Config(head_dim=hidden // heads, **common))
    model.config._attn_implementation = "eager"
    return model.float()


def _micro_batch():
    input_ids, attention_mask, position_ids, response_mask, region_ids = _uneven_batch()
    return {"input_ids": input_ids, "attention_mask": attention_mask, "position_ids": position_ids,
            "response_mask": response_mask, REGION_KEY: region_ids}


def _forward(model, capture, mb, grad=False):
    with torch.set_grad_enabled(grad), capture.recording():
        model(input_ids=mb["input_ids"], attention_mask=mb["attention_mask"], position_ids=mb["position_ids"])


def _attach_teacher(mb, cfg, kind="qwen2"):
    teacher = _model(hidden=64, layers=8, heads=4, kv_heads=2, seed=1, kind=kind).eval()
    capture = build_capture(teacher, cfg, teacher=True)
    _forward(teacher, capture, mb)
    region_ids, pooled = teacher_sats(capture, mb, cfg, packed=False)
    mb[TEACHER_KEY] = object_array(teacher_targets(pooled, region_ids, mb["attention_mask"], cfg))
    return pooled


def test_group_heads_means_contiguous_blocks():
    pooled = torch.arange(2 * 1 * 1 * 4 * 3, dtype=torch.float32).view(2, 1, 1, 4, 3)
    assert group_heads(pooled, 0) is pooled
    torch.testing.assert_close(group_heads(pooled, 2), torch.stack([pooled[:, :, :, :2].mean(3), pooled[:, :, :, 2:].mean(3)], 3))
    torch.testing.assert_close(group_heads(pooled, 1), pooled.mean(3, keepdim=True))
    with pytest.raises(ValueError):
        group_heads(pooled, 3)


@pytest.mark.parametrize("empty_first", [False, True])
def test_head_groups_pool_after_attention(empty_first):
    mb = _micro_batch()
    if empty_first:
        mb[REGION_KEY][0] = -1
    student = _model(hidden=32, layers=4, heads=2, kv_heads=1, seed=0).eval()
    full, grouped = SatsConfig(key_bin=2), SatsConfig(key_bin=2, head_groups=1)
    capture = build_capture(student, full)
    _forward(student, capture, mb)
    reference = pooled_from_capture(capture, mb, full, packed=False)
    _forward(student, capture, mb)
    torch.testing.assert_close(pooled_from_capture(capture, mb, grouped, packed=False), reference.mean(3, keepdim=True))


@pytest.mark.parametrize("kind", ["qwen2", "qwen3"])
def test_cross_size_teacher_trains_student_through_head_groups(kind):
    mb = _micro_batch()
    cfg = SatsConfig(key_bin=2, head_groups=2, positions="all")
    teacher_pooled = _attach_teacher(mb, cfg, kind)
    assert teacher_pooled.shape[1] == 4 and teacher_pooled.shape[3] == 2
    student = _model(hidden=32, layers=4, heads=2, kv_heads=1, seed=0, kind=kind)
    capture = build_capture(student, cfg)
    _forward(student, capture, mb, grad=True)
    loss, metrics = student_loss(capture, mb, cfg, packed=False)
    assert torch.isfinite(loss) and loss > 0 and metrics["sats/num_regions"] > 0
    loss.backward()
    assert student.model.layers[3].self_attn.q_proj.weight.grad.abs().sum() > 0


def test_cross_size_without_common_head_groups_is_refused():
    mb = _micro_batch()
    cfg = SatsConfig(key_bin=2)
    _attach_teacher(mb, cfg)
    student = _model(hidden=32, layers=4, heads=2, kv_heads=1, seed=0)
    capture = build_capture(student, cfg)
    _forward(student, capture, mb)
    with pytest.raises(ValueError, match="sats_head_groups"):
        student_loss(capture, mb, cfg, packed=False)


def test_amad_align_follows_the_matrix_form():
    torch.manual_seed(0)
    student, teacher = torch.rand(2, 3, 4, 2, 5), torch.rand(2, 3, 4, 3, 5)
    mixed, metrics = amad_align(student, teacher)
    assert mixed.shape == teacher.shape
    for b in range(2):
        for layer in range(3):
            t = teacher[b, layer].transpose(0, 1).flatten(1)
            s = student[b, layer].transpose(0, 1).flatten(1)
            weights = (F.normalize(t, dim=-1) @ F.normalize(s, dim=-1).T).softmax(dim=-1)
            torch.testing.assert_close(mixed[b, layer].transpose(0, 1).flatten(1), weights @ s)
    assert 1 <= metrics["sats/amad_heads_effective"] <= 2 and 0.5 <= metrics["sats/amad_weight_max"] <= 1


def test_amad_align_reproduces_identical_heads():
    head = torch.rand(1, 2, 3, 1, 4)
    mixed, _ = amad_align(head.expand(1, 2, 3, 2, 4), head.expand(1, 2, 3, 5, 4))
    torch.testing.assert_close(mixed, head.expand(1, 2, 3, 5, 4))


def test_amad_needs_individual_heads():
    with pytest.raises(ValueError, match="sats_head_groups=0"):
        SatsConfig(head_align="amad", head_groups=1)
    with pytest.raises(ValueError, match="sats_head_align"):
        SatsConfig(head_align="hungarian")


@pytest.mark.parametrize("kind", ["qwen2", "qwen3"])
def test_amad_trains_a_student_with_fewer_heads(kind):
    mb = _micro_batch()
    cfg = SatsConfig(key_bin=2, positions="all", head_align="amad", loss="kl")
    assert _attach_teacher(mb, cfg, kind).shape[3] == 4
    student = _model(hidden=32, layers=4, heads=2, kv_heads=1, seed=0, kind=kind)
    capture = build_capture(student, cfg)
    _forward(student, capture, mb, grad=True)
    loss, metrics = student_loss(capture, mb, cfg, packed=False)
    assert torch.isfinite(loss) and loss > 0 and 1 <= metrics["sats/amad_heads_effective"] <= 2
    loss.backward()
    assert student.model.layers[3].self_attn.q_proj.weight.grad.abs().sum() > 0


def test_amad_temperature_sharpens_the_weights():
    torch.manual_seed(1)
    student, teacher = torch.rand(1, 2, 3, 4, 5), torch.rand(1, 2, 3, 6, 5)
    _, soft = amad_align(student, teacher)
    _, sharp = amad_align(student, teacher, 0.01)
    assert sharp["sats/amad_weight_max"] > soft["sats/amad_weight_max"]
    assert sharp["sats/amad_heads_effective"] < soft["sats/amad_heads_effective"]
    with pytest.raises(ValueError, match="sats_amad_temperature"):
        SatsConfig(head_align="amad", amad_temperature=0)
