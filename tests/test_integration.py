import sys
from dataclasses import replace

import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")

from sats_oprd.capture import QKCapture, pool_captured_attention  # noqa: E402
from sats_oprd.config import SatsConfig  # noqa: E402
from sats_oprd.integration import (  # noqa: E402
    REGION_KEY,
    TEACHER_KEY,
    StepWeights,
    object_array,
    pooled_from_capture,
    region_extent,
    restore_order,
    stack_teacher_targets,
    student_loss,
    teacher_targets,
)
from sats_oprd.loss import region_valid_mask, sats_distillation_loss  # noqa: E402
from test_capture import LAYERS, _tiny_model, _uneven_batch  # noqa: E402

CFG = SatsConfig(key_bin=2, layers=",".join(map(str, LAYERS)))


def _micro_batch():
    input_ids, attention_mask, position_ids, response_mask, region_ids = _uneven_batch()
    return {"input_ids": input_ids, "attention_mask": attention_mask, "position_ids": position_ids,
            "response_mask": response_mask, REGION_KEY: region_ids}


def _record(model, mb):
    capture = QKCapture(model, LAYERS)
    with torch.no_grad(), capture.recording():
        model(input_ids=mb["input_ids"], attention_mask=mb["attention_mask"], position_ids=mb["position_ids"])
    return capture


def test_region_extent_counts_own_regions_and_keys():
    mb = _micro_batch()
    num_regions, num_bins = region_extent(mb[REGION_KEY], mb["attention_mask"], key_bin=2)
    assert num_regions.tolist() == [2, 4]
    assert num_bins.tolist() == [3, 7]


def test_teacher_targets_round_trip_bitwise():
    mb = _micro_batch()
    pooled = pooled_from_capture(_record(_tiny_model("qwen2", seed=1).eval(), mb), mb, CFG, packed=False)
    targets = teacher_targets(pooled, mb[REGION_KEY], mb["attention_mask"], CFG)
    assert [t.shape for t in targets] == [(2, 2, 4, 3), (2, 4, 4, 7)]
    assert torch.equal(stack_teacher_targets(targets, pooled), pooled)


def test_bfloat16_teacher_targets_stack_to_the_rounded_values():
    mb = _micro_batch()
    pooled = pooled_from_capture(_record(_tiny_model("qwen2", seed=1).eval(), mb), mb, CFG, packed=False)
    targets = teacher_targets(pooled, mb[REGION_KEY], mb["attention_mask"], replace(CFG, target_dtype="bfloat16"))
    assert all(t.dtype == torch.bfloat16 and t.device.type == "cpu" for t in targets)
    assert torch.equal(stack_teacher_targets(targets, pooled), pooled.to(torch.bfloat16).float())
    with pytest.raises(ValueError):
        replace(CFG, target_dtype="float16")


def test_object_array_keeps_equal_shapes_apart_and_restore_order():
    arrays = [np.zeros((2, 3)), np.ones((2, 3))]
    packed = object_array(arrays)
    assert packed.shape == (2,) and packed[1] is arrays[1]
    assert restore_order(["c", "a", "b"], [[2, 0], [1]]) == ["a", "b", "c"]


def test_student_loss_equals_batch_padded_loss():
    mb = _micro_batch()
    teacher_model = _tiny_model("qwen2", seed=1).eval()
    student_model = _tiny_model("qwen2", seed=0).eval()
    teacher = pooled_from_capture(_record(teacher_model, mb), mb, CFG, packed=False)
    mb[TEACHER_KEY] = object_array(teacher_targets(teacher, mb[REGION_KEY], mb["attention_mask"], CFG))
    loss, _ = student_loss(_record(student_model, mb), mb, CFG, packed=False)

    wide = dict(num_regions_max=6, n_bins=11, key_bin=CFG.key_bin, packed=False)
    capture = _record(student_model, mb)
    student_wide = pool_captured_attention(capture.take(), capture, mb["attention_mask"], mb["response_mask"],
                                           mb[REGION_KEY], **wide)
    capture = _record(teacher_model, mb)
    teacher_wide = pool_captured_attention(capture.take(), capture, mb["attention_mask"], mb["response_mask"],
                                           mb[REGION_KEY], **wide)
    reference, _ = sats_distillation_loss(student_wide, teacher_wide, region_valid_mask(mb[REGION_KEY], 6))
    torch.testing.assert_close(loss, reference, atol=0, rtol=1e-6)


def test_ragged_targets_survive_verl_dynamic_batching():
    protocol = pytest.importorskip("verl.protocol")
    balancing = pytest.importorskip("verl.utils.seqlen_balancing")
    lengths = [3, 9, 5, 12, 7, 4]
    attention_mask = torch.zeros(len(lengths), 12, dtype=torch.long)
    for i, n in enumerate(lengths):
        attention_mask[i, :n] = 1
    targets = object_array([np.full((1, 1, 1, n), float(i), dtype=np.float32) for i, n in enumerate(lengths)])
    data = protocol.DataProto.from_dict(
        tensors={"attention_mask": attention_mask, "input_ids": torch.zeros_like(attention_mask)},
        non_tensors={TEACHER_KEY: targets},
    )
    halves = data.chunk(2)
    data = protocol.DataProto.concat(halves)
    micro_batches, idx_list = balancing.prepare_dynamic_batch(data, max_token_len=16)
    assert len(micro_batches) > 1
    seen = []
    for mb, idx in zip(micro_batches, idx_list):
        for target, i in zip(mb.non_tensor_batch[TEACHER_KEY], idx):
            assert target.shape[-1] == lengths[i] and float(target.flat[0]) == float(i)
            seen.append(target)
    assert [float(t.flat[0]) for t in restore_order(seen, idx_list)] == [float(i) for i in range(len(lengths))]


def test_adopt_teacher_regions_replaces_ids_and_reports_kept_starts():
    protocol = pytest.importorskip("verl.protocol")
    from sats_oprd.integration import TEACHER_REGION_KEY, adopt_teacher_regions

    steps = torch.tensor([[-1, 0, 0, 1, 1, 2, 2, -1]])
    waad = torch.tensor([[-1, 0, 1, 1, 1, 2, 2, -1]])
    batch = protocol.DataProto.from_dict(tensors={REGION_KEY: steps, TEACHER_REGION_KEY: waad})
    metrics = adopt_teacher_regions(batch)
    assert torch.equal(batch.batch[REGION_KEY], waad) and TEACHER_REGION_KEY not in batch.batch.keys()
    assert metrics == {"sats/teacher_regions_kept_starts": pytest.approx(2 / 3)}
    assert adopt_teacher_regions(batch) == {}


def _measure(weights, measured, scale):
    seen = []
    for measuring, (rep, sats) in weights.schedule(measured):
        seen.append(measuring)
        if measuring:
            weights.add(torch.tensor(rep), torch.tensor(sats), scale)
    return seen


def test_step_weights_fixed_mode_skips_the_measuring_pass():
    weights = StepWeights(SatsConfig(coef=337.0))
    assert _measure(weights, [(3.0, 0.01), (2.0, 0.03)], 0.5) == [False, False]
    assert (weights.rep_scale, weights.sats_coef) == (1.0, 337.0)


def test_step_weights_match_scales_the_smaller_step_total_to_the_larger():
    weights = StepWeights(SatsConfig(coef=1.0, coef_mode="match"))
    assert _measure(weights, [(3.0, 0.01), (2.0, 0.03)], 0.5) == [True, True, False, False]
    assert weights.rep_scale == 1.0
    assert weights.sats_coef == pytest.approx(2.5 / 0.02)

    weights = StepWeights(SatsConfig(coef=0.5, coef_mode="match"))
    _measure(weights, [(0.01, 0.04), (0.03, 0.04)], 0.5)
    assert weights.rep_scale == pytest.approx(2.0)
    assert weights.sats_coef == pytest.approx(0.5)


def test_step_weights_match_uses_the_reference_magnitude():
    weights = StepWeights(SatsConfig(coef=1.0, coef_mode="match"))
    _measure(weights, [(-0.4, 0.01), (-0.2, 0.01)], 0.5)
    assert weights.rep_scale == 1.0
    assert weights.sats_coef == pytest.approx(0.3 / 0.01)


def test_step_weights_match_errors():
    weights = StepWeights(SatsConfig(coef_mode="match"))
    with pytest.raises(ValueError):
        weights.add(None, torch.tensor(0.01), 1.0)
    with pytest.raises(RuntimeError):
        list(weights.schedule([]))
    with pytest.raises(ValueError):
        SatsConfig(coef_mode="adaptive")


def _step_weights_rank(rank, init_file, out_dir):
    torch.distributed.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=2)
    try:
        measured = [[(3.0, 0.01)], [(1.0, 0.03), (2.0, 0.02)]][rank]
        weights = StepWeights(SatsConfig(coef=1.0, coef_mode="match"))
        _measure(weights, measured, 1.0 / len(measured))
        torch.save((weights.rep_scale, weights.sats_coef), f"{out_dir}/{rank}.pt")
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.skipif(sys.platform == "win32", reason="the gloo file store of this test needs Linux")
def test_step_weights_match_sums_the_step_over_ranks(tmp_path):
    torch.multiprocessing.start_processes(
        _step_weights_rank, args=(str(tmp_path / "init"), str(tmp_path)), nprocs=2, start_method="spawn"
    )
    results = [torch.load(tmp_path / f"{rank}.pt") for rank in range(2)]
    assert results[0] == results[1]
    assert results[0] == (1.0, pytest.approx((3.0 + 1.5) / (0.01 + 0.025)))
