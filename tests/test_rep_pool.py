import pytest
import torch

from sats_oprd.rep_pool import compact_last_k_region_ids, pooled_rep_loss, region_means


def _batch():
    response_mask = torch.tensor([[1] * 8 + [0] * 2, [1] * 5 + [0] * 5])
    region_ids = torch.tensor([[-1, -1, 0, 0, 1, 1, 1, 2, -1, -1], [0, 0, 1, 1, 1, -1, -1, -1, -1, -1]])
    return response_mask, region_ids


def test_compact_labels_follow_last_k_slots():
    response_mask, region_ids = _batch()
    labels = compact_last_k_region_ids(region_ids, response_mask, width=6)
    assert labels[0].tolist() == [0, 0, 1, 1, 1, 2]
    assert labels[1].tolist() == [0, 0, 1, 1, 1, -1]


def test_compact_layout_matches_oprd_helpers():
    att = pytest.importorskip("verl.utils.att_distillation")
    response_mask, region_ids = _batch()
    width = 6
    positions, slot_mask = att._get_response_query_token_positions(response_mask, "last_k", last_k=width)
    labels = compact_last_k_region_ids(region_ids, response_mask, width)
    expected = torch.where(slot_mask.bool(), torch.gather(region_ids, 1, positions.clamp(max=9)), torch.full_like(labels, -1))
    assert torch.equal(labels, expected)


def test_region_means_and_gradient_only_to_student():
    student = torch.tensor([[[1.0, 0.0], [3.0, 0.0], [0.0, 2.0]]], requires_grad=True)
    teacher = torch.zeros(1, 3, 2, requires_grad=True)
    labels = torch.tensor([[0, 0, -1]])
    pooled, present = region_means(student, labels, 1)
    torch.testing.assert_close(pooled, torch.tensor([[[2.0, 0.0]]]))
    assert present.tolist() == [[True]]
    loss, _ = pooled_rep_loss(student, teacher, labels)
    loss.backward()
    assert teacher.grad is None and student.grad[0, 2].abs().sum() == 0
