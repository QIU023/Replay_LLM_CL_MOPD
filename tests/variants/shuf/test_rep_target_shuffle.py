"""The shuffled rep targets: a permutation of each sequence's valid compact positions, shared by every layer, reproducible from its seed, leaving other positions alone, and still a gradient on the student under the rep loss."""
import os
import sys
from pathlib import Path

import pytest
import torch

TREE = Path(os.environ.get("LASTOPD_SHUF", Path(__file__).resolve().parents[3] / "LastOPD-shuf")).resolve()
sys.path.insert(0, str(TREE / "verl"))
verl = pytest.importorskip("verl")
if not Path(verl.__file__).resolve().is_relative_to(TREE):
    pytest.skip(f"needs verl from {TREE}: run python -m pytest tests/variants/shuf on its own", allow_module_level=True)
from verl.utils.rep_distillation import multi_layer_normalized_mse_loss, shuffle_compact_positions  # noqa: E402


def make(seed, shape=(3, 4, 10, 6)):
    gen = torch.Generator().manual_seed(seed)
    repr = torch.randn(shape, generator=gen)
    mask = torch.zeros(shape[0], shape[-2], dtype=torch.bool)
    mask[0, 3:] = True
    mask[1, :] = True
    mask[2, -1] = True
    return repr, mask


def rows(x):
    return sorted(map(tuple, x.reshape(-1, x.size(-1)).tolist()))


def test_valid_positions_are_permuted_and_the_rest_kept():
    repr, mask = make(0)
    out = shuffle_compact_positions(repr, mask, seed=7)
    for b in range(repr.size(0)):
        for l in range(repr.size(1)):
            assert rows(out[b, l][mask[b]]) == rows(repr[b, l][mask[b]])
            assert torch.equal(out[b, l][~mask[b]], repr[b, l][~mask[b]])
    assert torch.equal(out[2], repr[2])
    assert not torch.equal(out[1], repr[1])
    assert torch.allclose(out.norm(dim=-1).sort(dim=-1).values, repr.norm(dim=-1).sort(dim=-1).values)


def test_one_permutation_for_every_layer():
    b_, l_, k_, d_ = 2, 5, 12, 3
    pos = torch.arange(k_, dtype=torch.float32).view(1, 1, k_, 1)
    layer = 100 * torch.arange(l_, dtype=torch.float32).view(1, l_, 1, 1)
    repr = (pos + layer).expand(b_, l_, k_, d_).clone()
    mask = torch.ones(b_, k_, dtype=torch.bool)
    out = shuffle_compact_positions(repr, mask, seed=3) - layer
    assert all(torch.equal(out[:, 0], out[:, l]) for l in range(1, l_))
    assert not torch.equal(out[:, 0], (pos.expand(b_, 1, k_, d_))[:, 0])


def test_seed_reproduces_the_permutation_and_another_seed_does_not():
    repr, mask = make(1)
    a = shuffle_compact_positions(repr, mask, seed=11)
    b = shuffle_compact_positions(repr, mask, seed=11)
    c = shuffle_compact_positions(repr, mask, seed=12)
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


def test_single_layer_repr_and_input_left_unchanged():
    repr, mask = make(2, shape=(3, 10, 6))
    before = repr.clone()
    out = shuffle_compact_positions(repr, mask, seed=5)
    assert torch.equal(repr, before)
    assert rows(out[1]) == rows(repr[1]) and not torch.equal(out[1], repr[1])


def test_wrong_mask_shape_raises():
    repr, mask = make(3)
    with pytest.raises(ValueError):
        shuffle_compact_positions(repr, mask[:, :-1], seed=0)


def test_rep_loss_on_shuffled_targets_still_trains_the_student():
    teacher, mask = make(4)
    student = teacher.clone().requires_grad_(True)
    same = multi_layer_normalized_mse_loss(student, teacher, position_mask=mask, num_layers=teacher.size(1))
    shuffled = multi_layer_normalized_mse_loss(student, shuffle_compact_positions(teacher, mask, seed=9), position_mask=mask, num_layers=teacher.size(1))
    assert same.item() < 1e-10 < shuffled.item()
    shuffled.backward()
    assert student.grad is not None and student.grad[mask.unsqueeze(1).expand_as(student[..., 0])].abs().sum() > 0
