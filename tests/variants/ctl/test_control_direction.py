"""The control direction: unit norm, the target cosine to the main gradient, reproducible from its seed, and after balancing a gradient sqrt(2 + 2 cos) times the main norm."""
import math
import os
import sys
from pathlib import Path

import pytest
import torch

TREE = Path(os.environ.get("LASTOPD_CTL", Path(__file__).resolve().parents[3] / "LastOPD-ctl")).resolve()
sys.path.insert(0, str(TREE / "verl"))
verl = pytest.importorskip("verl")
if not Path(verl.__file__).resolve().is_relative_to(TREE):
    pytest.skip(f"needs verl from {TREE}: run python -m pytest tests/variants/ctl on its own", allow_module_level=True)
from verl.utils.aux_grad_balance import balance_coef, combine_into_grads, grad_stats, synthetic_direction  # noqa: E402


def make_params(seed):
    gen = torch.Generator().manual_seed(seed)
    shapes = [(64, 32), (32,), (128, 16), (7,)]
    params = [torch.nn.Parameter(torch.zeros(s)) for s in shapes]
    for p in params:
        p.grad = torch.randn(p.shape, generator=gen)
    return params


@pytest.mark.parametrize("cos", [0.0, 0.096, 0.244, 0.576, -0.3])
def test_unit_norm_and_target_cosine(cos):
    params = make_params(0)
    main = [p.grad.detach().clone() for p in params]
    reached = synthetic_direction(params, main, cos, seed=12)
    stats = grad_stats(main, [p.grad for p in params])
    assert math.isclose(stats[1].sqrt().item(), 1.0, rel_tol=1e-5)
    assert math.isclose(reached, cos, abs_tol=1e-5)
    assert math.isclose(stats[2].item() / stats[0].sqrt().item(), cos, abs_tol=1e-5)


def test_seed_reproduces_the_direction_and_another_seed_does_not():
    a, b, c = make_params(1), make_params(1), make_params(1)
    main = [p.grad.detach().clone() for p in a]
    synthetic_direction(a, [m.clone() for m in main], 0.3, seed=4)
    synthetic_direction(b, [m.clone() for m in main], 0.3, seed=4)
    synthetic_direction(c, [m.clone() for m in main], 0.3, seed=5)
    assert all(torch.equal(p.grad, q.grad) for p, q in zip(a, b))
    assert not all(torch.allclose(p.grad, q.grad) for p, q in zip(a, c))


def test_balanced_sum_has_the_norm_of_an_aligned_term_with_that_cosine():
    params = make_params(2)
    main = [p.grad.detach().clone() for p in params]
    main_norm = grad_stats(main, main)[0].sqrt().item()
    synthetic_direction(params, main, 0.25, seed=3)
    stats = grad_stats(main, [p.grad for p in params])
    main_scale, coef, metrics = balance_coef(stats, 1.0)
    combine_into_grads(params, main, coef, main_scale)
    total = grad_stats([p.grad for p in params], [p.grad for p in params])[0].sqrt().item()
    assert math.isclose(metrics["actor/aux_grad_cos"], 0.25, abs_tol=1e-5)
    assert math.isclose(total, main_norm * math.sqrt(2 + 2 * 0.25), rel_tol=1e-5)


def test_rejects_a_cosine_outside_minus_one_to_one():
    params = make_params(3)
    with pytest.raises(ValueError):
        synthetic_direction(params, [p.grad.detach().clone() for p in params], 1.2, seed=0)
