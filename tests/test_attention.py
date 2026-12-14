import pytest
import torch

from sats_oprd.attention import region_pooled_attention
from sats_oprd.loss import region_valid_mask, sats_distillation_loss


def naive_pooled(q, k, q_pos, region_ids, num_regions, key_bin, n_bins):
    group = q.size(1) // k.size(1)
    k_rep = k.repeat_interleave(group, dim=1)
    logits = torch.einsum("nhd,khd->nhk", q.double(), k_rep.double()) * q.size(-1) ** -0.5
    future = torch.arange(k.size(0)).unsqueeze(0) > q_pos.unsqueeze(1)
    probs = logits.masked_fill(future[:, None, :], float("-inf")).softmax(-1)
    probs = torch.nn.functional.pad(probs, (0, n_bins * key_bin - k.size(0)))
    binned = probs.view(q.size(0), q.size(1), n_bins, key_bin).sum(-1)
    out = torch.zeros(num_regions, q.size(1), n_bins, dtype=torch.float64)
    for c in range(num_regions):
        out[c] = binned[region_ids == c].mean(0)
    return out


def _inputs(seed=0, n_q=9, n_k=17, heads=4, kv_heads=2, dim=8, regions=3):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(n_q, heads, dim, generator=g)
    k = torch.randn(n_k, kv_heads, dim, generator=g)
    q_pos = torch.sort(torch.randint(4, n_k, (n_q,), generator=g)).values
    region_ids = torch.arange(n_q) % regions
    return q, k, q_pos, region_ids, regions


@pytest.mark.parametrize("key_bin", [1, 4])
@pytest.mark.parametrize("chunk", [2, 256])
def test_matches_naive_reference(key_bin, chunk):
    q, k, q_pos, region_ids, regions = _inputs()
    n_bins = 5 if key_bin == 4 else 17
    got = region_pooled_attention(q, k, q_pos, region_ids, regions, key_bin=key_bin, n_bins=n_bins, chunk=chunk)
    k_used = k[: int(q_pos.max()) + 1]
    want = naive_pooled(q, k_used, q_pos, region_ids, regions, key_bin, n_bins)
    torch.testing.assert_close(got.double(), want, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(got.sum(-1), torch.ones(regions, q.size(1)), atol=1e-5, rtol=0)


def test_gradients_match_unchunked():
    q, k, q_pos, region_ids, regions = _inputs(seed=1)
    weight = torch.randn(regions, q.size(1), 17)
    grads = []
    for chunk in (3, 256):
        qq, kk = q.clone().requires_grad_(), k.clone().requires_grad_()
        out = region_pooled_attention(qq, kk, q_pos, region_ids, regions, chunk=chunk, n_bins=17)
        (out * weight).sum().backward()
        grads.append((qq.grad, kk.grad))
    torch.testing.assert_close(grads[0][0], grads[1][0], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(grads[0][1], grads[1][1], atol=1e-6, rtol=1e-5)


def test_n_bins_too_small_raises():
    q, k, q_pos, region_ids, regions = _inputs()
    with pytest.raises(ValueError):
        region_pooled_attention(q, k, q_pos, region_ids, regions, key_bin=1, n_bins=3)


def test_loss_is_sats_eq2_and_ignores_padded_regions():
    torch.manual_seed(0)
    student = torch.rand(2, 3, 4, 2, 5).softmax(-1)
    teacher = torch.rand(2, 3, 4, 2, 5).softmax(-1)
    region_ids = torch.tensor([[0, 1, 1, -1], [0, 1, 2, 3]])
    valid = region_valid_mask(region_ids, 4)
    loss, metrics = sats_distillation_loss(student, teacher, valid)
    per = ((student - teacher) ** 2).sum(-1).sum(1).mean(-1)
    want = 0.5 * (per[0, :2].mean() + per[1].mean())
    torch.testing.assert_close(loss, want)
    student_pad = student.clone()
    student_pad[0, :, 2:] = 7.0
    loss_pad, _ = sats_distillation_loss(student_pad, teacher, valid)
    torch.testing.assert_close(loss_pad, loss)
    assert metrics["sats/num_regions"] == 3.0 and metrics["sats/js"] > 0
    kl_loss, _ = sats_distillation_loss(teacher, teacher, valid, loss_type="kl")
    assert kl_loss.abs().item() < 1e-6
