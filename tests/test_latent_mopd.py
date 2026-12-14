import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch

TREE = Path(os.environ.get("LASTOPD", Path(__file__).resolve().parents[1] / "LastOPD")).resolve()
sys.path.insert(0, str(TREE / "verl"))

core_algos = pytest.importorskip("verl.trainer.ppo.core_algos")
rep_distillation = pytest.importorskip("verl.utils.rep_distillation")


def test_lastopd_tree_is_imported():
    assert Path(core_algos.__file__).resolve().is_relative_to(TREE)


def test_domain_std_divides_by_the_sample_std_of_valid_entries():
    rewards = torch.tensor([[[1.0, -1.0], [2.0, 0.5], [9.0, 9.0]], [[0.0, 3.0], [-2.0, 1.0], [7.0, 7.0]]])
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]])
    adv, ret = core_algos.compute_token_reward_domain_std_advantage(rewards, mask, domain=np.array(["math", "math"]))
    valid = rewards[:, :2].reshape(-1)
    assert torch.allclose(adv[:, :2], rewards[:, :2] / valid.std())
    assert torch.equal(adv[:, 2], torch.zeros(2, 2))
    assert torch.equal(ret, adv)


def test_domain_std_keeps_the_mean_and_scales_each_domain_separately():
    rewards = torch.tensor([[[2.0], [4.0]], [[10.0], [30.0]]])
    mask = torch.ones(2, 2)
    adv, _ = core_algos.compute_token_reward_domain_std_advantage(rewards, mask, domain=np.array(["math", "code"]))
    assert torch.allclose(adv[0], rewards[0] / torch.tensor([2.0, 4.0]).std())
    assert torch.allclose(adv[1], rewards[1] / torch.tensor([10.0, 30.0]).std())
    assert adv[0].mean() > 0


def test_domain_std_leaves_single_entry_groups_unscaled_and_floors_sigma():
    rewards = torch.tensor([[[5.0], [0.0]], [[3.0], [3.0]]])
    mask = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
    adv, _ = core_algos.compute_token_reward_domain_std_advantage(rewards, mask, domain=np.array(["math", "code"]))
    assert adv[0, 0, 0] == 5.0
    assert torch.allclose(adv[1], rewards[1] / 1e-6)


def test_domain_std_without_domain_matches_token_reward_direct():
    rewards = torch.randn(3, 4, 16)
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1], [1, 0, 0, 0]], dtype=torch.float32)
    adv, _ = core_algos.compute_token_reward_domain_std_advantage(rewards, mask)
    direct, _ = core_algos.compute_token_reward_direct_advantage(rewards, mask)
    assert torch.equal(adv, direct)


def test_last_three_layers_are_the_final_block_outputs():
    assert rep_distillation.get_rep_distillation_hidden_state_indices(29, "lastN_3") == [26, 27, 28]
    assert rep_distillation.rep_layers_is_multi("lastN_3")


def test_layer_losses_are_averaged_equally():
    student = torch.randn(2, 3, 5, 8)
    teacher = torch.randn(2, 3, 5, 8)
    mask = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0]])
    loss = rep_distillation.multi_layer_normalized_mse_loss(student, teacher, position_mask=mask, num_layers=3)
    per_layer = []
    for layer in range(3):
        s = torch.nn.functional.normalize(student[:, layer], dim=-1)
        t = torch.nn.functional.normalize(teacher[:, layer], dim=-1)
        per_token = ((s - t) ** 2).mean(dim=-1)
        per_layer.append((per_token * mask).sum() / mask.sum())
    assert torch.allclose(loss, torch.stack(per_layer).mean(), atol=1e-6)


def test_multi_layer_mse_matches_per_layer_indexing_bitwise():
    torch.manual_seed(0)
    mask = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0]])
    for shape, kwargs in (((2, 3, 5, 8), {"position_mask": mask}), ((2, 3, 8), {})):
        teacher = torch.randn(shape)
        student = torch.randn(shape, requires_grad=True)
        got = rep_distillation.multi_layer_normalized_mse_loss(student, teacher, num_layers=3, **kwargs)
        (got_grad,) = torch.autograd.grad(got, student)
        ref = torch.stack([rep_distillation.normalized_mse_loss(student[:, i], teacher[:, i], **kwargs) for i in range(3)]).mean()
        (ref_grad,) = torch.autograd.grad(ref, student)
        assert torch.equal(got, ref)
        assert torch.equal(got_grad, ref_grad)


def test_joint_split_scales_the_unit_sum_of_sats_and_second_term_to_the_main_norm():
    balance = pytest.importorskip("verl.utils.aux_grad_balance")
    torch.manual_seed(0)
    shapes = [(3, 4), (5,)]
    params = [torch.nn.Parameter(torch.zeros(s)) for s in shapes]
    tok, sats, vrel = ([torch.randn(s) * k for s in shapes] for k in (1.0, 0.01, 0.3))
    flat = lambda gs: torch.cat([g.flatten() for g in gs])
    for ratio in (1.0, 2.0):
        main = [t.clone() for t in tok]
        for p, g in zip(params, sats):
            p.grad = g.clone()
        unit = balance.stash_unit(params, balance.grad_stats(main, [p.grad for p in params])[1])
        for p, g in zip(params, vrel):
            p.grad.add_(g)
        balance.add_unit_to_grads(params, unit, balance.grad_stats(unit, [p.grad for p in params])[1])
        scale, coef, _ = balance.balance_coef(balance.grad_stats(main, [p.grad for p in params]), ratio)
        balance.combine_into_grads(params, main, coef, scale)
        aux = flat(sats) / flat(sats).norm() + flat(vrel) / flat(vrel).norm()
        want = flat(tok) + flat(tok).norm() / ratio * aux / aux.norm()
        assert torch.allclose(flat([p.grad for p in params]), want, atol=1e-6)


def test_three_term_joint_balance_matches_its_closed_form():
    balance = pytest.importorskip("verl.utils.aux_grad_balance")
    torch.manual_seed(1)
    shapes = [(3, 4), (5,)]
    params = [torch.nn.Parameter(torch.zeros(s)) for s in shapes]
    tok, sats, vrel, rep = ([torch.randn(s) * k for s in shapes] for k in (1.0, 0.01, 0.3, 0.05))
    flat = lambda gs: torch.cat([g.flatten() for g in gs])
    unit = lambda v: v / v.norm()
    for ratio, weight in ((1.0, 2.0), (2.0, 1.0)):
        main = [t.clone() for t in tok]
        for p, g in zip(params, sats):
            p.grad = g.clone()
        sats_unit = balance.stash_unit(params, balance.grad_stats(main, [p.grad for p in params])[1])
        for p, g in zip(params, vrel):
            p.grad.add_(g)
        balance.add_unit_to_grads(params, sats_unit, balance.grad_stats(sats_unit, [p.grad for p in params])[1])
        attn_unit = balance.stash_unit(params, balance.grad_stats(main, [p.grad for p in params])[1], device="cpu")
        for p, g in zip(params, rep):
            p.grad.add_(g)
        balance.add_unit_to_grads(params, attn_unit, balance.grad_stats(attn_unit, [p.grad for p in params])[1], weight)
        scale, coef, _ = balance.balance_coef(balance.grad_stats(main, [p.grad for p in params]), ratio)
        balance.combine_into_grads(params, main, coef, scale)
        aux = unit(unit(flat(sats)) + unit(flat(vrel))) + weight * unit(flat(rep))
        want = flat(tok) + flat(tok).norm() / ratio * unit(aux)
        assert torch.allclose(flat([p.grad for p in params]), want, atol=1e-6)


def test_alignment_metrics_save_no_tensors_for_backward():
    student = torch.randn(2, 3, 5, 8, requires_grad=True)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
        rep_distillation.compute_rep_alignment_metrics(student, torch.randn(2, 3, 5, 8), position_mask=torch.ones(2, 5), num_layers=3)
    assert saved == []


def test_rotation_gives_each_teacher_its_own_clock():
    domains = ["math", "code", "logic"] * 21
    updates, clocks = Counter(), []
    for step, domain in enumerate(domains[:62], start=1):
        clocks.append(updates[domain])
        updates[domain] += 1
        assert clocks[-1] == (step - 1) // 3
    beta = [max(0.0, 1.0 - u / 10) for u in clocks]
    assert beta[:3] == [1.0, 1.0, 1.0]
    assert max(i for i, b in enumerate(beta, start=1) if b > 0) == 30
    assert list(updates.values()) == [21, 21, 20]


def test_retention_rewards_are_scaled_separately_and_weighted():
    rewards = torch.tensor([[[1.0, -1.0], [2.0, 0.5]]])
    retain = torch.tensor([[[10.0, 0.0], [-5.0, 20.0]]])
    mask = torch.ones(1, 2)
    domain = np.array(["code"])
    adv, _ = core_algos.compute_token_reward_domain_std_advantage(rewards, mask, domain=domain, retain_rewards=retain, retain_coef=0.5)
    expected = rewards / rewards.reshape(-1).std() + 0.5 * retain / retain.reshape(-1).std()
    assert torch.allclose(adv, expected)


def test_gather_log_softmax_matches_the_full_log_softmax_bit_for_bit():
    torch_functional = pytest.importorskip("verl.utils.torch_functional")
    torch.manual_seed(0)
    n, v, k = 37, 50, 4
    logits = (torch.randn(n, v) * 3).requires_grad_()
    topk = torch.topk(logits.detach(), k, dim=-1).indices
    target = torch.randint(0, v, (n,))
    target[::3] = topk[::3, 1]
    g_target, g_topk = torch.randn(n), torch.randn(n, k)
    full = torch.log_softmax(logits, dim=-1)
    ref = [full.gather(-1, target.unsqueeze(-1)).squeeze(-1), full.gather(-1, topk)]
    (ref_grad,) = torch.autograd.grad(ref, logits, [g_target, g_topk])
    got = torch_functional.gather_log_softmax(logits, torch.cat([target.unsqueeze(-1), topk], dim=-1), chunk_size=8)
    (got_grad,) = torch.autograd.grad([got[:, 0], got[:, 1:]], logits, [g_target, g_topk])
    assert torch.equal(got[:, 0], ref[0]) and torch.equal(got[:, 1:], ref[1])
    assert torch.equal(got_grad, ref_grad)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"))])
def test_gather_log_softmax_keeps_the_autocast_output_dtype_and_gradient(device):
    torch_functional = pytest.importorskip("verl.utils.torch_functional")
    torch.manual_seed(0)
    n, v, k = 21, 40, 3
    logits = (torch.randn(n, v) * 3).to(device=device, dtype=torch.bfloat16)
    topk = torch.topk(logits.float(), k, dim=-1).indices
    target = torch.randint(0, v, (n,)).to(device)
    g_target, g_topk = torch.randn(n).to(device), torch.randn(n, k).to(device)
    x = logits.clone().requires_grad_(True)
    with torch.autocast(device, dtype=torch.bfloat16):
        full = torch.log_softmax(x, dim=-1)
        ref = [full.gather(-1, target.unsqueeze(-1)).squeeze(-1), full.gather(-1, topk)]
    (ref_grad,) = torch.autograd.grad(ref, x, [g_target.to(ref[0].dtype), g_topk.to(ref[1].dtype)])
    y = logits.clone().requires_grad_(True)
    with torch.autocast(device, dtype=torch.bfloat16):
        got = torch_functional.gather_log_softmax(y, torch.cat([target.unsqueeze(-1), topk], dim=-1), chunk_size=8)
    (got_grad,) = torch.autograd.grad([got[:, 0], got[:, 1:]], y, [g_target.to(got.dtype), g_topk.to(got.dtype)])
    assert got.dtype == ref[0].dtype and got_grad.dtype == ref_grad.dtype
    assert torch.equal(got[:, 0], ref[0]) and torch.equal(got[:, 1:], ref[1])
    assert torch.equal(got_grad, ref_grad)


def _actor_logits_path(torch_functional, device, hidden0, weight0, target, k, scale, chunk_size):
    hidden, weight = hidden0.clone().requires_grad_(), weight0.clone().requires_grad_()
    with torch.autocast(device, dtype=torch.bfloat16):
        logits = (hidden.unsqueeze(0) @ weight.T).squeeze(0)
        scale(logits)
        topk = torch.topk(logits.detach(), k, dim=-1).indices
        out = torch_functional.gather_log_softmax(logits, torch.cat([target.unsqueeze(-1), topk], dim=-1), chunk_size=chunk_size)
    return out, hidden, weight


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"))])
def test_temperature_one_skips_the_division_bit_for_bit(device):
    torch_functional = pytest.importorskip("verl.utils.torch_functional")
    torch.manual_seed(0)
    n, d, v, k = 33, 16, 40, 3
    hidden0, weight0 = torch.randn(n, d, device=device, dtype=torch.bfloat16), torch.randn(v, d, device=device, dtype=torch.bfloat16)
    target, g = torch.randint(0, v, (n,), device=device), torch.randn(n, k + 1, device=device)
    results = []
    for scale in (lambda x: x.div_(1.0), lambda x: torch_functional.apply_temperature_(x, 1.0)):
        out, hidden, weight = _actor_logits_path(torch_functional, device, hidden0, weight0, target, k, scale, chunk_size=8)
        results.append((out, *torch.autograd.grad(out, [hidden, weight], g.to(out.dtype))))
    assert all(torch.equal(a, b) for a, b in zip(*results))
    x = torch.randn(n, v, device=device)
    assert torch.equal(torch_functional.apply_temperature_(x.clone(), 0.7), x / 0.7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_temperature_one_saves_a_logits_sized_buffer_in_backward():
    torch_functional = pytest.importorskip("verl.utils.torch_functional")
    torch.manual_seed(0)
    n, d, v, k = 4096, 64, 32768, 16
    hidden0, weight0 = torch.randn(n, d, device="cuda", dtype=torch.bfloat16), torch.randn(v, d, device="cuda", dtype=torch.bfloat16)
    target = torch.randint(0, v, (n,), device="cuda")
    peaks = []
    for scale in (lambda x: x.div_(1.0), lambda x: torch_functional.apply_temperature_(x, 1.0)):
        out, hidden, weight = _actor_logits_path(torch_functional, "cuda", hidden0, weight0, target, k, scale, chunk_size=256)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.memory_allocated()
        out.float().sum().backward()
        torch.cuda.synchronize()
        peaks.append(torch.cuda.max_memory_allocated() - start)
        del out, hidden, weight
    assert peaks[0] - peaks[1] >= n * v * 2


def test_sats_weight_follows_the_token_ramp_unless_it_decays():
    dp_actor = pytest.importorskip("verl.workers.actor.dp_actor")
    actor = object.__new__(dp_actor.DataParallelPPOActor)
    actor.config = {"token_coef_ramp_steps": 10, "sats_follows_token_ramp": True}
    scales = []
    for u in (0, 5, 10, 15):
        actor._sched_step = u
        scales.append((actor._token_coef_scale(), actor._sats_coef_scale()))
    assert scales == [(0.0, 0.0), (0.5, 0.5), (1.0, 1.0), (1.0, 1.0)]
    actor.config = {"token_coef_ramp_steps": 10, "rep_sched_style": "hard", "sats_follows_token_ramp": True}
    actor._sched_step = 9
    assert actor._sats_coef_scale() == 0.0
    actor.config = {"token_coef_ramp_steps": 10, "sats_follows_token_ramp": True, "sats_coef_decay_steps": 10}
    actor._sched_step = 3
    assert actor._sats_coef_scale() == max(0.0, 1.0 - 3 / 10)
    actor.config = {"token_coef_ramp_steps": 0, "sats_follows_token_ramp": True}
    assert actor._token_coef_scale() is None and actor._sats_coef_scale() is None
    actor.config = {"token_coef_ramp_steps": 10}
    assert actor._sats_coef_scale() is None


def test_sats_balance_coefficient_holds_the_ratio_to_the_policy_loss():
    dp_actor = pytest.importorskip("verl.workers.actor.dp_actor")
    actor = object.__new__(dp_actor.DataParallelPPOActor)
    pg_loss, sats_loss = torch.tensor(-0.3), torch.tensor(0.004)
    for ratio in (1.0, 2.0, 3.0):
        actor.config = {"sats_balance_ratio": ratio}
        coef = actor._sats_balance_coef(pg_loss, sats_loss)
        assert coef * 0.004 == pytest.approx(0.3 / ratio)
    assert actor._sats_balance_coef(None, sats_loss) is None
    actor.config = {}
    assert actor._sats_balance_coef(pg_loss, sats_loss) is None


def test_rollout_config_takes_the_sampling_seed():
    rollout = pytest.importorskip("verl.workers.config.rollout")
    assert rollout.RolloutConfig(name="vllm", seed=3).get("seed", 0) == 3
    assert rollout.RolloutConfig(name="vllm").get("seed", 0) == 0


def test_teacher_target_cache_returns_each_sample_its_own_targets():
    cache = pytest.importorskip("verl.utils.teacher_target_cache")
    cache.clear()
    rep = torch.randn(3, 2, 5, 4)
    sats = [np.full((1, 2), float(i)) for i in range(3)]
    cache.put([7, 2, 9], rep=rep, sats=sats, absent=None)
    order = [9, 7, 2]
    assert torch.equal(torch.stack(cache.take(order, "rep")), rep[[2, 0, 1]])
    assert [a[0, 0] for a in cache.take(order, "sats")] == [2.0, 0.0, 1.0]
    with pytest.raises(KeyError):
        cache.take([7], "rep")
    with pytest.raises(KeyError):
        cache.take([7], "absent")
    cache.clear()
    with pytest.raises(KeyError):
        cache.take([2], "sats")


def test_zero_retention_coefficient_leaves_the_main_advantage():
    rewards = torch.randn(2, 3, 4)
    mask = torch.ones(2, 3)
    domain = np.array(["math", "math"])
    alone, _ = core_algos.compute_token_reward_domain_std_advantage(rewards, mask, domain=domain)
    with_zero, _ = core_algos.compute_token_reward_domain_std_advantage(rewards, mask, domain=domain, retain_rewards=torch.randn(2, 3, 4), retain_coef=0.0)
    assert torch.allclose(alone, with_zero)


def test_replay_layout_puts_one_earlier_block_after_every_three_new_blocks():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prep"))
    from build_stages import replay_layout

    code = replay_layout(21, {"math": 21}, 3)
    assert len(code) == 28 and [d for d, _ in code].count("new") == 21
    assert [b for d, b in code if d == "math"] == [0, 3, 7, 10, 13, 17, 20]
    assert all(code[4 * i + 3][0] == "math" for i in range(7))
    logic = replay_layout(20, {"math": 21, "code": 21}, 3)
    replays = [(d, b) for d, b in logic if d != "new"]
    assert len(logic) == 27 and [d for d, _ in replays] == ["math", "code"] * 3 + ["math"]
    assert [b for d, b in replays if d == "math"] == [0, 7, 13, 20] and [b for d, b in replays if d == "code"] == [0, 10, 20]
    assert logic[-1] == ("math", 20) and logic[-2] == ("new", 19)


def test_aux_gradient_is_scaled_to_the_ratio_of_the_main_norm_and_added():
    balance = pytest.importorskip("verl.utils.aux_grad_balance")
    main = [torch.tensor([3.0, 0.0]), torch.tensor([4.0]), None]
    aux = [torch.tensor([0.0, 1.0]), None, torch.tensor([2.0, 2.0])]
    stats = balance.grad_stats(main, aux)
    assert torch.allclose(stats, torch.tensor([25.0, 9.0, 0.0], dtype=torch.float64))
    scale, coef, metrics = balance.balance_coef(stats, 2.0)
    assert scale == 1.0 and coef == pytest.approx(5.0 / (2.0 * 3.0))
    assert coef == metrics["actor/grad_norm_main"] / (2.0 * metrics["actor/grad_norm_aux"])
    assert metrics["actor/grad_norm_main"] == pytest.approx(5.0) and metrics["actor/grad_norm_aux"] == pytest.approx(3.0)
    params = [torch.nn.Parameter(torch.zeros(2)), torch.nn.Parameter(torch.zeros(1)), torch.nn.Parameter(torch.zeros(2))]
    for p, a in zip(params, aux):
        p.grad = None if a is None else a.clone()
    balance.combine_into_grads(params, main, coef)
    combined_aux = torch.cat([params[0].grad - main[0], params[2].grad])
    assert combined_aux.norm().item() == pytest.approx(5.0 / 2.0)
    assert torch.equal(params[1].grad, main[1])


def test_aux_ratio_below_one_scales_the_main_gradient_and_holds_aux_at_the_main_norm():
    balance = pytest.importorskip("verl.utils.aux_grad_balance")
    main = [torch.tensor([3.0, 0.0]), torch.tensor([4.0]), None]
    aux = [torch.tensor([0.0, 1.0]), None, torch.tensor([2.0, 2.0])]
    scale, coef, metrics = balance.balance_coef(balance.grad_stats(main, aux), 0.5)
    assert scale == 0.5 and metrics["actor/main_grad_scale"] == 0.5 and coef == pytest.approx(5.0 / 3.0)
    params = [torch.nn.Parameter(torch.zeros(2)), torch.nn.Parameter(torch.zeros(1)), torch.nn.Parameter(torch.zeros(2))]
    for p, a in zip(params, aux):
        p.grad = None if a is None else a.clone()
    balance.combine_into_grads(params, [None if m is None else m.clone() for m in main], coef, scale)
    combined_aux = torch.cat([params[0].grad - 0.5 * main[0], params[2].grad])
    assert combined_aux.norm().item() == pytest.approx(5.0)
    assert torch.equal(params[1].grad, 0.5 * main[1])


@pytest.mark.parametrize("second", ["rep", "vrel"])
def test_split_aux_terms_each_reach_the_main_norm(second):
    balance = pytest.importorskip("verl.utils.aux_grad_balance")
    main = [torch.tensor([3.0, 0.0]), torch.tensor([4.0])]
    sats = [torch.tensor([0.0, 0.1]), torch.tensor([0.0])]
    rep = [torch.tensor([20.0, 0.0]), torch.tensor([0.0])]
    params = [torch.nn.Parameter(torch.zeros(2)), torch.nn.Parameter(torch.zeros(1))]
    for p, g in zip(params, sats):
        p.grad = g.clone()
    stats = balance.grad_stats(main, [p.grad for p in params])
    main_sq = stats[0].clone()
    _, c_sats, metrics = balance.balance_coef(stats, 1.0)
    assert set(balance.term_metrics(metrics, "sats")) == {"actor/grad_norm_sats", "actor/sats_grad_coef", "actor/sats_grad_cos"}
    folded = balance.fold_into_main(params, [m.clone() for m in main], c_sats)
    assert all(torch.count_nonzero(p.grad) == 0 for p in params)
    for p, g in zip(params, rep):
        p.grad = g.clone()
    stats = balance.grad_stats(folded, [p.grad for p in params])
    stats[0] = main_sq
    _, c_rep, metrics = balance.balance_coef(stats, 1.0)
    assert set(balance.term_metrics(metrics, second)) == {f"actor/grad_norm_{second}", f"actor/{second}_grad_coef", f"actor/{second}_grad_cos"}
    balance.combine_into_grads(params, folded, c_rep)
    total = torch.cat([p.grad for p in params])
    sats_part = c_sats * torch.cat(sats)
    rep_part = c_rep * torch.cat(rep)
    assert torch.allclose(total, torch.cat(main) + sats_part + rep_part)
    assert sats_part.norm().item() == pytest.approx(5.0) and rep_part.norm().item() == pytest.approx(5.0)


def test_aux_gradient_cosine_and_zero_aux():
    balance = pytest.importorskip("verl.utils.aux_grad_balance")
    stats = balance.grad_stats([torch.tensor([1.0, 1.0])], [torch.tensor([2.0, 0.0])])
    _, _, metrics = balance.balance_coef(stats, 1.0)
    assert metrics["actor/aux_grad_cos"] == pytest.approx(2.0 ** -0.5)
    _, coef, _ = balance.balance_coef(balance.grad_stats([torch.ones(2)], [torch.zeros(2)]), 3.0)
    assert coef == 0.0
    with pytest.raises(ValueError):
        balance.balance_coef(stats, 0.0)


def test_fixed_share_picks_give_each_later_stage_its_own_evenly_spread_blocks():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prep"))
    from build_stages import fixed_share_picks

    pools = {"logic": 20, "math": 21, "code": 21, "safety": 21, "if": 21}
    picks = fixed_share_picks(pools, 3)
    assert set(picks) == {"logic", "math", "code", "safety"}
    assert {d: sorted(picks[d]) for d in picks} == {"logic": [2, 3, 4, 5], "math": [3, 4, 5], "code": [4, 5], "safety": [5]}
    for d, n in (("logic", 20), ("math", 21), ("code", 21), ("safety", 21)):
        flat = [b for stage in picks[d].values() for b in stage]
        assert all(len(stage) == 3 for stage in picks[d].values())
        assert len(set(flat)) == len(flat) and min(flat) == 0 and max(flat) == n - 1
    late = fixed_share_picks(pools, 7, first_stage=3)
    assert {d: sorted(late[d]) for d in late} == {"logic": [3, 4, 5], "math": [3, 4, 5], "code": [4, 5], "safety": [5]}
    assert sorted(b for stage in late["math"].values() for b in stage) == list(range(21))
    assert len(set(b for stage in late["logic"].values() for b in stage)) == 20


def test_fixed_share_layout_spreads_the_replays_after_new_blocks():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prep"))
    from build_stages import fixed_share_layout

    replays = [(d, b) for b in range(3) for d in ("logic", "math", "code", "safety")]
    order = fixed_share_layout(21, replays)
    assert len(order) == 33 and order[0] == ("new", 0) and order[-1] == replays[-1]
    assert [x for x in order if x[0] == "new"] == [("new", i) for i in range(21)]
    assert [x for x in order if x[0] != "new"] == replays
    gaps = [i for i, x in enumerate(order) if x[0] != "new"]
    assert all(order[i - 1][0] == "new" for i in gaps)
    assert fixed_share_layout(21, [("logic", 0), ("logic", 7), ("logic", 14)]) == (
        [("new", i) for i in range(7)] + [("logic", 0)] + [("new", i) for i in range(7, 14)] + [("logic", 7)] + [("new", i) for i in range(14, 21)] + [("logic", 14)]
    )


def test_replay_layout_follows_the_stage_order():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prep"))
    from build_stages import replay_layout

    math = replay_layout(21, {"logic": 20}, 3)
    assert len(math) == 28 and [b for d, b in math if d == "logic"] == [0, 3, 6, 10, 13, 16, 19]
    code = replay_layout(21, {"logic": 20, "math": 21}, 3)
    assert [d for d, _ in code if d != "new"] == ["logic", "math"] * 3 + ["logic"]


def test_previous_only_layout_replays_seven_blocks_of_the_previous_domain_where_shared_replay_sits():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prep"))
    from build_stages import previous_only_layout, replay_layout

    safety = previous_only_layout(21, "code", 21, 7)
    assert len(safety) == 28 and [d for d, _ in safety].count("new") == 21
    assert [(d, b) for d, b in safety if d != "new"] == [("code", b) for b in (0, 3, 7, 10, 13, 17, 20)]
    shared = replay_layout(21, {"logic": 20, "math": 21, "code": 21}, 3)
    assert [i for i, (d, _) in enumerate(safety) if d != "new"] == [i for i, (d, _) in enumerate(shared) if d != "new"]
    assert [b for d, b in previous_only_layout(21, "logic", 20, 7) if d == "logic"] == [0, 3, 6, 10, 13, 16, 19]


def test_joint_layout_takes_every_block_once_with_the_domains_in_turn():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prep"))
    from build_stages import joint_layout

    blocks = {"logic": 20, "math": 21, "code": 21, "safety": 21, "if": 21}
    order = joint_layout(blocks)
    assert len(order) == 104 and len(set(order)) == 104
    assert order[:6] == [("logic", 0), ("math", 0), ("code", 0), ("safety", 0), ("if", 0), ("logic", 1)]
    assert order[-4:] == [("math", 20), ("code", 20), ("safety", 20), ("if", 20)]
    assert {d: sorted(b for x, b in order if x == d) for d in blocks} == {d: list(range(n)) for d, n in blocks.items()}
    assert joint_layout(blocks, 2) == order * 2


@pytest.mark.parametrize("positions", ["last_k", "first_k", "all", "last"])
def test_layer_wise_compaction_matches_compacting_the_stacked_float_repr(positions):
    torch.manual_seed(0)
    hidden = tuple(torch.randn(3, 12, 8, dtype=torch.bfloat16, requires_grad=True) for _ in range(5))
    response_mask = torch.tensor(
        [[1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.float32
    )
    k = dict(last_k=4, first_k=3)
    new = rep_distillation.hidden_states_tuple_to_response_repr(hidden, response_mask, positions, "all", **k)
    layers = rep_distillation.get_rep_distillation_hidden_state_indices(len(hidden), "all")
    old = rep_distillation.stack_layer_response_reprs(
        [rep_distillation._extract_single_layer_response_repr(hidden[i].float(), response_mask, positions) for i in layers]
    )
    if positions in ("first_k", "last_k"):
        old, _ = rep_distillation.compact_response_repr_by_positions(old, response_mask, positions, **k)
    assert new.dtype == old.dtype == torch.float32
    assert torch.equal(new, old)
    upstream = torch.randn_like(new)
    grads_new = torch.autograd.grad(new, hidden, upstream, allow_unused=True)
    grads_old = torch.autograd.grad(old, hidden, upstream, allow_unused=True)
    for a, b in zip(grads_new, grads_old):
        assert (a is None and b is None) or torch.equal(a, b)


def _seekr_tiny_qwen2(seed=0):
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(seed)
    config = transformers.Qwen2Config(
        vocab_size=97, hidden_size=64, intermediate_size=96, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
    )
    model = transformers.Qwen2ForCausalLM(config).float()
    model.config._attn_implementation = "eager"
    return model


def test_compact_region_ids_follow_the_compact_last_k_layout():
    from sats_oprd.regions import assign_regions

    responses = torch.randint(1, 97, (3, 11), generator=torch.Generator().manual_seed(0))
    mask = torch.ones(3, 11, dtype=torch.long)
    mask[1, 6:] = 0
    mask[2, 3:] = 0
    region_ids, _ = assign_regions(responses, mask, mode="window", positions="last_k", last_k=5, window=2)
    positions = torch.arange(11, dtype=torch.float32).expand(3, 11).unsqueeze(-1)
    compact_pos, _ = rep_distillation.compact_response_repr_by_positions(positions, mask, "last_k", 5)
    compact_mask = rep_distillation.build_compact_rep_distillation_position_mask(mask, "last_k", 5)
    compact_ids = rep_distillation.compact_region_ids(region_ids, mask, 5)
    for b in range(3):
        for slot in range(5):
            if compact_mask[b, slot] > 0:
                assert compact_ids[b, slot] == region_ids[b, int(compact_pos[b, slot, 0])] >= 0
            else:
                assert compact_ids[b, slot] == -1


def test_region_pooling_means_each_region_and_masks_absent_ones():
    repr = torch.arange(2 * 2 * 4 * 3, dtype=torch.float32).reshape(2, 2, 4, 3).requires_grad_()
    region_ids = torch.tensor([[0, 0, 1, -1], [2, 2, 2, 0]])
    pooled, present = rep_distillation.pool_repr_over_regions(repr, region_ids)
    assert pooled.shape == (2, 2, 3, 3) and present.tolist() == [[1, 1, 0], [1, 0, 1]]
    assert torch.equal(pooled[0, :, 0], repr[0, :, :2].mean(dim=1)) and torch.equal(pooled[0, :, 1], repr[0, :, 2])
    assert torch.equal(pooled[1, :, 2], repr[1, :, :3].mean(dim=1)) and torch.equal(pooled[1, :, 0], repr[1, :, 3])
    (grad,) = torch.autograd.grad(pooled.sum(), repr)
    assert grad[0, :, :2].eq(0.5).all() and grad[0, :, 3].eq(0).all() and grad[1, :, :3].eq(1 / 3).all()


def test_pooled_rep_loss_matches_normalized_step_means():
    from sats_oprd.regions import assign_regions

    g = torch.Generator().manual_seed(1)
    b, layers, t, d, k = 3, 2, 13, 6, 8
    responses = torch.randint(1, 97, (b, t), generator=g)
    mask = torch.ones(b, t, dtype=torch.long)
    mask[1, 9:] = 0
    mask[2, 5:] = 0
    student, teacher = torch.randn(b, layers, t, d, generator=g), torch.randn(b, layers, t, d, generator=g)
    region_ids, num = assign_regions(responses, mask, mode="window", positions="last_k", last_k=k, window=3)
    compact_ids = rep_distillation.compact_region_ids(region_ids, mask, k)
    pooled = [rep_distillation.pool_repr_over_regions(rep_distillation.compact_response_repr_by_positions(x, mask, "last_k", k)[0], compact_ids) for x in (student, teacher)]
    got = rep_distillation.multi_layer_normalized_mse_loss(pooled[0][0], pooled[1][0], position_mask=pooled[0][1], num_layers=layers)
    per_layer = []
    for layer in range(layers):
        terms = []
        for i in range(b):
            for r in range(int(num[i])):
                sel = region_ids[i] == r
                s_mean = torch.nn.functional.normalize(student[i, layer, sel].mean(dim=0), dim=-1)
                t_mean = torch.nn.functional.normalize(teacher[i, layer, sel].mean(dim=0), dim=-1)
                terms.append(((s_mean - t_mean) ** 2).mean())
        per_layer.append(torch.stack(terms).mean())
    assert torch.allclose(got, torch.stack(per_layer).mean(), rtol=1e-6, atol=1e-7)


def test_seekr_rows_equal_full_causal_softmax_rows_with_gqa():
    from sats_oprd.attention import region_pooled_attention

    torch.manual_seed(0)
    q, k = torch.randn(10, 4, 8), torch.randn(10, 2, 8)
    q_pos = torch.tensor([3, 6, 9])
    rows = region_pooled_attention(q[q_pos], k, q_pos, torch.arange(3), 3, scaling=8**-0.5)
    assert rows.shape == (3, 4, 10)
    for r, i in enumerate(q_pos.tolist()):
        for h in range(4):
            logits = (k[: i + 1, h // 2] @ q[i, h]) * 8**-0.5
            expected = torch.zeros(10)
            expected[: i + 1] = logits.softmax(dim=-1)
            torch.testing.assert_close(rows[r, h], expected)


def test_seekr_loss_is_zero_against_itself_and_averages_rows_per_layer_then_layers():
    from sats_oprd.seekr import seekr_attention_loss

    torch.manual_seed(0)
    student = torch.randn(2, 1, 3, 3, 5).softmax(dim=-1)
    teacher = torch.randn(2, 1, 3, 3, 5).softmax(dim=-1)
    valid = torch.tensor([[True, True, True], [True, True, False]])
    pairs = [(0, 1), (0, 2), (2, 0)]
    zero, _ = seekr_attention_loss(student, student.clone(), valid, pairs)
    assert abs(zero.item()) < 1e-6
    loss, metrics = seekr_attention_loss(student, teacher, valid, pairs)
    rows = (teacher * (teacher.log() - student.log())).sum(dim=-1)[:, 0]
    layer0 = rows[:, :, :2][valid].mean()
    layer2 = rows[:, :, 2][valid].mean()
    torch.testing.assert_close(loss, (layer0 + layer2) / 2)
    assert metrics["seekr/num_queries"] == 2.5


def test_seekr_selection_keeps_the_top_layers_then_the_top_cells_inside_them():
    from sats_oprd.seekr import select_heads

    importance = torch.tensor([[5.0, 0.0, 0.0], [1.0, 1.0, 1.0], [4.0, 4.0, 0.0], [0.0, 0.0, 2.5]])
    assert select_heads(importance, layer_budget=2, head_budget=3) == [(0, 0), (2, 0), (2, 1)]


def test_sampled_regions_pick_seeded_response_positions():
    from sats_oprd.regions import assign_regions

    g = torch.Generator().manual_seed(0)
    responses = torch.randint(1, 97, (2, 12), generator=g)
    mask = torch.ones(2, 12, dtype=torch.long)
    mask[1, 5:] = 0
    kw = dict(mode="sampled", sample_queries=4, sample_seed=3)
    ids, num = assign_regions(responses, mask, **kw)
    assert num.tolist() == [4, 4]
    assert ids[0][ids[0] >= 0].tolist() == [0, 1, 2, 3] and (ids[1, 5:] == -1).all()
    assert torch.equal(ids, assign_regions(responses, mask, **kw)[0])
    all_ids, all_num = assign_regions(responses, mask, mode="sampled", sample_queries=50)
    assert all_num.tolist() == [12, 5] and all_ids[1, :5].tolist() == [0, 1, 2, 3, 4]


def _seekr_micro_batch(queries):
    from sats_oprd.integration import REGION_KEY
    from sats_oprd.regions import assign_regions

    g = torch.Generator().manual_seed(11)
    input_ids = torch.randint(1, 97, (2, 14), generator=g)
    attention_mask = torch.ones(2, 14, dtype=torch.long)
    attention_mask[0, :2] = 0
    attention_mask[1, -3:] = 0
    position_ids = (attention_mask.cumsum(-1) - 1).clamp(min=0)
    response_mask = attention_mask[:, 5:]
    region_ids, _ = assign_regions(input_ids[:, 5:], response_mask, mode="sampled", sample_queries=queries)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "position_ids": position_ids,
            "response_mask": response_mask, REGION_KEY: region_ids}


def test_seekr_student_loss_is_zero_against_itself_and_reaches_the_selected_layer_under_checkpointing(tmp_path):
    import json

    from sats_oprd.capture import QKCapture, pool_captured_attention
    from sats_oprd.config import SatsConfig
    from sats_oprd.integration import REGION_KEY, TEACHER_KEY, object_array, pooled_from_capture, student_loss, teacher_targets
    from sats_oprd.seekr import select_pairs

    heads = tmp_path / "heads.json"
    heads.write_text(json.dumps({"heads": {"math": [[3, 1], [1, 0], [3, 3]]}}))
    cfg = SatsConfig(regions="sampled", loss="seekr", key_bin=1, layers="1,3", sample_queries=3, seekr_heads=str(heads), seekr_domain="math")
    mb = _seekr_micro_batch(cfg.sample_queries)
    inputs = {k: mb[k] for k in ("input_ids", "attention_mask", "position_ids")}

    def record(model):
        capture = QKCapture(model, [1, 3])
        with capture.recording():
            model(**inputs)
        return capture

    teacher_model = _seekr_tiny_qwen2(seed=1).eval()
    with torch.no_grad():
        capture = record(teacher_model)
        pooled = pooled_from_capture(capture, mb, cfg, packed=False)
        capture = record(teacher_model)
        full = pool_captured_attention(capture.take(), capture, mb["attention_mask"], mb["response_mask"], mb[REGION_KEY],
                                       num_regions_max=3, n_bins=pooled.size(-1), key_bin=1, packed=False)
    assert pooled.shape[:4] == (2, 1, 3, 3)
    torch.testing.assert_close(pooled, select_pairs(full, [1, 3], [(1, 0), (3, 1), (3, 3)]), atol=0, rtol=0)
    mb[TEACHER_KEY] = object_array(teacher_targets(pooled, mb[REGION_KEY], mb["attention_mask"], cfg))

    for seed, zero in ((1, True), (0, False)):
        student_model = _seekr_tiny_qwen2(seed=seed)
        student_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        student_model.train()
        loss, metrics = student_loss(record(student_model), mb, cfg, packed=False)
        if zero:
            assert abs(loss.item()) < 1e-6
            continue
        assert loss.item() > 0 and metrics["seekr/num_queries"] == 3
        loss.backward()
        assert student_model.model.layers[3].self_attn.q_proj.weight.grad.abs().sum() > 0


def test_seekr_gradient_probe_matches_eager_attention_gradient_with_and_without_checkpointing():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prep"))
    from seekr_heads import AttnGradProbe

    model = _seekr_tiny_qwen2(seed=2).eval()
    ids = torch.randint(1, 97, (1, 12), generator=torch.Generator().manual_seed(5))
    q_pos = torch.tensor([4, 7, 10])
    probe = AttnGradProbe(model)
    out = model(input_ids=ids, output_attentions=True)
    for attn in out.attentions:
        attn.retain_grad()
    out.logits.float().pow(2).mean().backward()
    reference = torch.stack([a.grad[0][:, q_pos, :11].pow(2).mean(dim=(1, 2)) for a in out.attentions])
    torch.testing.assert_close(probe.sensitivity(q_pos), reference)
    probe.remove()

    model.zero_grad(set_to_none=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    probe = AttnGradProbe(model)
    model(input_ids=ids).logits.float().pow(2).mean().backward()
    torch.testing.assert_close(probe.sensitivity(q_pos), reference)
    probe.remove()


def test_seekr_stage_importance_sees_no_forgetting_without_change_and_normalises_sensitivity():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prep"))
    from seekr_heads import stage_importance

    start, teacher = _seekr_tiny_qwen2(seed=0).eval(), _seekr_tiny_qwen2(seed=1).eval()
    end = _seekr_tiny_qwen2(seed=0)
    end.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    end.train()
    g = torch.Generator().manual_seed(7)
    sequences = [(torch.randint(1, 97, (16,), generator=g), 5), (torch.randint(1, 97, (12,), generator=g), 4)]
    sens, forget = stage_importance(start, end, teacher, sequences, queries=4, seed=0)
    assert sens.shape == forget.shape == (4, 4)
    torch.testing.assert_close(sens.sum(dim=1), torch.ones(4))
    assert forget.abs().max() < 1e-10
