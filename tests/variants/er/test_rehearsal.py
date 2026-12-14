"""Rehearsal steps: stored expert responses replace the rollout like the vLLM rollout output, missing slots are masked out, and unit advantages on the response tokens give the token-mean cross-entropy."""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

TREE = Path(os.environ.get("LASTOPD_ER", Path(__file__).resolve().parents[3] / "LastOPD-er")).resolve()
sys.path.insert(0, str(TREE / "verl"))
verl = pytest.importorskip("verl")
if not Path(verl.__file__).resolve().is_relative_to(TREE):
    pytest.skip(f"needs verl from {TREE}: run python -m pytest tests/variants/er on its own", allow_module_level=True)
OmegaConf = pytest.importorskip("omegaconf").OmegaConf
from verl import DataProto  # noqa: E402
from verl.trainer.ppo.core_algos import agg_loss, compute_policy_loss_vanilla  # noqa: E402
from verl.trainer.ppo.ray_trainer import RayPPOTrainer  # noqa: E402

EOS = PAD = 9


def host(tmp_path, n=2, max_len=6):
    store = tmp_path / "s.jsonl"
    rows = [{"index": "a-0", "sample": 1, "token_ids": [5, 6, EOS], "finish_reason": "stop"},
            {"index": "a-0", "sample": 0, "token_ids": [3, EOS], "finish_reason": "stop"},
            {"index": "a-1", "sample": 0, "token_ids": [7, 7, 7, 7, 7, 7], "finish_reason": "length"},
            {"index": "a-1", "sample": 1, "token_ids": [4, EOS], "finish_reason": "stop"}]
    store.write_text("\n".join(json.dumps(r) for r in rows))
    cfg = OmegaConf.create({"reward_model": {"model": {"rehearsal_files": [str(store)]}},
                            "actor_rollout_ref": {"rollout": {"n": n, "response_length": max_len}}})
    return SimpleNamespace(config=cfg, tokenizer=SimpleNamespace(pad_token_id=PAD, eos_token_id=EOS),
                           _rehearsal_store=lambda: RayPPOTrainer._rehearsal_store(h))


h = None


def build(tmp_path):
    global h
    h = host(tmp_path)
    prompts = torch.tensor([[PAD, 1, 2], [1, 2, 3]])
    prompt_mask = torch.tensor([[0, 1, 1], [1, 1, 1]])
    pos = torch.tensor([[0, 0, 1], [0, 1, 2]])
    gen = DataProto.from_dict(tensors={"input_ids": prompts, "attention_mask": prompt_mask, "position_ids": pos},
                              non_tensors={"raw_prompt_ids": np.array([[1, 2], [1, 2, 3]], dtype=object), "domain": np.array(["a", "a"], dtype=object)})
    gen = gen.repeat(repeat_times=2, interleave=True)
    batch = DataProto.from_dict(tensors={"x": torch.zeros(2)}, non_tensors={"extra_info": np.array([{"index": "a-0"}, {"index": "a-1"}], dtype=object)})
    return RayPPOTrainer._rehearsal_rollout(h, gen, batch)


def test_stored_responses_replace_the_rollout(tmp_path):
    out = build(tmp_path)
    assert out.batch["responses"].tolist() == [[3, EOS, PAD, PAD, PAD, PAD], [5, 6, EOS, PAD, PAD, PAD], [4, EOS, PAD, PAD, PAD, PAD], [PAD] * 6]
    resp_mask = out.batch["attention_mask"][:, 3:]
    assert resp_mask.tolist() == [[1, 1, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0], [1, 1, 0, 0, 0, 0], [0] * 6]
    assert out.batch["position_ids"][0].tolist() == [0, 0, 1, 2, 3, 4, 5, 6, 7]
    assert torch.equal(out.batch["input_ids"][:, :3], out.batch["prompts"])
    assert "raw_prompt_ids" not in out.non_tensor_batch and "domain" in out.non_tensor_batch
    assert out.meta_info["timing"] == {}


def test_unit_advantages_on_response_tokens_give_token_mean_cross_entropy(tmp_path):
    out = build(tmp_path)
    out.batch["response_mask"] = out.batch["attention_mask"][:, 3:]
    metrics = {}
    rewards, extra = RayPPOTrainer._rehearsal_targets(h, out, metrics)
    assert rewards.shape == (4, 6, 1) and extra == {}
    assert torch.equal(out.batch["student_top_k_ids"][..., 0], out.batch["responses"])
    assert metrics == {"latent_mopd/rehearsal_responses": 3, "latent_mopd/rehearsal_tokens": 7}
    logp = torch.log_softmax(torch.randn(4, 6, 12), -1)
    picked = torch.gather(logp, -1, out.batch["student_top_k_ids"])
    adv = out.batch["response_mask"].unsqueeze(-1).float()
    cfg = OmegaConf.create({"clip_ratio": 0.2, "clip_ratio_low": 0.2, "clip_ratio_high": 0.2, "clip_ratio_c": 3.0, "ppo_epochs": 1})
    loss, _ = compute_policy_loss_vanilla(old_log_prob=picked.detach(), log_prob=picked, advantages=adv, response_mask=out.batch["response_mask"],
                                          loss_agg_mode="token-mean", config=cfg)
    ce = agg_loss(loss_mat=-picked[..., 0], loss_mask=out.batch["response_mask"], loss_agg_mode="token-mean")
    assert torch.allclose(loss, ce)
