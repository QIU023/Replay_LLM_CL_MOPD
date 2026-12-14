"""Mixed-domain batches: every sample is scored by its own domain's teacher and the outputs come back in batch order."""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

TREE = Path(os.environ.get("LASTOPD_C1", Path(__file__).resolve().parents[3] / "LastOPD-c1")).resolve()
sys.path.insert(0, str(TREE / "verl"))
verl = pytest.importorskip("verl")
if not Path(verl.__file__).resolve().is_relative_to(TREE):
    pytest.skip(f"needs verl from {TREE}: run python -m pytest tests/variants/c1 on its own", allow_module_level=True)
OmegaConf = pytest.importorskip("omegaconf").OmegaConf
from verl import DataProto  # noqa: E402
from verl.trainer.ppo.ray_trainer import RayPPOTrainer  # noqa: E402

DOMAINS = ["logic", "math", "code", "safety", "if"]


class FakeRM:
    world_size = 4

    def __init__(self):
        self.calls = []

    def compute_rm_score(self, data):
        assert len(data) % self.world_size == 0
        t = data.meta_info["teacher_idx"]
        self.calls.append((t, len(data)))
        value = data.batch["row_id"].float().unsqueeze(-1).unsqueeze(-1) + 1000.0 * t
        return DataProto.from_dict(tensors={"teacher_on_student_log_probs": value.expand(-1, 3, 2).clone()})


def make_batch(domains):
    n = len(domains)
    return DataProto.from_dict(tensors={"row_id": torch.arange(n), "responses": torch.zeros(n, 3, dtype=torch.long)},
                               non_tensors={"domain": np.array(domains, dtype=object)}, meta_info={"global_steps": 1})


def test_every_sample_goes_to_its_domain_teacher_in_batch_order():
    rng = np.random.default_rng(0)
    domains = [DOMAINS[i] for i in rng.permutation(np.repeat(np.arange(5), [6, 7, 7, 6, 6]))]
    rm = FakeRM()
    host = SimpleNamespace(config=OmegaConf.create({"reward_model": {"model": {}}}), rm_wg=rm)
    metrics = {}
    out = RayPPOTrainer._routed_rm_score(host, make_batch(domains), DOMAINS, metrics)
    got = out.batch["teacher_on_student_log_probs"][:, 0, 0]
    want = torch.tensor([i + 1000.0 * DOMAINS.index(d) for i, d in enumerate(domains)])
    assert torch.equal(got, want)
    assert [t for t, _ in rm.calls] == [0, 1, 2, 3, 4]
    assert {k.split("/")[-1]: v for k, v in metrics.items()} == {"logic": 6, "math": 7, "code": 7, "safety": 6, "if": 6}


def test_domain_without_teacher_is_rejected():
    host = SimpleNamespace(config=OmegaConf.create({"reward_model": {"model": {}}}), rm_wg=FakeRM())
    try:
        RayPPOTrainer._routed_rm_score(host, make_batch(["logic", "medical"]), DOMAINS, {})
    except AssertionError:
        return
    raise AssertionError("a domain without a teacher passed")
