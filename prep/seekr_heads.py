"""SEEKR head selection after one stage: per-head task sensitivity times forgettability on the stage's prompts, accumulated over stages, written as JSON for sats_seekr_heads."""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

from sats_oprd.attention import region_pooled_attention
from sats_oprd.capture import QKCapture, find_attention_modules, sample_qk
from sats_oprd.regions import sample_regions
from sats_oprd.seekr import select_heads

SEEKR_LAYER_SHARE = 24 / 32
SEEKR_HEAD_SHARE = 128 / 1024


def query_positions(ids: torch.Tensor, prompt_len: int, queries: int, seed: int) -> torch.Tensor:
    """Absolute positions of the sampled response queries of one sequence, as the trainer's sampled regions pick them."""
    responses = ids[None, prompt_len:]
    region_ids, _ = sample_regions(responses, torch.ones_like(responses), queries, seed)
    return prompt_len + torch.nonzero(region_ids[0] >= 0).squeeze(-1)


def attention_rows(store: dict, capture: QKCapture, q_pos: torch.Tensor, seq_len: int) -> torch.Tensor:
    """(layers, queries, heads, keys) attention rows of the sampled queries from one captured forward."""
    idx = torch.arange(seq_len, device=q_pos.device)
    regions = torch.arange(q_pos.numel(), device=q_pos.device)
    rows = []
    for layer in capture.layers:
        q, k = sample_qk(store[layer], capture, idx, q_pos)
        rows.append(region_pooled_attention(q.detach(), k.detach(), q_pos, regions, q_pos.numel(), scaling=capture.scaling))
    return torch.stack(rows)


class AttnGradProbe:
    """Record each layer's value states and the gradient reaching its output projection, giving dL/dA = g_i . v_j per head."""

    def __init__(self, model):
        self.attn = find_attention_modules(model)
        self.values, self.grads = {}, {}
        self.handles = []
        for layer, attn in self.attn.items():
            self.handles.append(attn.v_proj.register_forward_hook(self._value_hook(layer)))
            self.handles.append(attn.o_proj.register_full_backward_hook(self._grad_hook(layer)))

    def _value_hook(self, layer):
        def hook(module, args, output):
            self.values[layer] = output.detach()

        return hook

    def _grad_hook(self, layer):
        def hook(module, grad_input, grad_output):
            if grad_input[0] is not None:
                self.grads[layer] = grad_input[0].detach()

        return hook

    def sensitivity(self, q_pos: torch.Tensor) -> torch.Tensor:
        """(layers, heads) mean of (dL/dA)^2 over the sampled rows and the keys up to the last one."""
        out = []
        for layer in sorted(self.attn):
            config = self.attn[layer].config
            heads, kv_heads = config.num_attention_heads, config.num_key_value_heads
            head_dim = self.attn[layer].head_dim
            g = self.grads[layer].reshape(-1, heads, head_dim)[q_pos].float()
            v = self.values[layer].reshape(-1, kv_heads, head_dim)[: int(q_pos.max()) + 1].float()
            v = v.repeat_interleave(heads // kv_heads, dim=1)
            out.append(torch.einsum("qhd,khd->hqk", g, v).pow(2).mean(dim=(1, 2)))
        return torch.stack(out)

    def remove(self):
        for handle in self.handles:
            handle.remove()


def opd_loss(student, teacher, ids: torch.Tensor, prompt_len: int, chunk: int = 1024) -> torch.Tensor:
    """Mean full-vocabulary KL(student || teacher) over the response tokens, the token-level OPD objective."""
    hidden = student.model(input_ids=ids[None]).last_hidden_state[0, prompt_len - 1 : -1]
    with torch.no_grad():
        teacher_hidden = teacher.model(input_ids=ids[None]).last_hidden_state[0, prompt_len - 1 : -1]

    def kl(h, th):
        s = F.log_softmax(student.lm_head(h).float(), dim=-1)
        t = F.log_softmax(teacher.lm_head(th).float(), dim=-1)
        return (s.exp() * (s - t)).sum()

    total = sum(checkpoint(kl, hidden[i : i + chunk], teacher_hidden[i : i + chunk], use_reentrant=False) for i in range(0, hidden.size(0), chunk))
    return total / hidden.size(0)


def stage_importance(start, end, teacher, sequences, queries: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-head (sensitivity, forgettability), each (layers, heads): sensitivity averaged over sequences and normalised per layer."""
    num_layers = end.config.num_hidden_layers
    layers = list(range(num_layers))
    start_capture, end_capture = QKCapture(start, layers), QKCapture(end, layers)
    probe = AttnGradProbe(end)
    sens = forget = 0.0
    try:
        for ids, prompt_len in sequences:
            q_pos = query_positions(ids, prompt_len, queries, seed)
            with torch.no_grad(), start_capture.recording():
                start.model(input_ids=ids[None])
            before = attention_rows(start_capture.take(), start_capture, q_pos, ids.numel())
            end.zero_grad(set_to_none=True)
            with end_capture.recording():
                loss = opd_loss(end, teacher, ids, prompt_len)
            after = attention_rows(end_capture.take(), end_capture, q_pos, ids.numel())
            loss.backward()
            end.zero_grad(set_to_none=True)
            forget = forget + (before - after).pow(2).mean(dim=(1, 3))
            sens = sens + probe.sensitivity(q_pos)
            del before, after
    finally:
        probe.remove()
        start_capture.remove()
        end_capture.remove()
    sens = sens / len(sequences)
    return sens / sens.sum(dim=1, keepdim=True), forget / len(sequences)


def _generate(model_path, prompts, max_tokens, seed, out_path):
    from vllm import LLM, SamplingParams

    llm = LLM(model=model_path, dtype="bfloat16", seed=seed, gpu_memory_utilization=0.6, max_model_len=max(len(p) for p in prompts) + max_tokens)
    params = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=max_tokens, seed=seed)
    outputs = llm.generate([{"prompt_token_ids": p} for p in prompts], params)
    Path(out_path).write_text(json.dumps([list(o.outputs[0].token_ids) for o in outputs]))


def generate(model_path, prompts, max_tokens, seed, out_path):
    """One sampled response per prompt from the stage-end model, in a child process so vLLM frees the GPU."""
    proc = mp.get_context("spawn").Process(target=_generate, args=(model_path, prompts, max_tokens, seed, out_path))
    proc.start()
    proc.join()
    if proc.exitcode != 0:
        raise RuntimeError(f"generation exited with {proc.exitcode}")
    return json.loads(Path(out_path).read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help="model at the start of the stage")
    ap.add_argument("--end", required=True, help="model at the end of the stage")
    ap.add_argument("--teacher", required=True, help="the stage's domain teacher")
    ap.add_argument("--data", required=True, help="parquet holding the stage's prompts")
    ap.add_argument("--domain", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prev", default=None, help="the previous stage's output, whose importance this stage adds to")
    ap.add_argument("--prompts", type=int, default=32)
    ap.add_argument("--queries", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_tokens", type=int, default=16384)
    ap.add_argument("--layer_budget", type=int, default=None)
    ap.add_argument("--head_budget", type=int, default=None)
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.end)
    frame = pd.read_parquet(args.data)
    frame = frame[frame["domain"] == args.domain].head(args.prompts)
    prompts = [
        tokenizer(tokenizer.apply_chat_template(list(p), add_generation_prompt=True, tokenize=False, enable_thinking=False), add_special_tokens=False).input_ids
        for p in frame["prompt"]
    ]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    responses = generate(args.end, prompts, args.max_tokens, args.seed, out.with_suffix(".responses.json"))
    device = torch.device("cuda")
    sequences = [(torch.tensor(p + r, device=device), len(p)) for p, r in zip(prompts, responses) if r]

    def load(path):
        return AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(device)

    start, end, teacher = load(args.start), load(args.end), load(args.teacher)
    end.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    end.train()
    for p in list(start.parameters()) + list(teacher.parameters()):
        p.requires_grad_(False)
    sens, forget = stage_importance(start, end, teacher, sequences, args.queries, args.seed)

    record = json.loads(Path(args.prev).read_text()) if args.prev else {"importance": None, "heads": {}, "stages": []}
    importance = sens.cpu() * forget.cpu()
    if record["importance"] is not None:
        importance = importance + torch.tensor(record["importance"])
    num_layers, num_heads = importance.shape
    layer_budget = args.layer_budget or round(SEEKR_LAYER_SHARE * num_layers)
    head_budget = args.head_budget or round(SEEKR_HEAD_SHARE * num_layers * num_heads)
    record["importance"] = importance.tolist()
    record["heads"][args.domain] = [list(p) for p in select_heads(importance, layer_budget, head_budget)]
    record["stages"].append(
        {
            "domain": args.domain,
            "start": args.start,
            "end": args.end,
            "teacher": args.teacher,
            "sequences": len(sequences),
            "queries": args.queries,
            "seed": args.seed,
            "layer_budget": layer_budget,
            "head_budget": head_budget,
            "sensitivity": sens.cpu().tolist(),
            "forgettability": forget.cpu().tolist(),
        }
    )
    out.write_text(json.dumps(record))
    print(f"SEEKR_HEADS {args.domain} {len(record['heads'][args.domain])} heads in {len({l for l, _ in record['heads'][args.domain]})} layers -> {out}")


if __name__ == "__main__":
    main()
