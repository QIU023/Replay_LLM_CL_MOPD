"""Store expert responses for rehearsal: for each listed stage, that stage's expert answers every prompt of the stage file N times with the student rollout's sampling, one vLLM engine per GPU, on the prompt token ids training builds."""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path


def prompt_ids(stage_file: str, tokenizer_path: str, max_prompt_length: int):
    import pandas as pd
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_path)
    rows = []
    for _, r in pd.read_parquet(stage_file).iterrows():
        text = tok.apply_chat_template(list(r["prompt"]), add_generation_prompt=True, tokenize=False, enable_thinking=False)
        ids = tok.encode(text, add_special_tokens=False)
        assert len(ids) <= max_prompt_length, (r["extra_info"]["index"], len(ids))
        rows.append((r["extra_info"]["index"], ids))
    return rows


def worker(gpu, model, rows, out_path, n, max_tokens, seed, max_model_len):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    from vllm import LLM, SamplingParams, TokensPrompt

    llm = LLM(model=model, tensor_parallel_size=1, gpu_memory_utilization=0.9, max_model_len=max_model_len, seed=seed, enable_prefix_caching=True)
    params = SamplingParams(n=n, temperature=1.0, top_p=1.0, top_k=-1, max_tokens=max_tokens)
    outputs = llm.generate([TokensPrompt(prompt_token_ids=ids) for _, ids in rows], params)
    with open(out_path, "w") as f:
        for (index, _), out in zip(rows, outputs):
            for k, c in enumerate(out.outputs):
                f.write(json.dumps({"index": index, "sample": k, "token_ids": list(c.token_ids), "finish_reason": c.finish_reason, "text": c.text}) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", required=True, help="stage directory")
    ap.add_argument("--plan", required=True, help="comma list of stage_file:expert_dir, e.g. stage1_logic:/models/Nemotron...")
    ap.add_argument("--tokenizer", required=True, help="the student, whose chat template training applies")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--max_tokens", type=int, default=16384)
    ap.add_argument("--max_prompt_length", type=int, default=2048)
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gpus = args.gpus.split(",")
    ctx = mp.get_context("spawn")
    for item in args.plan.split(","):
        stage, model = item.split(":", 1)
        final = out / f"{stage}_expert.jsonl"
        if final.exists():
            print("KEPT", final)
            continue
        rows = prompt_ids(f"{args.stages}/{stage}.parquet", args.tokenizer, args.max_prompt_length)
        parts = [out / f"{stage}_expert.gpu{g}.jsonl" for g in gpus]
        procs = [ctx.Process(target=worker, args=(g, model, rows[i :: len(gpus)], str(p), args.n, args.max_tokens, args.seed,
                                                  args.max_prompt_length + args.max_tokens)) for i, (g, p) in enumerate(zip(gpus, parts))]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
        assert all(p.exitcode == 0 for p in procs), [p.exitcode for p in procs]
        with open(final, "w") as f:
            for p in parts:
                f.write(p.read_text())
                p.unlink()
        recs = [json.loads(line) for line in open(final)]
        done = sum(r["finish_reason"] == "stop" for r in recs)
        per_prompt = {}
        for r in recs:
            per_prompt[r["index"]] = per_prompt.get(r["index"], 0) + (r["finish_reason"] == "stop")
        print(f"STORED {stage}: {len(rows)} prompts, {len(recs)} responses, {done} ended normally, {sum(v == 0 for v in per_prompt.values())} prompts without one")


if __name__ == "__main__":
    main()
