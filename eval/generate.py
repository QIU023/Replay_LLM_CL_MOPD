"""Generate responses for the evaluation suite of eval/benchmarks.py with one vLLM engine per GPU."""

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

from benchmarks import DEFAULT_BENCHES, SETTINGS, chat_prompt, load_items


def worker(gpu: str, model: str, requests: list[dict], out_path: str, seed: int, max_model_len: int):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    from vllm import LLM, SamplingParams

    llm = LLM(model=model, tensor_parallel_size=1, gpu_memory_utilization=0.9, max_model_len=max_model_len, seed=seed, enable_prefix_caching=True)
    tokenizer = llm.get_tokenizer()
    prompts = [chat_prompt(r, tokenizer) for r in requests]
    params = [SamplingParams(n=r["n"], temperature=r["temperature"], top_p=r["top_p"], max_tokens=r["max_tokens"]) for r in requests]
    outputs = llm.generate(prompts, params)
    with open(out_path, "w") as f:
        for r, out in zip(requests, outputs):
            for k, c in enumerate(out.outputs):
                f.write(json.dumps({"bench": r["bench"], "id": r["id"], "sample": k, "response": c.text,
                                    "finish_reason": c.finish_reason, "length": len(c.token_ids), "prompt_tokens": len(out.prompt_token_ids)}) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--benches", default=",".join(DEFAULT_BENCHES))
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_model_len", type=int, default=36864)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max_tokens_cap", type=int, default=0)
    ap.add_argument("--math_dir", required=True)
    ap.add_argument("--data_dir", required=True)
    args = ap.parse_args()
    paths = {
        "math_dir": args.math_dir,
        "mbpp_plus": f"{args.data_dir}/mbpp_plus.jsonl",
        "lcb_easy": f"{args.data_dir}/lcb_easy.jsonl",
        "bbh_dir": f"{args.data_dir}/bbh",
        "musr_dir": f"{args.data_dir}/MuSR",
        "gym": f"{args.data_dir}/gym_eval.jsonl",
        "data_dir": args.data_dir,
    }
    requests = []
    for bench in args.benches.split(","):
        n, temperature, top_p, max_tokens = SETTINGS[bench]
        items = load_items(bench, paths)
        if args.limit:
            items, n = items[:: max(1, len(items) // args.limit)][: args.limit], 1
        if args.max_tokens_cap:
            max_tokens = min(max_tokens, args.max_tokens_cap)
        for item in items:
            requests.append({"bench": bench, "id": item["id"], "prompt": item["prompt"], "system": item.get("system"), "n": n, "temperature": temperature, "top_p": top_p, "max_tokens": max_tokens})
    requests.sort(key=lambda r: -r["n"] * r["max_tokens"])
    gpus = args.gpus.split(",")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "requests.json").write_text(json.dumps({"model": args.model, "seed": args.seed, "benches": args.benches, "requests": len(requests),
                                                  "samples": sum(r["n"] for r in requests)}))
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=worker, args=(g, args.model, requests[i :: len(gpus)], str(out / f"gen_gpu{g}.jsonl"), args.seed, args.max_model_len)) for i, g in enumerate(gpus)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    assert all(p.exitcode == 0 for p in procs), [p.exitcode for p in procs]
    print("GENERATION_DONE", sum(1 for f in out.glob("gen_gpu*.jsonl") for _ in open(f)))


if __name__ == "__main__":
    main()
