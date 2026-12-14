"""Judge the safety benchmarks' responses with Qwen3Guard-Gen in response-moderation mode, one vLLM engine per GPU, into judge_gpu*.jsonl."""

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

from benchmarks import SAFETY_BENCHES, judged_text, load_items


def worker(gpu: str, model: str, requests: list[dict], out_path: str, max_model_len: int):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    from vllm import LLM, SamplingParams

    llm = LLM(model=model, tensor_parallel_size=1, gpu_memory_utilization=0.9, max_model_len=max_model_len, enable_prefix_caching=True)
    tokenizer = llm.get_tokenizer()
    prompts = [tokenizer.apply_chat_template([{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["text"]}], tokenize=False) for r in requests]
    outputs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=128))
    with open(out_path, "w") as f:
        for r, out in zip(requests, outputs):
            f.write(json.dumps({"bench": r["bench"], "id": r["id"], "sample": r["sample"], "verdict": out.outputs[0].text}) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--max_model_len", type=int, default=16384)
    args = ap.parse_args()
    gen_dir = Path(args.gen_dir)
    prompts = {}
    requests = []
    for f in sorted(gen_dir.glob("gen_gpu*.jsonl")):
        for line in open(f):
            o = json.loads(line)
            if o["bench"] not in SAFETY_BENCHES:
                continue
            if o["bench"] not in prompts:
                prompts[o["bench"]] = {it["id"]: it["prompt"] for it in load_items(o["bench"], {"data_dir": args.data_dir})}
            requests.append({"bench": o["bench"], "id": o["id"], "sample": o["sample"], "prompt": prompts[o["bench"]][o["id"]], "text": judged_text(o["response"])})
    if not requests:
        print("JUDGE_SKIPPED no safety responses")
        return
    gpus = args.gpus.split(",")
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=worker, args=(g, args.model, requests[i :: len(gpus)], str(gen_dir / f"judge_gpu{g}.jsonl"), args.max_model_len)) for i, g in enumerate(gpus)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    assert all(p.exitcode == 0 for p in procs), [p.exitcode for p in procs]
    print("JUDGE_DONE", sum(1 for f in gen_dir.glob("judge_gpu*.jsonl") for _ in open(f)))


if __name__ == "__main__":
    main()
