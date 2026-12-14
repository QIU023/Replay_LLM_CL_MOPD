"""Build the training pool of the Latent-MOPD setting (domain-pure blocks of 32) for math, code and the logic tasks of the GYM evaluation set."""

import argparse
import json
import multiprocessing as mp
import re
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

PER_DOMAIN = 5952
BLOCK = 32
GYM_TASKS = 38
GYM_PER_TASK = 25
GYM_SEED = 4242
TRAIN_SEED = 1
EXCLUDED_TASKS = {"arc_1d", "arc_agi", "rearc", "codeio", "composite"}
CODE_TEMPLATE = (
    "You are a helpful and harmless assistant. You should think step-by-step before responding to the instruction below.\n\n"
    "Please use python programming language only.\n\n"
    "You must use ```python for just the final solution code block with the following format:\n"
    "```python\n# Your code here\n```\n\n{question}"
)


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def prompt_tokens(tokenizer, content: str) -> int:
    messages = [{"role": "user", "content": content}]
    return len(tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, enable_thinking=False))


def logic_prompt(question: str) -> str:
    from reasoning_gym.utils import SYSTEM_PROMPTS

    return f"{SYSTEM_PROMPTS['default']}\n\n{question}"


def _generate(args):
    name, seed, size = args
    import reasoning_gym

    try:
        data = reasoning_gym.create_dataset(name, seed=seed, size=size)
        return name, [{"question": item["question"], "answer": item["answer"], "metadata": item["metadata"]} for item in data]
    except Exception as err:
        return name, repr(err)


def generate(names, seed, size, timeout):
    results = {}
    with mp.Pool(16) as pool:
        handles = {name: pool.apply_async(_generate, ((name, seed, size),)) for name in names}
        for name, handle in handles.items():
            try:
                results[name] = handle.get(timeout=timeout)[1]
            except mp.TimeoutError:
                results[name] = "timeout"
    return results


def eval_texts(eval_dir: Path) -> set[str]:
    texts = set()
    for path in eval_dir.glob("*/test.parquet"):
        df = pd.read_parquet(path)
        if "prompt" in df.columns:
            texts.update(norm(messages[0]["content"]) for messages in df["prompt"])
        for column in ("problem", "question"):
            if column in df.columns:
                texts.update(norm(text) for text in df[column])
    return texts


def build_math(dapo: Path, tokenizer, eval_problems: list[str], limit: int):
    df = pd.read_parquet(dapo)
    seen, rows, stats = set(), [], {"rows": len(df), "duplicate": 0, "overlong": 0, "eval_overlap": 0}
    for row in df.itertuples(index=False):
        content = row.prompt[0]["content"]
        key = norm(content)
        if key in seen:
            stats["duplicate"] += 1
            continue
        seen.add(key)
        if any(problem in key for problem in eval_problems):
            stats["eval_overlap"] += 1
            continue
        if prompt_tokens(tokenizer, content) > limit:
            stats["overlong"] += 1
            continue
        rows.append({"content": content, "ground_truth": str(row.reward_model["ground_truth"]), "source_id": str(row.extra_info["index"])})
        if len(rows) == PER_DOMAIN:
            break
    return rows, stats


def ocr_shards(ocr: str) -> list[str]:
    if ocr.startswith("hf://"):
        from huggingface_hub import HfFileSystem

        return ["hf://" + f for f in sorted(HfFileSystem().glob(ocr[len("hf://"):] + "/split_0/*.parquet"))]
    return [str(f) for f in sorted(Path(ocr).glob("split_0/*.parquet"))]


def build_code(ocr: str, tokenizer, eval_keys: set[str], limit: int):
    questions, ids = [], []
    seen = set()
    for path in ocr_shards(ocr):
        for qid, question in pd.read_parquet(path, columns=["id", "input"]).itertuples(index=False):
            key = norm(question)
            if key not in seen:
                seen.add(key)
                questions.append(question)
                ids.append(qid)
    order = np.random.RandomState(0).permutation(len(questions))
    rows, stats = [], {"unique": len(questions), "overlong": 0, "eval_overlap": 0}
    for i in order:
        key300 = norm(questions[i])[:300]
        if key300 in eval_keys:
            stats["eval_overlap"] += 1
            continue
        content = CODE_TEMPLATE.format(question=questions[i])
        if prompt_tokens(tokenizer, content) > limit:
            stats["overlong"] += 1
            continue
        rows.append({"content": content, "ground_truth": "", "source_id": str(ids[i])})
        if len(rows) == PER_DOMAIN:
            break
    return rows, stats


def select_gym_tasks(tokenizer, limit: int):
    import reasoning_gym

    names = sorted(set(reasoning_gym.factory.DATASETS) - EXCLUDED_TASKS)
    generated = generate(names, GYM_SEED, GYM_PER_TASK, timeout=120)
    eligible, rejected = [], {}
    for name in names:
        items = generated[name]
        if isinstance(items, str):
            rejected[name] = items[:200]
        elif len(items) < GYM_PER_TASK:
            rejected[name] = f"only {len(items)} items"
        elif max(prompt_tokens(tokenizer, logic_prompt(item["question"])) for item in items) > limit:
            rejected[name] = "overlong"
        else:
            eligible.append(name)
    chosen = sorted(np.random.RandomState(GYM_SEED).choice(eligible, GYM_TASKS, replace=False).tolist())
    return chosen, {name: generated[name] for name in chosen}, eligible, rejected


def read_gym_eval(path: Path):
    """The tasks and items of a GYM evaluation file written by this script."""
    items = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        items.setdefault(r["task"], []).append(r)
    tasks = list(items)
    assert len(tasks) == GYM_TASKS and tasks == sorted(tasks) and all(len(v) == GYM_PER_TASK for v in items.values()), path
    return tasks, items


def build_logic(tasks, gym_items, tokenizer, limit: int):
    eval_keys = {norm(item["question"]) for items in gym_items.values() for item in items}
    generated = generate(tasks, TRAIN_SEED, 2 * (PER_DOMAIN // len(tasks) + 1), timeout=900)
    stats = {"eval_overlap": 0, "duplicate": 0, "overlong": 0}
    candidates = {}
    for name in tasks:
        items, seen, kept = generated[name], set(), []
        assert not isinstance(items, str), (name, items)
        for j, item in enumerate(items):
            key = norm(item["question"])
            if key in eval_keys:
                stats["eval_overlap"] += 1
            elif key in seen:
                stats["duplicate"] += 1
            else:
                seen.add(key)
                content = logic_prompt(item["question"])
                if prompt_tokens(tokenizer, content) > limit:
                    stats["overlong"] += 1
                else:
                    kept.append({"content": content, "ground_truth": str(item["answer"]), "source_id": f"{name}/{TRAIN_SEED}/{j}"})
        candidates[name] = kept
    rows, depth = [], 0
    while len(rows) < PER_DOMAIN and any(len(c) > depth for c in candidates.values()):
        for name in tasks:
            if depth < len(candidates[name]) and len(rows) < PER_DOMAIN:
                rows.append(candidates[name][depth])
        depth += 1
    stats["per_task"] = {name: sum(r["source_id"].startswith(name + "/") for r in rows) for name in tasks}
    return rows, stats


def to_records(domain: str, rows: list[dict], ability: str):
    return [
        {
            "data_source": f"latent_mopd_{domain}",
            "prompt": [{"role": "user", "content": row["content"]}],
            "ability": ability,
            "reward_model": {"ground_truth": row["ground_truth"], "style": "rule"},
            "extra_info": {"index": f"{domain}-{i}", "split": "train", "source_id": row["source_id"]},
            "domain": domain,
        }
        for i, row in enumerate(rows)
    ]


def interleave(per_domain: dict[str, list[dict]]):
    blocks = len(next(iter(per_domain.values()))) // BLOCK
    out = []
    for b in range(blocks):
        for domain in ("math", "code", "logic"):
            out.extend(per_domain[domain][b * BLOCK : (b + 1) * BLOCK])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--dapo", required=True)
    ap.add_argument("--math_eval_dir", required=True)
    ap.add_argument("--ocr", required=True)
    ap.add_argument("--code_eval_keys", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_prompt_tokens", type=int, default=2048)
    ap.add_argument("--gym_eval", default=str(Path(__file__).resolve().parents[1] / "data/latent_mopd/eval/gym_eval.jsonl"),
                    help="GYM evaluation set whose tasks and items the logic prompts are drawn from and deduplicated against (default: the paper's set); "
                         "an empty value selects and generates a new set as the paper's run did and writes it to --out")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.student)

    math_eval = sorted(eval_texts(Path(args.math_eval_dir)))
    eval_problems = [re.sub(r" please reason step by step.*$", "", t)[:200] for t in math_eval]
    math_rows, math_stats = build_math(Path(args.dapo), tokenizer, eval_problems, args.max_prompt_tokens)
    code_keys = set(json.loads(Path(args.code_eval_keys).read_text()))
    code_rows, code_stats = build_code(args.ocr, tokenizer, code_keys, args.max_prompt_tokens)
    if args.gym_eval:
        tasks, gym_items = read_gym_eval(Path(args.gym_eval))
        eligible, rejected = None, None
    else:
        tasks, gym_items, eligible, rejected = select_gym_tasks(tokenizer, args.max_prompt_tokens)
    logic_rows, logic_stats = build_logic(tasks, gym_items, tokenizer, args.max_prompt_tokens)

    per_domain = {
        "math": to_records("math", math_rows, "math"),
        "code": to_records("code", code_rows, "code"),
        "logic": to_records("logic", logic_rows, "logic"),
    }
    for domain, rows in per_domain.items():
        assert len(rows) == PER_DOMAIN, (domain, len(rows))
    pd.DataFrame(interleave(per_domain)).to_parquet(out / "train_pool.parquet")
    if not args.gym_eval:
        with open(out / "gym_eval.jsonl", "w") as f:
            for name in tasks:
                for j, item in enumerate(gym_items[name]):
                    f.write(json.dumps({"task": name, "index": j, "question": item["question"], "answer": item["answer"], "metadata": item["metadata"]}, default=str) + "\n")
    summary = {
        "math": math_stats,
        "code": code_stats,
        "logic": logic_stats,
        "gym_tasks": tasks,
        "gym_eligible": eligible,
        "gym_rejected": rejected,
        "pool_rows": 3 * PER_DOMAIN,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("gym_eligible", "gym_rejected")}, default=str))


if __name__ == "__main__":
    main()
