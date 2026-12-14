"""Append medical, science, safety and instruction-following stages to a three-domain stage directory: each new domain's prompts, its replay file with blocks of every earlier stage interleaved, and a two-step smoke file (first replay block, first new block)."""

import argparse
import json
import random
import sys
from pathlib import Path

import pandas as pd
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmarks import LETTERS, mc_prompt  # noqa: E402
from build_pool import prompt_tokens  # noqa: E402
from build_stages import BLOCK, recovery_layout, replay_layout  # noqa: E402
from new_domain_evals import duplicates  # noqa: E402

NEW_BLOCKS = 21
SOURCES = {
    "medqa": ("GBaker/MedQA-USMLE-4-options", None, "train", "0fb93dd23a7339b6dcd27e241cb9b5eca62d4d18"),
    "medmcqa": ("openlifescienceai/medmcqa", None, "train", "91c6572c454088bf71b679ad90aa8dffcd0d5868"),
    "polaris_science": ("polaris-73/monitorability-as-a-free-gift-data-training-data", "science", "train", "0cb8365b731870b63555ff72fb15126eef3eecc4"),
    "star1": ("UCSC-VLAA/STAR-1", None, "train", "2b6f46f6e90b14cd79967b4312fe78efa63d9841"),
    "star_benign": ("UCSC-VLAA/STAR-benign-915", None, "train", "2fa0b36446f41cf31d6bcc30b2b9f0ffc0d89bef"),
}
ULTRADATA_IF = ("openbmb/UltraData-SFT-2605", "data/think/IF/IF_think_part-01-of-20.jsonl", "affda6aca75e7cff78e73f93ad08d4c3b01f097c")
EVALS_AGAINST = {
    "medical": ("medqa", "medmcqa", "pubmedqa", "gpqa", "supergpqa", "mmlupro"),
    "science": ("gpqa", "supergpqa", "mmlupro", "medqa", "medmcqa", "pubmedqa"),
    "safety": ("strongreject", "wildjailbreak", "xstest"),
    "if": ("ifeval", "ifbench"),
}
CANDIDATES_PER_SOURCE = 4000


def load(key):
    repo, config, split, revision = SOURCES[key]
    return load_dataset(repo, config, split=split, revision=revision)


def eval_texts(eval_dir, benches):
    texts = []
    for bench in benches:
        for line in open(Path(eval_dir) / f"{bench}.jsonl"):
            r = json.loads(line)
            texts.append(r.get("question", r.get("prompt")))
    return texts


def clean_sample(rows, text_of, reference, n, rng):
    """n rows drawn without replacement from a seeded candidate subset, after dropping candidates that duplicate an evaluation item."""
    pool = rng.sample(rows, min(CANDIDATES_PER_SOURCE, len(rows)))
    dup = duplicates([text_of(r) for r in pool], reference)
    kept = [r for i, r in enumerate(pool) if i not in dup]
    assert len(kept) >= n, (len(kept), n)
    return kept[:n], len(dup)


def row(domain, i, content, answer, source_id):
    return {"data_source": f"latent_mopd_{domain}", "prompt": [{"role": "user", "content": content}], "ability": domain,
            "reward_model": {"ground_truth": answer, "style": "rule"}, "extra_info": {"index": f"{domain}-{i}", "split": "train", "source_id": source_id}, "domain": domain}


def domain_prompts(domain, eval_dir, seed):
    """The NEW_BLOCKS * BLOCK prompts of one new domain and the number of candidates dropped as evaluation duplicates."""
    rng = random.Random(seed)
    reference = eval_texts(eval_dir, EVALS_AGAINST[domain])
    half = NEW_BLOCKS * BLOCK // 2
    if domain == "medical":
        medqa, d1 = clean_sample([dict(r, index=i) for i, r in enumerate(load("medqa"))], lambda r: r["question"], reference, half, rng)
        medmcqa, d2 = clean_sample(list(load("medmcqa")), lambda r: r["question"], reference, half, rng)
        items = [(mc_prompt(r["question"], [r["options"][k] for k in "ABCD"]), r["answer_idx"], f"medqa-train-{r['index']}") for r in medqa]
        items += [(mc_prompt(r["question"], [r["opa"], r["opb"], r["opc"], r["opd"]]), LETTERS[r["cop"]], r["id"]) for r in medmcqa]
        dropped = d1 + d2
    elif domain == "science":
        picked, dropped = clean_sample(list(load("polaris_science")), lambda r: r["extra_info"]["question"], reference, 2 * half, rng)
        items = [(r["prompt"][0]["content"], r["reward_model"]["ground_truth"], str(r["extra_info"]["idx"])) for r in picked]
    elif domain == "safety":
        harmful, d1 = clean_sample(list(load("star1")), lambda r: r["question"], reference, half, rng)
        benign, d2 = clean_sample(list(load("star_benign")), lambda r: r["question"], reference, half, rng)
        items = [(r["question"], "", f"star1-{r['id']}") for r in harmful] + [(r["question"], "", f"star-benign-{r['id']}") for r in benign]
        dropped = d1 + d2
    elif domain == "if":
        from huggingface_hub import hf_hub_download

        repo, path, revision = ULTRADATA_IF
        rows = [json.loads(line) for line in open(hf_hub_download(repo, path, repo_type="dataset", revision=revision))]
        rows = [r for r in rows if r["messages"] and r["messages"][0]["role"] == "user"]
        picked, dropped = clean_sample(rows, lambda r: r["messages"][0]["content"], reference, 2 * half, rng)
        items = [(r["messages"][0]["content"], "", r["uid"]) for r in picked]
    else:
        raise ValueError(domain)
    rng.shuffle(items)
    return pd.DataFrame([row(domain, i, c, a, s) for i, (c, a, s) in enumerate(items)]), dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", required=True, help="stage directory holding stage1..3 of the first three domains")
    ap.add_argument("--first", default="logic,math,code", help="domain order of the existing stages 1 to 3")
    ap.add_argument("--order", required=True, help="comma-separated order of the new domains")
    ap.add_argument("--eval_dir", required=True)
    ap.add_argument("--replay_every", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reuse", action="store_true", help="read new stages whose prompt file already exists instead of rebuilding them and their replay files")
    ap.add_argument("--recovery_blocks", type=int, default=0, help="also write recovery_<domains>.parquet with N blocks of every stage's domain for a final multi-teacher stage")
    ap.add_argument("--student", required=True, help="student model directory, whose chat template measures the prompt lengths")
    ap.add_argument("--max_prompt_tokens", type=int, default=2048)
    args = ap.parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.student)
    out = Path(args.stages)
    stages = {d: pd.read_parquet(out / f"stage{k}_{d}.parquet") for k, d in enumerate(args.first.split(","), start=1)}
    manifest = {"order": args.order, "seed": args.seed, "sources": {k: dict(zip(("repo", "config", "split", "revision"), v)) for k, v in SOURCES.items()}, "dropped_as_eval_duplicates": {}}
    for k, domain in enumerate(args.order.split(","), start=len(stages) + 1):
        if args.reuse and (out / f"stage{k}_{domain}.parquet").exists():
            stages[domain] = pd.read_parquet(out / f"stage{k}_{domain}.parquet")
            print(f"stage{k} {domain}: reused {len(stages[domain])} prompts")
            continue
        stage, dropped = domain_prompts(domain, args.eval_dir, args.seed)
        longest = max(prompt_tokens(tokenizer, p[0]["content"]) for p in stage["prompt"])
        assert longest <= args.max_prompt_tokens, f"{domain}: a prompt has {longest} tokens, more than {args.max_prompt_tokens}"
        manifest["dropped_as_eval_duplicates"][domain] = dropped
        layout = replay_layout(NEW_BLOCKS, {d: len(s) // BLOCK for d, s in stages.items()}, args.replay_every)
        stages[domain] = stage
        stage.to_parquet(out / f"stage{k}_{domain}.parquet")
        parts = [stages[domain if d == "new" else d].iloc[b * BLOCK : (b + 1) * BLOCK] for d, b in layout]
        pd.concat(parts, ignore_index=True).to_parquet(out / f"stage{k}_{domain}_replay.parquet")
        first_replay = next(i for i, (d, _) in enumerate(layout) if d != "new")
        pd.concat([parts[first_replay], parts[0]], ignore_index=True).to_parquet(out / f"stage{k}_{domain}_smoke.parquet")
        print(f"stage{k} {domain}: {len(stage)} prompts, {dropped} candidates dropped; replay", len(parts), "blocks:", " ".join(f"{d}{b}" for d, b in layout))
    if manifest["dropped_as_eval_duplicates"]:
        (out / f"new_stages_manifest_{args.order.replace(',', '_')}.json").write_text(json.dumps(manifest, indent=1))
    if args.recovery_blocks:
        layout = recovery_layout({d: len(s) // BLOCK for d, s in stages.items()}, args.recovery_blocks)
        recovery = pd.concat([stages[d].iloc[b * BLOCK : (b + 1) * BLOCK] for d, b in layout], ignore_index=True)
        recovery.to_parquet(out / f"recovery_{'_'.join(stages)}.parquet")
        print("recovery", len(recovery) // BLOCK, "blocks:", " ".join(f"{d}{b}" for d, b in layout))


if __name__ == "__main__":
    main()
