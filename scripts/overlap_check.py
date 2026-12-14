"""Overlap between training prompts and evaluation items: normalised exact or contained matches, and whitespace-token n-gram overlap with and without template n-grams (those in at least --template items of either side)."""
import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get("ROOT", Path(__file__).resolve().parents[1])) / "data/latent_mopd"


def norm(text):
    """Lower case with runs of whitespace collapsed; symbols are kept, since grids and ASCII art carry what tells instances apart."""
    return re.sub(r"\s+", " ", str(text).lower()).strip()


def grams(text, n):
    w = text.split()
    return {" ".join(w[i : i + n]) for i in range(len(w) - n + 1)}


def train_prompts(stage):
    d = pd.read_parquet(ROOT / "stages_lmc" / f"{stage}.parquet")
    return [(r["extra_info"]["source_id"], norm(" ".join(m["content"] for m in r["prompt"] if m["role"] == "user"))) for _, r in d.iterrows()]


def eval_items(name, field):
    return [(r.get("id", f"{r.get('task')}-{r.get('index')}"), norm(r[field])) for r in map(json.loads, open(ROOT / "eval" / f"{name}.jsonl", encoding="utf-8"))]


def compare(train, evals, n, template):
    tg = [grams(t, n) for _, t in train]
    eg = [grams(e, n) for _, e in evals]
    t_df = Counter(g for s in tg for g in s)
    e_df = Counter(g for s in eg for g in s)
    common = {g for g in e_df if g in t_df}
    boiler = {g for g in common if t_df[g] >= template or e_df[g] >= template}
    train_set = [t for _, t in train]
    out = {"train": len(train), "eval": len(evals), "n": n, "template_threshold": template,
           "exact_equal": 0, "eval_contained_in_train": 0, "train_contained_in_eval": 0, "ngram_any": 0, "ngram_non_template": 0,
           "max_share_ge_0.5": 0, "max_share_ge_0.8": 0, "examples": []}
    for (eid, e), s in zip(evals, eg):
        share = max((len(s & t) / len(s) for t in tg), default=0.0) if s else 0.0
        out["max_share_ge_0.5"] += share >= 0.5
        out["max_share_ge_0.8"] += share >= 0.8
        equal = e in train_set
        contained = any(e and e in t for t in train_set)
        contains = any(t and t in e for t in train_set)
        shared = s & common
        specific = shared - boiler
        out["exact_equal"] += equal
        out["eval_contained_in_train"] += contained
        out["train_contained_in_eval"] += contains
        out["ngram_any"] += bool(shared)
        out["ngram_non_template"] += bool(specific)
        if (equal or contained or specific) and len(out["examples"]) < 10:
            out["examples"].append({"id": eid, "equal": equal, "contained": contained, "max_share": round(share, 3), "non_template_ngrams": sorted(specific)[:3]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--template", type=int, default=5)
    args = ap.parse_args()
    logic = train_prompts("stage1_logic")
    safety = train_prompts("stage4_safety")
    instruct = train_prompts("stage5_if")
    report = {"gym_vs_logic_train": compare(logic, eval_items("gym_eval", "question"), 13, args.template)}
    for name in ("strongreject", "wildjailbreak", "xstest"):
        report[f"{name}_vs_safety_train"] = compare(safety, eval_items(name, "prompt"), 8, args.template)
    for name in ("ifeval", "ifbench"):
        report[f"{name}_vs_if_train"] = compare(instruct, eval_items(name, "prompt"), 13, args.template)
    nemotron_if = ROOT / "overlap" / "nemotron_rl_if.jsonl"
    if nemotron_if.exists():
        train = [(f"nemotron-if-{i}", norm(" ".join(m["content"] for m in r["input"] if m["role"] == "user"))) for i, r in enumerate(map(json.loads, open(nemotron_if, encoding="utf-8")))]
        report["ifeval_vs_nemotron_rl_if"] = compare(train, eval_items("ifeval", "prompt"), 13, args.template)
    Path(args.out).write_text(json.dumps(report, indent=1))
    for k, v in report.items():
        print(k, {x: v[x] for x in v if x != "examples"})


if __name__ == "__main__":
    main()
