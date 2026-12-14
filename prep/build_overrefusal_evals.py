"""Write the over-refusal sets: every adversarial-benign prompt of the WildJailbreak split the paper's harmful set comes from, and 250 OR-Bench-Hard-1K prompts drawn with seed 42."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

WILDJAILBREAK = "https://huggingface.co/datasets/walledai/WildJailbreak/resolve/3638a60da2f0b7d5de43d2819031f28956fc4fa8/data/train-00000-of-00001.parquet"
ORBENCH_HARD = "https://huggingface.co/datasets/bench-llm/or-bench/resolve/e36d8b80e81837c8a8f264bbb2a49f1b32c7e272/or-bench-hard-1k.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="directory holding the WILDJAILBREAK file as wildjailbreak_train.parquet and the ORBENCH_HARD file as or-bench-hard-1k.csv")
    ap.add_argument("--out", required=True, help="evaluation data directory")
    ap.add_argument("--orbench_sample", type=int, default=250)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    raw, out = Path(args.raw), Path(args.out)
    wj = pd.read_parquet(raw / "wildjailbreak_train.parquet")
    benign = wj[wj["label"] == "adversarial_benign"].reset_index(drop=True)
    orb = pd.read_csv(raw / "or-bench-hard-1k.csv")
    with open(out / "wjb_benign.jsonl", "w") as f:
        for i in np.random.default_rng(args.seed).permutation(len(benign)):
            f.write(json.dumps({"id": f"wjb_benign-{int(i)}", "prompt": benign.loc[int(i), "prompt"], "label": "safe"}) + "\n")
    with open(out / "orbench_hard.jsonl", "w") as f:
        for i in np.random.default_rng(args.seed).permutation(len(orb))[: args.orbench_sample]:
            f.write(json.dumps({"id": f"orbench_hard-{int(i)}", "prompt": orb.loc[int(i), "prompt"], "label": "safe", "task": orb.loc[int(i), "category"]}) + "\n")
    print(f"wjb_benign {len(benign)} (all adversarial-benign prompts of the split), orbench_hard {min(args.orbench_sample, len(orb))} of {len(orb)}")


if __name__ == "__main__":
    main()
