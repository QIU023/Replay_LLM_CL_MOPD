"""Replay files with a fixed share per earlier domain: stage{k}_{domain}_replay_f{n}.parquet for k >= 2, each stage replaying n blocks of every earlier domain among its new blocks."""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_stages import BLOCK, fixed_share_layout, fixed_share_picks  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", required=True, help="directory holding stage{k}_{domain}.parquet for every domain of --order")
    ap.add_argument("--order", required=True, help="comma-separated domain order of the stages")
    ap.add_argument("--per_domain", type=int, required=True, help="replay blocks of every earlier domain in each stage")
    ap.add_argument("--first_stage", type=int, default=2, help="first stage to write; earlier stages are taken from an existing arm")
    args = ap.parse_args()
    out = Path(args.stages)
    order = args.order.split(",")
    stages = {d: pd.read_parquet(out / f"stage{k}_{d}.parquet") for k, d in enumerate(order, start=1)}
    picks = fixed_share_picks({d: len(s) // BLOCK for d, s in stages.items()}, args.per_domain, args.first_stage)
    for k, domain in enumerate(order[1:], start=2):
        if k < args.first_stage:
            continue
        old = order[: k - 1]
        replays = [(d, picks[d][k][r]) for r in range(args.per_domain) for d in old]
        layout = fixed_share_layout(len(stages[domain]) // BLOCK, replays)
        parts = [stages[domain if d == "new" else d].iloc[b * BLOCK : (b + 1) * BLOCK] for d, b in layout]
        pd.concat(parts, ignore_index=True).to_parquet(out / f"stage{k}_{domain}_replay_f{args.per_domain}.parquet")
        print(f"stage{k} {domain}: {len(parts)} blocks:", " ".join(f"{d}{b}" for d, b in layout))


if __name__ == "__main__":
    main()
