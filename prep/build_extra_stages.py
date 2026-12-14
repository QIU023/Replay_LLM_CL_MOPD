"""From the per-stage files of one domain order, write stage{k}_{domain}_replay_p{n}.parquet (replay only the previous stage's domain) and joint_{order}.parquet (every block of every domain in turn; joint{n}_{order}.parquet for n passes)."""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_stages import BLOCK, joint_layout, previous_only_layout  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", required=True, help="directory holding stage{k}_{domain}.parquet for every domain of --order")
    ap.add_argument("--order", required=True, help="comma-separated domain order of the stages")
    ap.add_argument("--previous_only", type=int, default=0, help="replay blocks of the previous domain in each stage; 0 writes no replay files")
    ap.add_argument("--first_stage", type=int, default=2, help="first stage to write replay files for; earlier stages are taken from an existing arm")
    ap.add_argument("--joint", action="store_true", help="also write the joint file")
    ap.add_argument("--joint_epochs", type=int, default=1, help="passes of the joint file over every block")
    args = ap.parse_args()
    out = Path(args.stages)
    order = args.order.split(",")
    stages = {d: pd.read_parquet(out / f"stage{k}_{d}.parquet") for k, d in enumerate(order, start=1)}
    blocks = {d: len(s) // BLOCK for d, s in stages.items()}
    for k, domain in enumerate(order[1:], start=2):
        if not args.previous_only or k < args.first_stage:
            continue
        previous = order[k - 2]
        layout = previous_only_layout(blocks[domain], previous, blocks[previous], args.previous_only)
        parts = [stages[domain if d == "new" else d].iloc[b * BLOCK : (b + 1) * BLOCK] for d, b in layout]
        pd.concat(parts, ignore_index=True).to_parquet(out / f"stage{k}_{domain}_replay_p{args.previous_only}.parquet")
        print(f"stage{k} {domain}: {len(parts)} blocks:", " ".join(f"{d}{b}" for d, b in layout))
    if args.joint:
        layout = joint_layout(blocks, args.joint_epochs)
        parts = [stages[d].iloc[b * BLOCK : (b + 1) * BLOCK] for d, b in layout]
        name = f"joint{args.joint_epochs if args.joint_epochs > 1 else ''}"
        pd.concat(parts, ignore_index=True).to_parquet(out / f"{name}_{'_'.join(order)}.parquet")
        print(f"{name}: {len(parts)} blocks:", " ".join(f"{d}{b}" for d, b in layout))


if __name__ == "__main__":
    main()
