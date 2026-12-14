"""Write a recovery file with N blocks of every stage's domain, chosen by build_stages.recovery_layout, from existing stage files."""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from build_stages import BLOCK, recovery_layout  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", required=True, help="stage directory holding stage<k>_<domain>.parquet")
    ap.add_argument("--order", required=True, help="comma-separated domain order of the stages, stage 1 first")
    ap.add_argument("--blocks", type=int, required=True, help="blocks of every domain")
    ap.add_argument("--name", required=True, help="output prefix; the file is <name>_<domains>.parquet")
    args = ap.parse_args()
    out = Path(args.stages)
    stages = {d: pd.read_parquet(out / f"stage{k}_{d}.parquet") for k, d in enumerate(args.order.split(","), start=1)}
    layout = recovery_layout({d: len(s) // BLOCK for d, s in stages.items()}, args.blocks)
    recovery = pd.concat([stages[d].iloc[b * BLOCK : (b + 1) * BLOCK] for d, b in layout], ignore_index=True)
    recovery.to_parquet(out / f"{args.name}_{'_'.join(stages)}.parquet")
    print(args.name, len(recovery) // BLOCK, "blocks:", " ".join(f"{d}{b}" for d, b in layout))


if __name__ == "__main__":
    main()
