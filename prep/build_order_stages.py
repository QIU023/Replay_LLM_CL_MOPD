"""Write the stage files of another domain order from the per-domain prompt files of an existing stage directory: each domain keeps its own blocks, replay, fixed-share and recovery files follow the layouts of build_stages."""

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_stages import BLOCK, fixed_share_layout, fixed_share_picks, recovery_layout, replay_layout  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="stage directory holding stage<k>_<domain>.parquet for every domain of --src_order")
    ap.add_argument("--src_order", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--order", required=True, help="comma-separated domain order of the new stages, stage 1 first")
    ap.add_argument("--replay_every", type=int, default=3)
    ap.add_argument("--per_domain", type=int, default=7, help="fixed-share replay blocks of every earlier domain in each stage")
    ap.add_argument("--fixed_first_stage", type=int, default=3)
    ap.add_argument("--recovery_blocks", type=int, default=7)
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    src_files = {d: src / f"stage{k}_{d}.parquet" for k, d in enumerate(args.src_order.split(","), start=1)}
    order = args.order.split(",")
    assert sorted(order) == sorted(src_files), (order, list(src_files))
    stages = {}
    for k, d in enumerate(order, start=1):
        dst = out / f"stage{k}_{d}.parquet"
        if src_files[d].resolve() != dst.resolve():
            shutil.copyfile(src_files[d], dst)
        stages[d] = pd.read_parquet(dst)
        assert len(stages[d]) % BLOCK == 0, (d, len(stages[d]))
    blocks = {d: len(s) // BLOCK for d, s in stages.items()}
    take = lambda layout, new: pd.concat([stages[new if d == "new" else d].iloc[b * BLOCK : (b + 1) * BLOCK] for d, b in layout], ignore_index=True)
    for k, d in enumerate(order[1:], start=2):
        layout = replay_layout(blocks[d], {o: blocks[o] for o in order[: k - 1]}, args.replay_every)
        take(layout, d).to_parquet(out / f"stage{k}_{d}_replay.parquet")
        print(f"stage{k} {d} replay", len(layout), "blocks:", " ".join(f"{x}{b}" for x, b in layout))
        if k == 2:
            first = next(i for i, (x, _) in enumerate(layout) if x != "new")
            take([layout[first], layout[0]], d).to_parquet(out / f"stage{k}_{d}_smoke.parquet")
    picks = fixed_share_picks(blocks, args.per_domain, args.fixed_first_stage)
    for k, d in enumerate(order[1:], start=2):
        if k < args.fixed_first_stage:
            continue
        replays = [(o, picks[o][k][r]) for r in range(args.per_domain) for o in order[: k - 1]]
        layout = fixed_share_layout(blocks[d], replays)
        take(layout, d).to_parquet(out / f"stage{k}_{d}_replay_f{args.per_domain}.parquet")
        print(f"stage{k} {d} fixed share", len(layout), "blocks:", " ".join(f"{x}{b}" for x, b in layout))
    layout = recovery_layout(blocks, args.recovery_blocks)
    take(layout, None).to_parquet(out / f"recovery_{'_'.join(order)}.parquet")
    print("recovery", len(layout), "blocks:", " ".join(f"{x}{b}" for x, b in layout))
    stages[order[0]].iloc[: 2 * BLOCK].to_parquet(out / f"stage1_{order[0]}_smoke.parquet")


if __name__ == "__main__":
    main()
