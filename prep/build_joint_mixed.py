"""Write jointmix<n>_<order>.parquet: the prompts of joint<n> over the same passes, each step of 32 mixing the domains in proportion to their prompt counts, every domain taken in its own block order."""
import argparse
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from build_stages import BLOCK  # noqa: E402


def step_counts(counts: dict[str, int], steps: int) -> list[dict[str, int]]:
    """Prompts of every domain in every step: the floor of its per-step share, plus the step's leftover slots for the domains furthest behind their share (domains in order on ties)."""
    base = {d: n // steps for d, n in counts.items()}
    extra = sum(counts.values()) // steps - sum(base.values())
    behind = {d: 0.0 for d in counts}
    out = []
    for _ in range(steps):
        for d in counts:
            behind[d] += counts[d] / steps - base[d]
        picks = sorted(counts, key=lambda d: -behind[d])[:extra]
        for d in picks:
            behind[d] -= 1
        out.append({d: base[d] + (d in picks) for d in counts})
    return out


def step_order(per: dict[str, int]) -> list[str]:
    """Domains of one step's prompts, taken in turn until each has its count."""
    left, out = dict(per), []
    while any(left.values()):
        for d in left:
            if left[d]:
                out.append(d)
                left[d] -= 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", required=True)
    ap.add_argument("--order", required=True, help="comma-separated domain order of the stages, stage 1 first")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--smoke_steps", type=int, default=3, help="also write the first N steps as jointmix<n>_..._smoke.parquet")
    args = ap.parse_args()
    out = Path(args.stages)
    order = args.order.split(",")
    stages = {d: pd.read_parquet(out / f"stage{k}_{d}.parquet") for k, d in enumerate(order, start=1)}
    counts = {d: len(s) for d, s in stages.items()}
    steps = sum(counts.values()) // BLOCK
    seq = [d for per in step_counts(counts, steps) for d in step_order(per)]
    taken = Counter()
    rows = []
    for d in seq:
        rows.append(stages[d].iloc[taken[d]])
        taken[d] += 1
    assert all(taken[d] == counts[d] for d in counts)
    one = pd.DataFrame(rows).reset_index(drop=True)
    for s in range(len(one) // BLOCK):
        per = Counter(one.iloc[s * BLOCK : (s + 1) * BLOCK]["domain"])
        assert set(per) == set(order) and all(v in (6, 7) for v in per.values()), (s, per)
    full = pd.concat([one] * args.epochs, ignore_index=True)
    name = f"jointmix{args.epochs if args.epochs > 1 else ''}_{'_'.join(order)}"
    full.to_parquet(out / f"{name}.parquet")
    full.iloc[: args.smoke_steps * BLOCK].to_parquet(out / f"{name}_smoke.parquet")
    first = Counter(one.iloc[:BLOCK]["domain"])
    print(name, len(full) // BLOCK, "steps; prompts per pass", counts, "; step 1 per domain", dict(first))


if __name__ == "__main__":
    main()
