"""Split the prompts of the joint run's first 62 steps into the three sequential stages (math, code, logic), optionally with replay blocks of the earlier stages interleaved."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

BLOCK = 32
STAGES = (("math", 21), ("code", 21), ("logic", 20))


def replay_layout(new_blocks: int, old_blocks: dict[str, int], every: int) -> list[tuple[str, int]]:
    """(domain, block) order of one stage: one replay block after every ``every`` new blocks, earlier domains in turn and evenly spaced over their own blocks."""
    n_replay = -(-new_blocks // every)
    domains = list(old_blocks)
    turns = [domains[i % len(domains)] for i in range(n_replay)]
    picks = {d: iter(np.linspace(0, old_blocks[d] - 1, turns.count(d)).round().astype(int).tolist()) for d in domains}
    replays = [(d, next(picks[d])) for d in turns]
    order = []
    for i in range(new_blocks):
        order.append(("new", i))
        if (i + 1) % every == 0 and replays:
            order.append(replays.pop(0))
    return order + replays


def recovery_layout(stage_blocks: dict[str, int], per_domain: int) -> list[tuple[str, int]]:
    """(domain, block) order of the final recovery stage: ``per_domain`` blocks of every domain, evenly spaced over its own blocks, domains in turn."""
    picks = {d: np.linspace(0, n - 1, per_domain).round().astype(int).tolist() for d, n in stage_blocks.items()}
    return [(d, picks[d][i]) for i in range(per_domain) for d in stage_blocks]


def fixed_share_picks(pool_blocks: dict[str, int], per_domain: int, first_stage: int = 2) -> dict[str, dict[int, list[int]]]:
    """For every domain but the last, in stage order, ``per_domain`` of its block indices for each stage from ``first_stage`` on that replays it, spread evenly over its own blocks across all those stages."""
    domains = list(pool_blocks)
    out = {}
    for i, d in enumerate(domains[:-1]):
        stages = list(range(max(i + 2, first_stage), len(domains) + 1))
        if not stages:
            continue
        picks = np.linspace(0, pool_blocks[d] - 1, per_domain * len(stages)).round().astype(int).tolist()
        out[d] = {k: picks[j :: len(stages)] for j, k in enumerate(stages)}
    return out


def fixed_share_layout(new_blocks: int, replays: list[tuple[str, int]]) -> list[tuple[str, int]]:
    """(domain, block) order of one stage with ``replays`` spread evenly among ``new_blocks`` new blocks, each after a new block."""
    order, j = [], 0
    for i in range(new_blocks):
        order.append(("new", i))
        while j < len(replays) and (j + 1) * new_blocks // len(replays) <= i + 1:
            order.append(replays[j])
            j += 1
    return order + replays[j:]


def previous_only_layout(new_blocks: int, previous: str, previous_blocks: int, per_stage: int) -> list[tuple[str, int]]:
    """(domain, block) order of one stage that replays only ``previous``: ``per_stage`` of its blocks, evenly spaced, one after every ceil(new / per_stage) new blocks."""
    return replay_layout(new_blocks, {previous: previous_blocks}, -(-new_blocks // per_stage))


def joint_layout(stage_blocks: dict[str, int], epochs: int = 1) -> list[tuple[str, int]]:
    """(domain, block) order of one joint multi-teacher run over every block of every domain ``epochs`` times, domains in turn."""
    return [(d, i) for _ in range(epochs) for i in range(max(stage_blocks.values())) for d, n in stage_blocks.items() if i < n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--replay_every", type=int, default=0, help="also write stage{k}_{domain}_replay.parquet for k >= 2 with one replay block after every N new blocks")
    ap.add_argument("--recovery_blocks", type=int, default=0, help="also write recovery.parquet with N blocks of every domain for a final multi-teacher stage")
    ap.add_argument("--order", default=",".join(d for d, _ in STAGES), help="comma-separated domain order of the stages")
    args = ap.parse_args()
    blocks = dict(STAGES)
    order = [(d, blocks[d]) for d in args.order.split(",")]
    assert sorted(d for d, _ in order) == sorted(blocks), args.order
    pool = pd.read_parquet(args.pool)
    joint = pool.iloc[: BLOCK * sum(blocks.values())]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stages = {}
    for k, (domain, steps) in enumerate(order, start=1):
        stage = joint[joint["domain"] == domain].reset_index(drop=True)
        assert len(stage) == BLOCK * steps, (domain, len(stage))
        stage.to_parquet(out / f"stage{k}_{domain}.parquet")
        stages[domain] = stage
        print(domain, len(stage))
        if args.replay_every and k > 1:
            old = {d: n for d, n in order[: k - 1]}
            layout = replay_layout(steps, old, args.replay_every)
            parts = [stages[domain if d == "new" else d].iloc[b * BLOCK : (b + 1) * BLOCK] for d, b in layout]
            replay = pd.concat(parts, ignore_index=True)
            replay.to_parquet(out / f"stage{k}_{domain}_replay.parquet")
            print(f"{domain} with replay", len(replay) // BLOCK, "blocks:", " ".join(f"{d}{b}" for d, b in layout))
    if args.recovery_blocks:
        layout = recovery_layout(dict(order), args.recovery_blocks)
        recovery = pd.concat([stages[d].iloc[b * BLOCK : (b + 1) * BLOCK] for d, b in layout], ignore_index=True)
        recovery.to_parquet(out / "recovery.parquet")
        print("recovery", len(recovery) // BLOCK, "blocks:", " ".join(f"{d}{b}" for d, b in layout))


if __name__ == "__main__":
    main()
