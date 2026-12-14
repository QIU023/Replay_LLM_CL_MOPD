"""Write the replay prompts of one stage file, every row whose domain is not the stage's new domain, once per prompt index, as the prompt file er_generate.py reads."""
import argparse
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage_file", required=True)
    ap.add_argument("--domain", required=True, help="the stage's new domain")
    ap.add_argument("--out", required=True, help="output parquet")
    args = ap.parse_args()
    stage = pd.read_parquet(args.stage_file)
    replay = stage[stage["domain"] != args.domain]
    index = replay["extra_info"].map(lambda e: e["index"])
    replay = replay[~index.duplicated()].reset_index(drop=True)
    assert len(replay) > 0, args.stage_file
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    replay.to_parquet(args.out)
    print(f"REPLAY_PROMPTS {args.out}: {len(replay)} prompts", dict(replay["domain"].value_counts()))


if __name__ == "__main__":
    main()
