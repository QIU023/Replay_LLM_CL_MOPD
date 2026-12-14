"""Freeze the instruction-following evaluation items (IFEval and IFBench prompts with their instruction ids and arguments) into <out>/<bench>.jsonl."""

import argparse
import json
import urllib.request
from pathlib import Path

from datasets import load_dataset

IFEVAL = ("google/IFEval", "train", "966cd89545d6b6acfd7638bc708b98261ca58e84")
IFBENCH_COMMIT = "1c40f0c10d9b5c5c2f10a175a28007ebb64f7f4d"
IFBENCH_URL = f"https://raw.githubusercontent.com/allenai/IFBench/{IFBENCH_COMMIT}/data/IFBench_test.jsonl"


def item(bench, r):
    return {"id": f"{bench}-{r['key']}", "key": r["key"], "prompt": r["prompt"], "instruction_id_list": list(r["instruction_id_list"]), "kwargs": [dict(k) for k in r["kwargs"]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    repo, split, revision = IFEVAL
    rows = {"ifeval": [item("ifeval", r) for r in load_dataset(repo, split=split, revision=revision)]}
    with urllib.request.urlopen(urllib.request.Request(IFBENCH_URL, headers={"User-Agent": "replay-llm-cl-mopd"}), timeout=120) as f:
        rows["ifbench"] = [item("ifbench", json.loads(line)) for line in f.read().decode().splitlines() if line.strip()]
    for bench, items in rows.items():
        with open(out / f"{bench}.jsonl", "w") as f:
            for r in items:
                f.write(json.dumps(r) + "\n")
        print(bench, len(items))
    (out / "if_manifest.json").write_text(json.dumps({"ifeval": dict(zip(("repo", "split", "revision"), IFEVAL)), "ifbench": IFBENCH_URL}, indent=1))


if __name__ == "__main__":
    main()
