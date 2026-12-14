"""Select the LiveCodeBench easy problems by date, count them per release, and write the code evaluation sets and overlap keys."""

import argparse
import json
import re
from pathlib import Path

RELEASE_FILES = ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl"]
GEN_FROM = "2024-01-01"
SCORE_FROM = "2024-08-01"
MBPPPLUS_HF_REVISION = "b2d74c91837c3f2a20c1299ae98133cbe7cfa077"


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def write_mbpp(out: Path) -> dict:
    """Write the MBPP+ tasks with EvalPlus's prompt and entry point and the HF evalplus/mbppplus description and first test; return EvalPlus's tasks."""
    from datasets import load_dataset
    from evalplus.data import get_mbpp_plus

    mbpp = get_mbpp_plus()
    hf = {f"Mbpp/{r['task_id']}": r for r in load_dataset("evalplus/mbppplus", split="test", revision=MBPPPLUS_HF_REVISION)}
    with open(out / "mbpp_plus.jsonl", "w") as f:
        for task_id, task in mbpp.items():
            f.write(json.dumps({"task_id": task_id, "prompt": task["prompt"], "entry_point": task["entry_point"],
                                "description": hf[task_id]["prompt"], "test": hf[task_id]["test_list"][0]}) + "\n")
    return mbpp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lcb_dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    problems, release_of = {}, {}
    for version, name in enumerate(RELEASE_FILES, start=1):
        with open(Path(args.lcb_dir) / name) as f:
            for line in f:
                p = json.loads(line)
                if p["question_id"] not in problems:
                    problems[p["question_id"]] = p
                    release_of[p["question_id"]] = version
    counts = {}
    for version in range(1, len(RELEASE_FILES) + 1):
        easy = [p for q, p in problems.items() if release_of[q] <= version and p["difficulty"] == "easy"]
        counts[f"release_v{version}"] = {
            "easy_since_2024_01_01": sum(p["contest_date"][:10] >= GEN_FROM for p in easy),
            "easy_since_2024_08_01": sum(p["contest_date"][:10] >= SCORE_FROM for p in easy),
        }
    matches = [v for v, c in counts.items() if c["easy_since_2024_01_01"] == 165 and c["easy_since_2024_08_01"] == 67]
    assert matches, f"no LiveCodeBench release has the paper's 165 easy problems since 2024-01-01 and 67 since 2024-08-01: {counts}"
    release = matches[0]
    version = int(release.split("v")[1])
    selected = [
        p for q, p in problems.items()
        if release_of[q] <= version and p["difficulty"] == "easy" and p["contest_date"][:10] >= GEN_FROM
    ]
    selected.sort(key=lambda p: (p["contest_date"], p["question_id"]))
    with open(out / "lcb_easy.jsonl", "w") as f:
        for p in selected:
            f.write(json.dumps(p) + "\n")

    mbpp = write_mbpp(out)

    keys = sorted({norm(p["question_content"])[:300] for p in problems.values()} | {norm(t["prompt"])[:300] for t in mbpp.values()})
    (out / "code_eval_keys.json").write_text(json.dumps(keys))
    summary = {"release_counts": counts, "matched_release": release, "lcb_selected": len(selected),
               "lcb_scored": sum(p["contest_date"][:10] >= SCORE_FROM for p in selected), "mbpp_plus_tasks": len(mbpp)}
    (out / "code_eval_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
