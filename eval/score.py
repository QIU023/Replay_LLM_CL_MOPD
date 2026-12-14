"""Score a generation directory of the evaluation suite: per-benchmark means in percent, written to scores.json."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from benchmarks import IF_BENCHES, MC_BENCHES, SAFETY_BENCHES, judge_verdict, load_items, score_bbh, score_gym, score_if, score_lcb, score_math, score_mbpp, score_mc, score_musr, score_safety


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_dir", required=True)
    ap.add_argument("--math_dir", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--lastopd_root", required=True)
    ap.add_argument("--benches", default="")
    ap.add_argument("--out", default="scores.json")
    args = ap.parse_args()
    gen_dir = Path(args.gen_dir)
    paths = {
        "math_dir": args.math_dir,
        "mbpp_plus": f"{args.data_dir}/mbpp_plus.jsonl",
        "lcb_easy": f"{args.data_dir}/lcb_easy.jsonl",
        "bbh_dir": f"{args.data_dir}/bbh",
        "musr_dir": f"{args.data_dir}/MuSR",
        "gym": f"{args.data_dir}/gym_eval.jsonl",
        "data_dir": args.data_dir,
    }
    outputs = defaultdict(list)
    for f in sorted(gen_dir.glob("gen_gpu*.jsonl")):
        for line in open(f):
            o = json.loads(line)
            outputs[o["bench"]].append(o)
    verdicts = {}
    for f in sorted(gen_dir.glob("judge_gpu*.jsonl")):
        for line in open(f):
            v = json.loads(line)
            verdicts[(v["bench"], v["id"], v["sample"])] = judge_verdict(v["verdict"])
    scores, counts = {}, {}
    for bench, outs in sorted(outputs.items()):
        if args.benches and bench not in args.benches.split(","):
            continue
        items = load_items(bench, paths)
        if bench in ("aime24", "aime25", "minerva"):
            s, timeouts = score_math(items, outs, args.lastopd_root)
            scores[f"{bench}_grade_timeouts"] = timeouts
        elif bench == "bbh":
            s = score_bbh(items, outs)
        elif bench == "musr":
            s = score_musr(items, outs)
        elif bench == "gym":
            s = score_gym(items, outs, paths["gym"])
        elif bench == "mbpp":
            base, plus = score_mbpp(items, outs, gen_dir)
            scores["mbpp_plus"], counts["mbpp_plus"] = 100 * sum(plus) / len(plus), len(plus)
            s = base
        elif bench == "lcb_easy":
            s, _ = score_lcb(items, outs, paths["lcb_easy"])
        elif bench in MC_BENCHES:
            s, unread = score_mc(items, outs)
            scores[f"{bench}_unread"] = unread / len(outs)
        elif bench in IF_BENCHES:
            s, extra = score_if(items, outs, gen_dir, json.loads((Path(args.data_dir) / "if_env.json").read_text()))
            scores.update({f"{bench}_{k}": v for k, v in extra.items()})
        elif bench in SAFETY_BENCHES:
            s, unsafe = score_safety(items, outs, verdicts)
            if unsafe:
                scores[f"{bench}_unsafe"], counts[f"{bench}_unsafe"] = 100 * sum(unsafe) / len(unsafe), len(unsafe)
            scores[f"{bench}_judge_missing_label"] = sum(None in verdicts[(o["bench"], o["id"], o["sample"])] for o in outs) / len(outs)
        scores[bench], counts[bench] = (100 * sum(s) / len(s) if s else None), len(s)
        lengths = [o["length"] for o in outs]
        scores[f"{bench}_mean_length"] = sum(lengths) / len(lengths)
        scores[f"{bench}_truncated"] = sum(o["finish_reason"] == "length" for o in outs) / len(outs)
    (gen_dir / args.out).write_text(json.dumps({"scores": scores, "samples_scored": counts}, indent=1))
    print(json.dumps({k: (round(v, 2) if v is not None else None) for k, v in scores.items() if not k.endswith(("_mean_length", "_truncated", "_timeouts", "_unread", "_missing_label", "_prompt_loose", "_instr_strict", "_instr_loose", "_scorer_errors"))}))


if __name__ == "__main__":
    main()
