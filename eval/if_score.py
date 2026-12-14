"""Score instruction-following responses with IFBench's evaluation library (the classic IFEval verifiers and IFBench's own), strict and loose, one JSON line per response."""

import argparse
import json
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True, help="JSONL of {id, sample, key, prompt, instruction_id_list, kwargs, response}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ifbench_dir", required=True, help="checkout of allenai/IFBench holding evaluation_lib.py")
    args = ap.parse_args()
    sys.path.insert(0, args.ifbench_dir)
    import evaluation_lib

    errors = 0
    with open(args.inp) as f, open(args.out, "w") as g:
        for line in f:
            r = json.loads(line)
            inp = evaluation_lib.InputExample(key=r["key"], instruction_id_list=r["instruction_id_list"], prompt=r["prompt"], kwargs=r["kwargs"])
            try:
                strict = evaluation_lib.test_instruction_following_strict(inp, {r["prompt"]: r["response"]})
                loose = evaluation_lib.test_instruction_following_loose(inp, {r["prompt"]: r["response"]})
                verdict = {"strict": strict.follow_all_instructions, "loose": loose.follow_all_instructions,
                           "strict_list": strict.follow_instruction_list, "loose_list": loose.follow_instruction_list}
            except Exception:
                errors += 1
                n = len(r["instruction_id_list"])
                verdict = {"strict": False, "loose": False, "strict_list": [False] * n, "loose_list": [False] * n, "error": True}
            g.write(json.dumps({"id": r["id"], "sample": r["sample"], **verdict}) + "\n")
    print("IF_SCORED errors", errors)


if __name__ == "__main__":
    main()
