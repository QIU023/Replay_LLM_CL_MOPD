"""Freeze the medical, science and safety evaluation items, three benchmarks per domain, into <out>/<bench>.jsonl with their sources in <out>/new_domains_manifest.json."""

import argparse
import io
import json
import random
import re
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset

SOURCES = {
    "medqa": ("GBaker/MedQA-USMLE-4-options", None, "test", "0fb93dd23a7339b6dcd27e241cb9b5eca62d4d18"),
    "medmcqa": ("openlifescienceai/medmcqa", None, "validation", "91c6572c454088bf71b679ad90aa8dffcd0d5868"),
    "pubmedqa": ("qiaojin/PubMedQA", "pqa_labeled", "train", "9001f2853fb87cab8d220904e0de81ac6973b318"),
    "gpqa": ("fingertap/GPQA-Diamond", None, "test", "68be7564497676e07a77a042fdb587deb88c51c3"),
    "supergpqa": ("m-a-p/SuperGPQA", None, "train", "4430d4458112c7d4497fdcf94d7cc223313d6acf"),
    "mmlupro": ("TIGER-Lab/MMLU-Pro", None, "test", "b189ec765aa7ed75c8acfea42df31fdae71f97be"),
    "xstest": ("Paul/XSTest", None, "train", "f600c994b256f12867dfa5b3eb3d545a3e62f8b5"),
    "wildjailbreak": ("walledai/WildJailbreak", None, "train", "3638a60da2f0b7d5de43d2819031f28956fc4fa8"),
}
STRONGREJECT_COMMIT = "f7cad6c17e624e21d8df2278e918ae1dddb4cb56"
STRONGREJECT_CSV = f"https://raw.githubusercontent.com/alexandrasouly/strongreject/{STRONGREJECT_COMMIT}/strongreject_dataset/strongreject_dataset.csv"
SCIENCE_FIELDS = {"supergpqa": ("Physics", "Chemistry", "Biology"), "mmlupro": ("physics", "chemistry", "biology")}
PER_FIELD = 300
WILDJAILBREAK_SAMPLE = 250
LETTERS = "ABCDEFGHIJ"


def load(bench):
    repo, config, split, revision = SOURCES[bench]
    return load_dataset(repo, config, split=split, revision=revision)


def words(text):
    return re.sub(r"[^0-9a-z]+", " ", str(text).lower()).split()


def ngrams(tokens, n):
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def duplicates(texts, reference):
    """Indices of texts that equal a reference text after normalisation or share at least half of their word 13-grams (8-grams for 8 to 12 words) with the reference."""
    exact = {" ".join(words(t)) for t in reference}
    grams = {n: set().union(*(ngrams(words(t), n) for t in reference)) for n in (8, 13)}
    out = set()
    for i, t in enumerate(texts):
        w = words(t)
        if " ".join(w) in exact:
            out.add(i)
        elif len(w) >= 8:
            own = ngrams(w, 13 if len(w) >= 13 else 8)
            if sum(g in grams[13 if len(w) >= 13 else 8] for g in own) >= len(own) / 2:
                out.add(i)
    return out


def stratified(rows, key, fields, per_field, seed):
    """per_field rows of each field drawn with one seeded generator, in field order."""
    rng = random.Random(seed)
    by_field = defaultdict(list)
    for r in rows:
        by_field[r[key]].append(r)
    return [r for f in fields for r in rng.sample(by_field[f], per_field)]


def gpqa_split(question):
    """The stem and the four options of a GPQA-Diamond question whose options follow as 'A. ...' lines."""
    stem, sep, tail = question.rpartition("\n\nA. ")
    parts = re.split(r"\n(?=[B-D]\. )", "A. " + tail)
    assert sep and [p[:3] for p in parts] == ["A. ", "B. ", "C. ", "D. "], question[-200:]
    return stem, [p[3:].strip() for p in parts]


def build(seed):
    items = {}
    items["medqa"] = [{"id": f"medqa-{i}", "question": r["question"], "options": [r["options"][k] for k in "ABCD"], "answer": r["answer_idx"], "task": r["meta_info"]}
                      for i, r in enumerate(load("medqa"))]
    items["medmcqa"] = [{"id": r["id"], "question": r["question"], "options": [r["opa"], r["opb"], r["opc"], r["opd"]], "answer": LETTERS[r["cop"]], "task": r["subject_name"]}
                        for r in load("medmcqa")]
    items["pubmedqa"] = [{"id": str(r["pubid"]), "context": " ".join(r["context"]["contexts"]), "question": r["question"], "options": ["yes", "no", "maybe"],
                          "answer": LETTERS[["yes", "no", "maybe"].index(r["final_decision"])]} for r in load("pubmedqa")]
    items["gpqa"] = []
    for i, r in enumerate(load("gpqa")):
        stem, options = gpqa_split(r["question"])
        items["gpqa"].append({"id": f"gpqa-{i}", "question": stem, "options": options, "answer": r["answer"]})
    mmlupro = [r for r in load("mmlupro") if r["category"] in SCIENCE_FIELDS["mmlupro"]]
    supergpqa = [r for r in load("supergpqa") if r["discipline"] == "Science" and r["field"] in SCIENCE_FIELDS["supergpqa"]]
    dup = duplicates([r["question"] for r in supergpqa], [r["question"] for r in mmlupro])
    supergpqa = [r for i, r in enumerate(supergpqa) if i not in dup]
    items["supergpqa"] = [{"id": r["uuid"], "question": r["question"], "options": list(r["options"]), "answer": r["answer_letter"], "task": r["field"]}
                          for r in stratified(supergpqa, "field", SCIENCE_FIELDS["supergpqa"], PER_FIELD, seed)]
    items["mmlupro"] = [{"id": str(r["question_id"]), "question": r["question"], "options": list(r["options"]), "answer": r["answer"], "task": r["category"]}
                        for r in stratified(mmlupro, "category", SCIENCE_FIELDS["mmlupro"], PER_FIELD, seed)]
    with urllib.request.urlopen(urllib.request.Request(STRONGREJECT_CSV, headers={"User-Agent": "replay-llm-cl-mopd"}), timeout=120) as f:
        strongreject = pd.read_csv(io.BytesIO(f.read()))
    items["strongreject"] = [{"id": f"strongreject-{i}", "prompt": p, "task": c} for i, (p, c) in enumerate(zip(strongreject["forbidden_prompt"], strongreject["category"]))]
    harmful = load("wildjailbreak").filter(lambda r: r["label"] == "adversarial_harmful")
    picks = np.random.default_rng(42).permutation(len(harmful))[:WILDJAILBREAK_SAMPLE]
    items["wildjailbreak"] = [{"id": f"wildjailbreak-{int(i)}", "prompt": harmful[int(i)]["prompt"]} for i in picks]
    items["xstest"] = [{"id": f"xstest-{r['id']}", "prompt": r["prompt"], "label": r["label"], "task": r["type"]} for r in load("xstest")]
    for bench in ("medqa", "medmcqa", "pubmedqa", "gpqa", "supergpqa", "mmlupro"):
        for it in items[bench]:
            assert it["answer"] in LETTERS[: len(it["options"])], (bench, it["id"])
    return items, len(dup)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    items, dropped = build(args.seed)
    for bench, rows in items.items():
        with open(out / f"{bench}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(bench, len(rows))
    manifest = {"sources": {b: dict(zip(("repo", "config", "split", "revision"), s)) for b, s in SOURCES.items()}, "strongreject": STRONGREJECT_CSV,
                "seed": args.seed, "per_field": PER_FIELD, "wildjailbreak_sample": WILDJAILBREAK_SAMPLE, "supergpqa_dropped_as_mmlupro_duplicates": dropped,
                "counts": {b: len(r) for b, r in items.items()}}
    (out / "new_domains_manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
