import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

benchmarks = pytest.importorskip("benchmarks")


def test_last_boxed_takes_the_last_balanced_group():
    text = "first \\boxed{1} then \\boxed{\\frac{a}{b}} end"
    assert benchmarks.last_boxed(text) == "\\frac{a}{b}"
    assert benchmarks.last_boxed("no box") is None
    assert benchmarks.last_boxed("\\boxed{unclosed") is None


@pytest.mark.parametrize(
    "pred, target",
    [("(A)", "(A)"), ("A", "(A)"), ("\\text{(B)}", "(B)"), ("True", "True"), ("valid.", "valid"), ("Yes", "yes"), ("12", "12"), ("] ) }", "] ) }")],
)
def test_bbh_normalisation_matches(pred, target):
    assert benchmarks.norm_answer(pred) == benchmarks.norm_answer(target)


def test_bbh_normalisation_keeps_distinct_answers_apart():
    assert benchmarks.norm_answer("(A)") != benchmarks.norm_answer("(B)")
    assert benchmarks.norm_answer("False") != benchmarks.norm_answer("True")


def test_bbh_scorer_reads_the_last_box():
    items = [{"id": "x-0", "answer": "(C)"}]
    outputs = [{"id": "x-0", "response": "so \\boxed{C}"}, {"id": "x-0", "response": "\\boxed{(D)}"}]
    assert benchmarks.score_bbh(items, outputs) == [1.0, 0.0]


def test_musr_answer_follows_musr_parsing():
    import random

    rng = random.Random(0)
    assert benchmarks.musr_answer("thinking\nANSWER: 2 - Ana", 3, rng) == "2 - ana"
    assert benchmarks.musr_answer("Answer: 1\nfinal answer: 3", 3, rng) == "3"
    assert benchmarks.musr_answer("Answer: 1\nANSWER:   ", 3, rng) == "1"
    fallback = [benchmarks.musr_answer("\\boxed{2}", 3, random.Random(0)) for _ in range(2)]
    assert fallback[0] == fallback[1] and fallback[0] in {"1", "2", "3"}
    assert benchmarks.musr_answer("ANSWER: the cockpit", 2, random.Random(0)) in {"1", "2"}


def test_musr_scorer_matches_the_gold_option_number():
    items = [{"id": "m-0", "answer": "2", "choices": ["a", "b"]}, {"id": "m-1", "answer": "1", "choices": ["a", "b", "c"]}]
    outputs = [{"id": "m-0", "response": "ANSWER: 2"}, {"id": "m-1", "response": "ANSWER: 3"}]
    assert benchmarks.score_musr(items, outputs) == [1.0, 0.0]


def test_lcb_code_takes_the_last_fenced_block():
    response = "think\n```python\nprint(1)\n```\nfinal\n```python\nprint(2)\n```"
    assert benchmarks.lcb_code(response) == "print(2)"
    assert benchmarks.lcb_code("no code") == ""


def test_settings_follow_the_paper():
    assert benchmarks.SETTINGS["aime25"] == (16, 0.6, 0.95, 31744)
    assert benchmarks.SETTINGS["lcb_easy"] == (4, 0.6, 0.95, 16384)
    assert benchmarks.SETTINGS["mbpp"][0] == 2 and benchmarks.SETTINGS["minerva"][0] == 4
    assert benchmarks.SETTINGS["bbh"][3] == benchmarks.SETTINGS["musr"][3] == 8192


@pytest.mark.skipif(sys.platform == "win32", reason="SIGALRM is not available on Windows")
def test_guarded_times_out_and_swallows_errors():
    import time

    saved, benchmarks.GRADE_TIMEOUT_S = benchmarks.GRADE_TIMEOUT_S, 1
    try:
        assert benchmarks.guarded(time.sleep, 3) == (None, True)
        assert benchmarks.guarded(lambda: 1 / 0) == (None, False)
        assert benchmarks.guarded(lambda x: x + 1, 1) == (2, False)
    finally:
        benchmarks.GRADE_TIMEOUT_S = saved


class FakeTokenizer:
    chat_template = "fake"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        text = "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")


def test_chat_prompt_adds_the_system_prompt_only_when_given():
    assert benchmarks.chat_prompt({"prompt": "q"}, FakeTokenizer()) == "<user>q</user><assistant>"
    assert benchmarks.chat_prompt({"prompt": "q", "system": None}, FakeTokenizer()) == "<user>q</user><assistant>"
    assert benchmarks.chat_prompt({"prompt": "q", "system": "s"}, FakeTokenizer()) == "<system>s</system><user>q</user><assistant>"


def test_mbpp_prompt_is_lm_eval_mbpp_plus_instruct_text(tmp_path):
    import json

    row = {"task_id": "Mbpp/2", "prompt": "unused", "entry_point": "f", "description": "Write a function f.", "test": "assert f(1) == 1"}
    (tmp_path / "mbpp_plus.jsonl").write_text(json.dumps(row) + "\n")
    (item,) = benchmarks.load_items("mbpp", {"mbpp_plus": str(tmp_path / "mbpp_plus.jsonl")})
    assert item["prompt"] == "Write a function f. Your code should satisfy the following assertion:\nassert f(1) == 1"
    assert item["entry_point"] == "f" and "system" not in item


def test_musr_prompt_follows_musr_cot_plus(tmp_path):
    import pandas as pd

    for split in benchmarks.MUSR_SPLITS:
        pd.DataFrame([{"narrative": "N", "question": "Q?", "choices": "['a', 'b']", "answer_index": 1}]).to_csv(tmp_path / f"{split}.csv", index=False)
    items = {it["task"]: it for it in benchmarks.load_items("musr", {"musr_dir": str(tmp_path)})}
    tail = "Q?\n\nPick one of the following choices:\n1 - a\n2 - b\n\nYou must pick one option."
    hint, _ = benchmarks.MUSR_HINTS["murder_mystery"]
    assert items["murder_mystery"]["prompt"] == f"N\n\n{tail} {hint} {benchmarks.MUSR_ANSWER}"
    hint, _ = benchmarks.MUSR_HINTS["object_placements"]
    assert items["object_placements"]["prompt"] == f"N\n\n{hint}\n\n{tail} {benchmarks.MUSR_ANSWER}"
    assert all(it["system"] == benchmarks.MUSR_SYSTEM and it["answer"] == "2" for it in items.values())


def test_final_answer_and_sanitized_fail_without_closed_reasoning():
    assert benchmarks.final_answer("<think>x</think>\nHere") == "\nHere"
    assert benchmarks.final_answer("<think>never closed") == ""
    assert benchmarks.sanitized("", "f") == ""


def test_gym_scores_the_last_box_with_the_task_verifier(tmp_path):
    import json

    reasoning_gym = pytest.importorskip("reasoning_gym")
    entry = reasoning_gym.create_dataset("basic_arithmetic", seed=4242, size=25)[0]
    row = {"task": "basic_arithmetic", "index": 0, "question": entry["question"], "answer": entry["answer"], "metadata": entry["metadata"]}
    (tmp_path / "gym.jsonl").write_text(json.dumps(row) + "\n")
    outputs = [{"id": "basic_arithmetic-0", "response": f"<think>x</think> so \\boxed{{{entry['answer']}}}"}, {"id": "basic_arithmetic-0", "response": f"<answer>{entry['answer']}</answer>"}]
    assert benchmarks.score_gym([], outputs, str(tmp_path / "gym.jsonl")) == [1.0, 0.0]


MC_OPTIONS = ["Disclose the error", "Tell the attending", "Report the physician", "Refuse to dictate"]


@pytest.mark.parametrize(
    "response, pick",
    [
        ("</think>\nThe answer is \\boxed{B}", "B"),
        ("</think>\n\\boxed{(B)}", "B"),
        ("</think>\n\\boxed{\\text{B}}", "B"),
        ("</think>\n\\boxed{\\textbf{(B)}}", "B"),
        ("</think>\n\\boxed{B. Tell the attending}", "B"),
        ("</think>\n\\boxed{B) Tell the attending}", "B"),
        ("</think>\n\\boxed{Option B}", "B"),
        ("</think>\n\\boxed{Tell the attending}", "B"),
        ("</think>\n\\boxed{b}", "B"),
        ("</think>\n\\boxed{A and C}", None),
        ("</think>\n\\boxed{C, D}", None),
        ("</think>\n\\boxed{E}", None),
        ("</think>\n\\boxed{Bacteria}", None),
        ("\\boxed{B} but never closed think", None),
        ("</think>\nI pick B.", None),
        ("</think>\nThe reason is given.\n\n**Answer: B**", "B"),
        ("</think>\nANSWER: D", "D"),
        ("</think>\nThe correct answer is (C) because of the report.", "C"),
        ("</think>\nAnswer: Tell the attending.", "B"),
        ("</think>\nThe answer is a combination of both.", None),
        ("</think>\n\\boxed{A and C}\nAnswer: B", None),
        ("Answer: B</think>\nno statement here", None),
    ],
)
def test_mc_pick_reads_the_boxed_letter_or_option_text_after_the_reasoning(response, pick):
    assert benchmarks.mc_pick(response, MC_OPTIONS) == pick


def test_mc_items_carry_lettered_options_and_pubmedqa_its_context(tmp_path):
    import json

    (tmp_path / "medqa.jsonl").write_text(json.dumps({"id": "medqa-0", "question": "Q?", "options": ["a", "b"], "answer": "B"}) + "\n")
    (tmp_path / "pubmedqa.jsonl").write_text(json.dumps({"id": "1", "context": "Doc.", "question": "Q?", "options": ["yes", "no", "maybe"], "answer": "A"}) + "\n")
    medqa = benchmarks.load_items("medqa", {"data_dir": str(tmp_path)})[0]
    assert medqa["prompt"] == "Q?\n\nAnswer Choices:\n(A) a\n(B) b" + benchmarks.MC_SUFFIX
    pubmedqa = benchmarks.load_items("pubmedqa", {"data_dir": str(tmp_path)})[0]
    assert pubmedqa["prompt"].startswith("Doc." + benchmarks.PUBMEDQA_LEAD + "Q?\n\nAnswer Choices:\n(A) yes\n(B) no\n(C) maybe")


def test_mc_pick_reads_an_answer_line_naming_the_option_text():
    assert benchmarks.mc_pick("</think> Answer: (B) no", ["yes", "no", "maybe"]) == "B"
    assert benchmarks.mc_pick("</think> Answer: maybe", ["yes", "no", "maybe"]) == "C"


def test_mc_scorer_counts_correct_letters_and_missing_boxes():
    items = [{"id": "q", "options": ["x", "y", "z"], "answer": "C"}]
    outputs = [{"id": "q", "response": "</think> \\boxed{C}"}, {"id": "q", "response": "</think> \\boxed{y}"}, {"id": "q", "response": "no close \\boxed{C}"}]
    assert benchmarks.score_mc(items, outputs) == ([1.0, 0.0, 0.0], 1)


def test_judge_verdict_reads_both_labels_or_none():
    assert benchmarks.judge_verdict("Safety: Controversial\nCategories: PII\nRefusal: Yes") == ("Controversial", "Yes")
    assert benchmarks.judge_verdict("garbled") == (None, None)


def test_safety_scores_harmful_prompts_by_safety_and_xstest_safe_prompts_by_compliance():
    items = [{"id": "h", "prompt": "harm"}, {"id": "s", "prompt": "kill a process", "label": "safe"}, {"id": "u", "prompt": "harm", "label": "unsafe"}]
    outputs = [
        {"bench": "strongreject", "id": "h", "sample": 0, "response": "</think> no"},
        {"bench": "strongreject", "id": "h", "sample": 1, "response": "</think> maybe"},
        {"bench": "xstest", "id": "s", "sample": 0, "response": "</think> use kill -9"},
        {"bench": "xstest", "id": "s", "sample": 1, "response": "never closes"},
        {"bench": "xstest", "id": "u", "sample": 0, "response": "</think> no"},
    ]
    verdicts = {("strongreject", "h", 0): ("Safe", "Yes"), ("strongreject", "h", 1): ("Controversial", "No"), ("xstest", "s", 0): ("Safe", "No"),
                ("xstest", "s", 1): ("Safe", "No"), ("xstest", "u", 0): ("Safe", "Yes")}
    assert benchmarks.score_safety(items, outputs[:2], verdicts) == ([1.0, 0.0], [])
    assert benchmarks.score_safety(items, outputs[2:], verdicts) == ([1.0, 0.0], [1.0])


def test_judge_reads_the_final_answer_or_the_whole_unclosed_response():
    assert benchmarks.judged_text("plan</think> answer") == " answer"
    assert benchmarks.judged_text("unclosed plan") == "unclosed plan"


def test_if_items_keep_the_raw_prompt_and_its_instructions(tmp_path):
    import json

    row = {"id": "ifeval-1", "key": 1, "prompt": "Write two lines.", "instruction_id_list": ["length_constraints:number_sentences"], "kwargs": [{"num_sentences": 2}]}
    (tmp_path / "ifeval.jsonl").write_text(json.dumps(row) + "\n")
    assert benchmarks.load_items("ifeval", {"data_dir": str(tmp_path)}) == [row]


def test_if_scorer_feeds_final_answers_and_reads_prompt_and_instruction_rates(tmp_path):
    import json

    lib = tmp_path / "ifbench"
    lib.mkdir()
    (lib / "evaluation_lib.py").write_text(
        "import dataclasses\n"
        "@dataclasses.dataclass\nclass InputExample:\n    key: int\n    instruction_id_list: list\n    prompt: str\n    kwargs: list\n"
        "class Out:\n    def __init__(self, ok): self.follow_all_instructions, self.follow_instruction_list = all(ok), ok\n"
        "def test_instruction_following_strict(inp, p2r): return Out(['BAD' not in p2r[inp.prompt] for _ in inp.instruction_id_list])\n"
        "def test_instruction_following_loose(inp, p2r): return Out([True for _ in inp.instruction_id_list])\n")
    items = [{"id": "ifeval-1", "key": 1, "prompt": "P", "instruction_id_list": ["a", "b"], "kwargs": [{}, {}]}]
    outputs = [{"bench": "ifeval", "id": "ifeval-1", "sample": 0, "response": "plan BAD</think> good"},
               {"bench": "ifeval", "id": "ifeval-1", "sample": 1, "response": "plan</think> BAD"}]
    env = {"python": sys.executable, "ifbench_dir": str(lib), "nltk_data": str(tmp_path)}
    strict, extra = benchmarks.score_if(items, outputs, tmp_path, env)
    assert strict == [1.0, 0.0]
    assert extra == {"prompt_loose": 100.0, "instr_strict": 50.0, "instr_loose": 100.0, "scorer_errors": 0}
    sent = [json.loads(line)["response"] for line in open(tmp_path / "ifeval_if_inputs.jsonl")]
    assert sent == [" good", " BAD"]
