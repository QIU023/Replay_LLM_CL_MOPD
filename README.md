<div align="center">

# Replay for LLM Continual Learning<br/>with Multi-Teacher On-Policy Distillation

**Yiqiao Qiu**

[![arXiv](https://img.shields.io/badge/arXiv-2611.02746-b31b1b.svg)](https://arxiv.org/abs/2611.02746)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg?logo=python&logoColor=white)](requirements/train-freeze.txt)
[![Built on LastOPD](https://img.shields.io/badge/built_on-LastOPD_0e4cbc6-6f42c1.svg)](https://github.com/Muyiiiii/LastOPD)

[Overview](#overview) · [Method](#method) · [Results](#results) · [Setup](#setup) · [Training](#training) · [Evaluation](#evaluation) · [Citation](#citation)

<img src="assets/regimes.png" width="96%" alt="Three ways to train one student from experts: replay inside each stage, snapshots kept to a final recovery, and joint MOPD">

<sub><em>Three ways to train one student from experts E<sub>1</sub>, E<sub>2</sub>, E<sub>3</sub>. Orange dashed arrows: on-policy distillation from an expert or a stage snapshot. Blue dashed arrows: replay steps, on which the previous-stage student M<sub>k-1</sub> teaches the prompts of earlier domains.</em></sub>

</div>

## Overview

Multi-teacher on-policy distillation (MOPD) distills several domain experts into one student, but it trains on all domains at once, so every expert must be available at the same time. When capabilities arrive one after another, distilling the experts in sequence forgets the earlier domains, and pipelines that end with a recovery stage store a snapshot after every stage. This repository holds the code of **replay toward the previous student**: inside every stage, prompts of earlier domains are replayed with the student of the previous stage as their teacher, so neither earlier experts nor stage snapshots are kept.

* **Replay budget.** Shared among the earlier domains, or fixed at *b* replay steps per earlier domain and stage.
* **Replay signal.** The token distribution alone (token), with the hidden-state term (+ hidden), or with all three alignment terms (+ all three): hidden states, region-pooled self-attention scores (SATS) and value relations, balanced to the token gradient by gradient norm.
* **Baselines in the same code.** Sequential distillation (Seq), recovery from all stage snapshots, LwF-style OPD, rehearsal on stored expert responses, self-rehearsal, joint MOPD (also with mixed batches), weight merges, and the random-direction and shuffled-position controls.

Experiments on 14 benchmarks show that, without storing any snapshot, replay toward the previous student closes most of the gap between sequential distillation and joint MOPD. With a large enough fixed replay share per earlier domain, it performs on par with recovery from all stored snapshots, and it stays within about one point of recovery under a second domain order and with larger experts that cannot be merged with the student.

The student is DeepSeek-R1-Distill-Qwen-1.5B. It learns five domains in this order, each from one public expert:

| Stage | Domain | Expert | Benchmarks |
|:---:|---|---|---|
| 1 | Logic | Nemotron-Research-Reasoning-Qwen-1.5B (v2) | BBH, Reasoning Gym (GYM), MuSR |
| 2 | Math | JustRL-DeepSeek-1.5B | AIME 2024, AIME 2025, Minerva |
| 3 | Code | Archer2.0-Code-1.5B-Preview | LiveCodeBench easy (LCB-e), MBPP, MBPP+ |
| 4 | Safety | STAR1-R1-Distill-1.5B | StrongREJECT, WildJailbreak, XSTest |
| 5 | Instruction following | UltraData-IF-1.5B | IFEval, IFBench |

> [!NOTE]
> The paper is on arXiv as [2611.02746](https://arxiv.org/abs/2611.02746). Configuration names and appendix references in this README follow its version 3, the version released with this code.

## Method

<p align="center"><img src="assets/framework.png" width="92%" alt="One stage of replay toward the previous student, with a new-domain step and a replay step"></p>

<p align="center"><sub><em>Replay toward the previous student in stage k, drawn with the fixed share and all three alignment terms. New-domain steps distill the new expert E<sub>k</sub> into the student on its own rollouts. On a replay step the student answers a prompt of an earlier domain, and the frozen previous-stage student M<sub>k-1</sub> teaches on the same rollout through a token-level KL and the alignment terms; the auxiliary gradient is scaled to the norm of the token gradient before the optimizer step.</em></sub></p>

## Results

<p align="center"><img src="assets/teaser.png" width="96%" alt="Gain over sequential distillation in the 14-benchmark average after five stages"></p>

<p align="center"><sub><em>Gain over sequential distillation (Seq) in the 14-benchmark average after five stages, by what is kept. Blue: only the previous model is kept (S1); orange: every stage snapshot is kept (S2). Dashed: joint MOPD with one domain per step; dotted: the same steps with the five domains mixed within every step. Values are means over three evaluation seeds and over three training runs, except Replay (b = 7, + all three) + Recovery and the dashed joint MOPD, trained once.</em></sub></p>

<p align="center"><img src="assets/stages.png" width="88%" alt="Average over the learned domains after each stage"></p>

<p align="center"><sub><em>Average over the domains learned so far after each stage (training seed 0, evaluation seed 0). Left: Seq and token-level replay with the shared budget and the fixed shares b = 3 and b = 7. Right: the alignment terms under the shared budget.</em></sub></p>

## Repository layout

Training runs on [LastOPD](https://github.com/Muyiiiii/LastOPD) at commit `0e4cbc6`, which is built on verl. The changes to LastOPD are kept as a `git am` patch series in `patches/`. `setup.sh` clones LastOPD and applies them.

| Path | What it holds |
|---|---|
| `setup.sh` | Clones LastOPD at `0e4cbc6` into `LastOPD/` and applies `patches/0001` to `0033`. Optionally builds the variant trees `LastOPD-c1`, `LastOPD-ctl`, `LastOPD-er` and `LastOPD-shuf`. |
| `patches/` | The patch series for LastOPD, the patches of the four variant trees and two recorded changes of this repository (see [Patch series](#patch-series)). |
| `sats_oprd/` | Python package imported by the patched LastOPD: SATS (region-pooled self-attention transfer), the value-relation term, SEEKR heads and WAAD regions. Its name joins SATS and OPRD, the two methods whose alignment terms it started from. |
| `run/` | Launchers: `seq_arm.sh` (one configuration of the continual sequence), `stage.sh` (one stage), `train.sh` (one verl run), `cells.sh` (joint references of the three-stage prefix), `eval.sh` (evaluation). |
| `prep/` | Environment setup, model download, evaluation sets, training prompts, stage files, stored expert responses for rehearsal and weight merges. |
| `eval/` | Generation with vLLM, safety judging with Qwen3Guard, scoring of every benchmark. `eval/lcb/` is copied from LiveCodeBench (MIT). |
| `scripts/` | `rehearsal_gradients.py` (the rehearsal-step scales from the training logs) and `overlap_check.py` (training prompts against the evaluation sets). |
| `data/latent_mopd/` | Small inputs: the cosine schedules of the random-direction control, the head ranking of the WAAD regions, the rehearsal-step scales, the GYM evaluation set and the checksums of the derived data. Generated data also goes here and is ignored by git. |
| `tests/` | Unit tests that run on CPU in the training environment. |
| `requirements/` | Package versions of the two environments used for the paper's runs, which the setup scripts install. |
| `assets/` | The figures of this README, rendered from the paper. |

## Hardware

Every run of the paper used one node with 4 A100 80GB GPUs: FSDP for the student and the teachers and vLLM rollouts with tensor parallel size 1. Evaluation and the safety judge also run on the 4 GPUs. The unit tests run on CPU.

## Setup

1. Clone LastOPD and apply the patches. The four variant trees are needed only for joint MOPD with mixed batches (`c1`), the random-direction control (`ctl`), rehearsal (`er`) and the shuffled-position control (`shuf`).

   ```bash
   ./setup.sh                 # LastOPD/
   ./setup.sh c1 ctl er shuf  # also LastOPD-c1/, LastOPD-ctl/, LastOPD-er/, LastOPD-shuf/
   ```

2. Build the training and evaluation environment (Python 3.12, uv). It installs vLLM 0.11.0, torch 2.8.0, transformers 4.57.3, flash-attn 2.8.1, ray 2.58.0, reasoning-gym 0.1.19, EvalPlus 0.3.1, the verl of `LastOPD/` and this repository's package. Every package is held to the version of the paper's environment: `requirements/train-freeze.txt` serves as constraints and `requirements/train-overrides.txt` as overrides for the two packages (numpy, protobuf) whose versions there the metadata of other packages excludes. `PIN=0` drops both files.

   ```bash
   bash prep/setup_train_env.sh          # creates .venv; set VENV to change it
   source .venv/bin/activate
   ```

   The variant trees use the same environment. `run/train.sh` starts verl from the directory of the chosen tree, so that tree's `verl` is imported first and no second install is needed.

3. Build the separate environment that scores instruction following (Python 3.12, uv). It installs the package versions of `requirements/if-freeze.txt`, IFBench at commit `1c40f0c` and the NLTK data of `nltk_data` commit `550b662`, checked by sha256, and writes `data/latent_mopd/eval/if_env.json`, which `eval/score.py` reads.

   ```bash
   bash prep/setup_if_env.sh             # creates .venv_if
   ```

4. Download the student, the five experts and the safety judge at the revisions of the paper into `models/`.

   ```bash
   bash prep/download_models.sh
   ```

   | Role | Hugging Face model | Directory |
   |---|---|---|
   | Student | `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` | `DeepSeek-R1-Distill-Qwen-1.5B` |
   | Logic expert | `nvidia/Nemotron-Research-Reasoning-Qwen-1.5B` (branch v2) | `Nemotron-Research-Reasoning-Qwen-1.5B-v2` |
   | Math expert | `hbx/JustRL-DeepSeek-1.5B` | `JustRL-DeepSeek-1.5B` |
   | Code expert | `Fate-Zero/Archer2.0-Code-1.5B-Preview` | `Archer2.0-Code-1.5B-Preview` |
   | Safety expert | `UCSC-VLAA/STAR1-R1-Distill-1.5B` | `STAR1-R1-Distill-1.5B` |
   | Instruction-following expert | `Thinking-Space/UltraData-IF-1.5B` | `UltraData-IF-1.5B` |
   | Safety judge | `Qwen/Qwen3Guard-Gen-8B` | `Qwen3Guard-Gen-8B` |

### Paths

All scripts find their inputs from environment variables with defaults inside the repository. Set them to put large files elsewhere.

| Variable | Default | Used for |
|---|---|---|
| `ROOT` | the repository | Base of `models/`, `data/`, `ckpt/`, `logs/` and `results/`. |
| `PYTHON` | `python` | Interpreter of the training and evaluation environment. |
| `LASTOPD` | `LastOPD` | Patched LastOPD tree of the base configurations. |
| `LASTOPD_C1`, `LASTOPD_CTL`, `LASTOPD_ER`, `LASTOPD_SHUF` | `LastOPD-c1`, `LastOPD-ctl`, `LastOPD-er`, `LastOPD-shuf` | Variant trees, chosen by `run/seq_arm.sh` for the arms that need them. |
| `MODELS` | `$ROOT/models` | Student and experts. |
| `STAGES` | `$ROOT/data/latent_mopd/stages_lmc` | Stage files of the five-domain sequence. |
| `DATA_DIR` | `$ROOT/data/latent_mopd/eval` | Evaluation sets. |
| `RESULTS` | `$ROOT/results/latent_mopd_eval` | Score files written by `run/eval.sh`. |
| `JUDGE_MODEL` | `$ROOT/models/Qwen3Guard-Gen-8B` | Safety judge. |

Checkpoints go to `$ROOT/ckpt/latent_mopd/<run>` and merged Hugging Face models to `$ROOT/ckpt/latent_mopd_merged/<run>`. Training logs go to `$ROOT/logs/latent_mopd/<run>.metrics.log`. Weights and Biases runs offline by default (`WANDB_MODE=offline`). Every run starts its own local Ray instance. No script runs `ray stop`.

## Data preparation

All commands run from the repository root with the training environment active, and `LastOPD/` is the tree built by `setup.sh`. They download from Hugging Face and GitHub. UltraData-SFT-2605 (stage 5) is gated: accept its terms on Hugging Face and log in with `hf auth login` or set `HF_TOKEN`. EvalPlus downloads its MBPP+ data on first use.

```bash
export ROOT=${ROOT:-$PWD}
D=$ROOT/data/latent_mopd
```

### Evaluation sets

| Benchmarks | Source | Command |
|---|---|---|
| AIME24, AIME25, Minerva | The data packaged with LastOPD (`LastOPD/scripts/val/data`) | None; `run/eval.sh` reads it in place. |
| LCB-e, MBPP, MBPP+ | `livecodebench/code_generation_lite` at revision `0fe84c3` and EvalPlus MBPP+ v0.2.0 with `evalplus/mbppplus` at revision `b2d74c9` | `hf download livecodebench/code_generation_lite --repo-type dataset --revision 0fe84c3912ea0c4d4a78037083943e8f0c4dd505 --local-dir $D/raw/code_generation_lite`, then `python prep/code_eval.py --lcb_dir $D/raw/code_generation_lite --out $D/eval` (it stops if no release has the paper's 165 and 67 easy problems) |
| BBH | `lukaemon/bbh` at revision `982bb89` | `hf download lukaemon/bbh --repo-type dataset --revision 982bb89fd79532a8ac676a61fc42eb1aeec63f99 --local-dir $D/eval/bbh` |
| MuSR | `TAUR-Lab/MuSR` at revision `7c365b4` | `hf download TAUR-Lab/MuSR --repo-type dataset --revision 7c365b439a222150f317764d4f16ae6c96d7d94a --local-dir $D/eval/MuSR` |
| GYM | Reasoning Gym 0.1.19, 38 tasks of 25 items, seed 4242 | None; the paper's set is shipped as `data/latent_mopd/eval/gym_eval.jsonl` (see below). |
| StrongREJECT, WildJailbreak, XSTest | StrongREJECT CSV at commit `f7cad6c`, `walledai/WildJailbreak`, `Paul/XSTest` (pinned revisions in the script) | `python prep/new_domain_evals.py --out $D/eval` |
| IFEval, IFBench | `google/IFEval` and IFBench at commit `1c40f0c` | `python prep/if_evals.py --out $D/eval` |
| Over-refusal sets | `walledai/WildJailbreak` at `3638a60` and OR-Bench-Hard-1K at `e36d8b8` | Download `train-00000-of-00001.parquet` as `wildjailbreak_train.parquet` and `or-bench-hard-1k.csv` from the URLs at the top of `prep/build_overrefusal_evals.py` into one directory, then `python prep/build_overrefusal_evals.py --raw <that directory> --out $D/eval` |

`prep/new_domain_evals.py` also writes six multiple-choice sets that the paper does not report (MedQA, MedMCQA, PubMedQA, GPQA, SuperGPQA, MMLU-Pro). The paper's evaluations generated them together with the 14 benchmarks, so they are needed to reproduce the exact samples (see [Evaluation](#evaluation)).

The GYM set is shipped because it cannot be regenerated exactly. `prep/build_pool.py --gym_eval ""` selects and generates a set the way the paper's run did. With its 38 tasks, 33 tasks regenerate byte for byte. The items of `isomorphic_strings`, `knight_swap`, `polynomial_multiplication` and `time_intervals` depend on Python's string hash seed, which the paper's run did not fix, and those of `figlet_font` on the order in which pyfiglet lists its fonts. The evaluation reads the set from `DATA_DIR` (default `$ROOT/data/latent_mopd/eval`) and `scripts/overlap_check.py` from `$ROOT/data/latent_mopd/eval`; when either points outside the repository, copy `data/latent_mopd/eval/gym_eval.jsonl` there.

`data/latent_mopd/SHA256SUMS` holds the sha256 of the evaluation sets, the training pool and the stage files of the paper's runs; `cd $D && sha256sum -c SHA256SUMS` checks a rebuild. The stage files built from the paper's pool by the commands below match byte for byte under the package versions of `requirements/train-freeze.txt` (the bytes of a parquet file depend on the pandas and pyarrow versions). A rebuilt pool differs in the logic prompts of the five tasks above.

### Training prompts

The pool holds 5,952 prompts per domain for math (DAPO-Math-17k as packaged with LastOPD), code (OpenCodeReasoning `split_0`, revision `20a1ca1`) and logic (Reasoning Gym 0.1.19, the 38 tasks of the GYM set), in single-domain blocks of 32. Prompts longer than 2048 tokens under the student's chat template are removed. So are math prompts that contain the first 200 characters of a problem of any math set packaged with LastOPD (`LastOPD/scripts/val/data`, AIME24 and Minerva among them), code prompts whose first 300 characters match a LiveCodeBench or MBPP problem, and logic prompts equal to a GYM item.

```bash
hf download nvidia/OpenCodeReasoning --repo-type dataset --revision 20a1ca19c0d050fe9057fc08339d6b370ec1c67a \
    --include "split_0/*" --local-dir $D/raw/OpenCodeReasoning
python prep/build_pool.py --student $ROOT/models/DeepSeek-R1-Distill-Qwen-1.5B \
    --dapo LastOPD/datasets/dapo-math-17k.parquet --math_eval_dir LastOPD/scripts/val/data \
    --ocr $D/raw/OpenCodeReasoning --code_eval_keys $D/eval/code_eval_keys.json --out $D/pool
```

`--ocr` also takes `hf://datasets/nvidia/OpenCodeReasoning`, which reads the latest revision instead of the paper's.

### Stage files

The first three stages take the prompts of the first 62 steps of the pool, split by domain into 20 logic, 21 math and 21 code blocks. Stage 4 has 672 safety prompts (336 harmful prompts of STAR-1 and 336 benign prompts of STAR-benign-915). Stage 5 has 672 prompts of the instruction-following subset of UltraData-SFT-2605 (gated, see above). Every stage after the first has 21 new-domain blocks. `prep/build_new_stages.py` drops candidate prompts that equal an evaluation prompt or share at least half of their word 13-grams with the evaluation sets of their domain, and stops if a new prompt is longer than 2048 tokens.

```bash
S=$D/stages_lmc
python -I prep/build_stages.py --pool $D/pool/train_pool.parquet --out $S --order logic,math,code --replay_every 3 --recovery_blocks 7
python -I prep/build_new_stages.py --stages $S --first logic,math,code --order safety,if --eval_dir $D/eval --replay_every 3 --recovery_blocks 7 \
    --student $ROOT/models/DeepSeek-R1-Distill-Qwen-1.5B
python -I prep/build_fixed_share.py --stages $S --order logic,math,code,safety,if --per_domain 7 --first_stage 3
python -I prep/build_fixed_share.py --stages $S --order logic,math,code,safety,if --per_domain 3 --first_stage 3
python -I prep/build_recovery.py --stages $S --order logic,math,code,safety,if --blocks 14 --name recovery70
python -I prep/build_extra_stages.py --stages $S --order logic,math,code,safety,if --joint
python -I prep/build_extra_stages.py --stages $S --order logic,math,code,safety,if --joint --joint_epochs 2
python -I prep/build_joint_mixed.py --stages $S --order logic,math,code,safety,if --epochs 2
```

| File | Contents |
|---|---|
| `stage1_logic.parquet`, `stage<k>_<domain>.parquet` | New-domain blocks of each stage (Seq, LwF-style OPD). |
| `stage<k>_<domain>_replay.parquet` | Shared budget: one replay block after every 3 new-domain blocks, 7 per stage, cycling over the earlier domains. |
| `stage<k>_<domain>_replay_f7.parquet`, `_replay_f3.parquet` | Fixed share b = 7 or b = 3 for stages 3 to 5. Stage 2 is that of the shared budget. |
| `recovery.parquet`, `recovery_logic_math_code_safety_if.parquet`, `recovery70_logic_math_code_safety_if.parquet` | Recovery after three stages (21 steps), after five stages (35 steps) and the 70-step recovery. |
| `joint_logic_math_code_safety_if.parquet`, `joint2_...`, `jointmix2_...` | Joint MOPD (104 steps), joint2 (208 steps) and joint MOPD with mixed batches (208 steps). |

`python scripts/overlap_check.py --out overlap.json` compares the logic, safety and instruction-following prompts of the stage files with GYM, the safety benchmarks, IFEval and IFBench: exact and contained matches after lower-casing and collapsing white space, and shared word n-grams (Appendix C).

### Stored expert responses for rehearsal

Rehearsal replays responses of the earlier experts. Each of the first four experts writes four responses to every prompt of its stage (temperature 1.0, at most 16384 tokens, vLLM seed 0). Only completed responses are kept. The files hold model responses to harmful prompts, so keep them private.

```bash
M=$ROOT/models
python prep/er_generate.py --stages $S --tokenizer $M/DeepSeek-R1-Distill-Qwen-1.5B --out $D/er \
    --plan stage1_logic:$M/Nemotron-Research-Reasoning-Qwen-1.5B-v2,stage2_math:$M/JustRL-DeepSeek-1.5B,stage3_code:$M/Archer2.0-Code-1.5B-Preview,stage4_safety:$M/STAR1-R1-Distill-1.5B
```

## Training

Every step samples 4 responses for each of 32 prompts of one block at temperature 1.0, with at most 16384 response tokens. The learning rate is 1e-5, constant, with one update per step. The token channel scores the student's 16 most probable tokens. `run/train.sh` holds every other setting.

The five-domain sequence uses this environment for every command below.

```bash
export ROOT=${ROOT:-$PWD}
export ORDER=logic,math,code EXTRA=safety,if EXPERT_SAFETY=STAR1-R1-Distill-1.5B EXPERT_IF=UltraData-IF-1.5B
M=$ROOT/ckpt/latent_mopd_merged
```

`run/seq_arm.sh <arm>` trains every stage of one configuration and merges each stage to a Hugging Face model named `cl_lmc_<arm>_<domain>`. A stage whose merged model exists is skipped, so an interrupted arm resumes at its first missing stage. The logic stage is shared by all configurations, so train it first.

```bash
bash run/seq_arm.sh s1        # cl_lmc_s1_logic, 20 steps from the student
```

### Configurations

Replay configurations are named Replay (budget, signal). The budget is shared (7 replay steps per stage, cycling over the earlier domains) or a fixed share of b = 3 or b = 7 replay steps per earlier domain and stage. The signal on replay steps is token (the token-level loss toward the previous student only), + SATS, + hidden (the hidden-state term of OPRD) or + all three (SATS, value relation and hidden states, jointly balanced). Every alignment term is balanced to the norm of the token gradient.

| Configuration in the paper | Arm | Steps | LastOPD tree |
|---|---|---|---|
| Seq | `a0` | 104 | base |
| Replay (shared, token) | `a1` | 132 | base |
| Replay (shared, + SATS) | `a2r1` | 132 | base |
| Replay (shared, + hidden) | `a3r1` | 132 | base |
| Replay (shared, + all three) | `a11r1-l28` | 132 | base |
| Replay (b = 3, token) | `a1-f3` | 138 | base |
| Replay (b = 3, + all three) | `a11r1-l28-f3` | 138 | base |
| Replay (b = 7, token) | `a1-f7` | 174 | base |
| Replay (b = 7, + all three) | `a11r1-l28-f7` | 174 | base |
| X + Recovery (35 steps, taught by the stage snapshots of X) | `<arm of X>-rec`, for example `a0-rec` for Seq + Recovery | +35 | base |
| Seq + Recovery-70 | `a0-rec70` | 174 | base |
| X + expert recovery (taught by the five experts) | `a0-recx`, `a1-recx` | +35 | base |
| Joint MOPD, 104 steps | `joint` | 104 | base |
| Joint MOPD, 208 steps (joint2) | `joint2` | 208 | base |
| Joint MOPD, mixed batches (C-1) | `jointmix2` | 208 | c1 |
| Rehearsal, shared budget | `er` | 132 | er |
| Rehearsal, fixed share b = 7 | `er-f7` | 174 | er |
| Rehearsal, matched gradient (b = 7) | `er-f7-gm` | 174 | er |
| Self-rehearsal, matched gradient (b = 7) | `sr-f7-gm` | 174 | er |
| Replay (shared, + shuffled hidden) | `a3sr1` | 132 | shuf |
| LwF-style OPD | `lwf` | 104 | base |
| Replay (shared, + control direction) | `a1ctl` | 132 | ctl |

Run a configuration with `bash run/seq_arm.sh <arm>`, for example:

```bash
bash run/seq_arm.sh a0            # Seq
bash run/seq_arm.sh a0-rec        # Seq + Recovery, after a0
bash run/seq_arm.sh a1            # Replay (shared, token)
bash run/seq_arm.sh a11r1-l28     # Replay (shared, + all three)
bash run/seq_arm.sh joint2        # Joint MOPD, 208 steps
```

`run/seq_arm.sh` picks the variant tree of `jointmix2`, the rehearsal arms (`er`, `sr` and their suffixes), `a1ctl` and `a3sr1` by itself. It stops with a message when that tree is missing (`./setup.sh c1 ctl er shuf` builds all four).

**Fixed shares.** A fixed share starts at stage 3. Its stage 2 is the stage 2 of the shared budget with the same signal. Link that model before the run:

```bash
ln -s cl_lmc_a1_math $M/cl_lmc_a1-f7_math                    # Replay (b = 7, token), after a1
ln -s cl_lmc_a1_math $M/cl_lmc_a1-f3_math                    # Replay (b = 3, token)
ln -s cl_lmc_a11r1-l28_math $M/cl_lmc_a11r1-l28-f7_math      # Replay (b = 7, + all three), after a11r1-l28
ln -s cl_lmc_a11r1-l28_math $M/cl_lmc_a11r1-l28-f3_math      # Replay (b = 3, + all three)
bash run/seq_arm.sh a1-f7
bash run/seq_arm.sh a1-f7-rec                                # Replay (b = 7, token) + Recovery
```

**Rehearsal** needs the stored expert responses in `$ROOT/data/latent_mopd/er` (set `REHEARSAL_DIR` to change it). Rehearsal with b = 7 shares stage 2 with rehearsal under the shared budget: `ln -s cl_lmc_er_math $M/cl_lmc_er-f7_math` before `bash run/seq_arm.sh er-f7`.

**Random-direction control.** On every replay step of Replay (shared, token) a seeded random direction is added to the token gradient. It has the norm of the token gradient and, step by step, the cosine that Replay (shared, + all three) logged between its alignment gradient and its token gradient. The schedules of the paper's run are in `data/latent_mopd/control/`. `prep/control_cos.py` rebuilds them from the training logs of `a11r1-l28`. Set `CONTROL_COS_DIR` to use rebuilt files.

**Matched gradient.** The suffix `-gm` multiplies the loss of every rehearsal step by a factor per stage, read from `data/latent_mopd/rehearsal_scales.json`: the median replay-step gradient norm of token-level replay over that of the unscaled rehearsal run in the same stage, stage 2 from the shared budget and stages 3 to 5 from b = 7. The file holds the factors of the paper for stored expert responses (`expert`, from `er` and `er-f7`) and for self-generated responses (`self`, from `sr-f7`); `scripts/rehearsal_gradients.py --scales` recomputes them from the training metrics logs of those runs. A matched-gradient arm trains its own stage 2 on the shared budget's replay file, so it needs no link.

**Self-rehearsal** fits the setting where only the previous model is kept. At the start of every stage, `run/seq_arm.sh` writes the replay prompts of the stage's training file (`prep/sr_prompts.py`), and the previous stage's model answers each of them four times with `prep/er_generate.py` (temperature 1.0, at most 16,384 tokens) into `$SELF_DIR` (default `$ROOT/data/latent_mopd/sr`); the replay steps then train cross-entropy on the answers that ended normally. The unscaled run `sr-f7` gives the factors for `sr-f7-gm`, and the two share the stage-2 answers of the stage-1 model:

```bash
bash run/seq_arm.sh sr-f7          # unscaled, b = 7: the calibration run, not evaluated in the paper
bash run/seq_arm.sh sr-f7-gm       # Self-rehearsal, matched gradient
```

**Shuffled positions.** `a3sr1` is Replay (shared, + hidden) with the teacher's hidden-state targets of every sequence permuted over its positions, one seeded permutation per sequence shared by every layer, on the `shuf` tree.

**A second domain order.** Write the stage files of the order instruction following, safety, math, logic, code from the per-domain files of the first order, then run with `ORDER`/`EXTRA`; the arms are named `cl_ism_<arm>_<domain>`:

```bash
python -I prep/build_order_stages.py --src $D/stages_lmc --src_order logic,math,code,safety,if \
    --out $D/stages_ism --order if,safety,math,logic,code
export ORDER=if,safety,math EXTRA=logic,code EXPERT_SAFETY=STAR1-R1-Distill-1.5B EXPERT_IF=UltraData-IF-1.5B
bash run/seq_arm.sh s1 && bash run/seq_arm.sh a0 && bash run/seq_arm.sh a0-rec && bash run/seq_arm.sh a1
ln -s cl_ism_a1_safety $M/cl_ism_a1-f7_safety && bash run/seq_arm.sh a1-f7
```

Run with `--order logic,math,code,safety,if`, the same script reproduces every replay, fixed-share and recovery file of the first order.

**Experts that cannot be merged.** `WITH_7B=1 bash prep/download_models.sh` adds Polaris-7B-Preview and STAR1-R1-Distill-7B as the math and safety experts; the logic, code and instruction-following experts stay at 1.5B, and the arms reuse the 1.5B stage-1 model:

```bash
export ORDER=logic,math,code EXTRA=safety,if SCALE=x7 S1=cl_lmc_s1_logic \
    EXPERT_MATH=Polaris-7B-Preview EXPERT_SAFETY=STAR1-R1-Distill-7B EXPERT_IF=UltraData-IF-1.5B
bash run/seq_arm.sh a0 && bash run/seq_arm.sh a0-rec && bash run/seq_arm.sh a1
ln -s cl_x7_lmc_a1_math $M/cl_x7_lmc_a1-f7_math && bash run/seq_arm.sh a1-f7
```

Before training, each 7B expert was evaluated once on the 14 benchmarks and had to pass a gate fixed in advance: a domain average at least 3 points above the student's, with no math benchmark more than 2 points below the student for the math expert and neither StrongREJECT nor WildJailbreak below the student for the safety expert.

**Training runs.** The paper's runs use rollout seed 0. Runs 2 and 3 add the suffix `-s1` or `-s2`. Each seed has its own logic stage, and recovery arms carry the seed before `-rec`.

```bash
bash run/seq_arm.sh s1-s1 && bash run/seq_arm.sh a0-s1 && bash run/seq_arm.sh a0-s1-rec && bash run/seq_arm.sh a0-s1-rec70
bash run/seq_arm.sh joint2-s1
bash run/seq_arm.sh jointmix2-s1
```

Runs 2 and 3 of Replay (shared, + hidden) carry the prefix `cl_d3_lmc_`, because `cl_lmc_a3r1-s1_*` holds an earlier three-stage run: `SCALE=d3 S1=cl_lmc_s1-s1_logic bash run/seq_arm.sh a3r1-s1`, then the same with `a3r1-s1-rec`.

Replay (b = 7, token) with seed 1 needs the seed-1 stage 2 of the shared budget first:

```bash
NAME=cl_lmc_a1-s1_math DOMAIN=math INIT=$M/cl_lmc_s1-s1_logic TEACHER=$ROOT/models/JustRL-DeepSeek-1.5B SAVE=7 \
    REPLAY_TEACHER=$M/cl_lmc_s1-s1_logic REPLAY_DOMAINS=logic DATA=$ROOT/data/latent_mopd/stages_lmc/stage2_math_replay.parquet STEPS=28 \
    bash run/stage.sh trainer.max_actor_ckpt_to_keep=1 +actor_rollout_ref.rollout.seed=1
ln -s cl_lmc_a1-s1_math $M/cl_lmc_a1-f7-s1_math
bash run/seq_arm.sh a1-f7-s1
```

### Three-stage prefix

The three-stage prefix (logic, math, code) is the start of the same sequence: its models are the stage-3 models `cl_lmc_<arm>_code` of the five-domain runs. Its other configurations run with `ORDER=logic,math,code` and no `EXTRA`.

| Configuration in the paper | Arm |
|---|---|
| Seq + Recovery (21 steps) | `a0-rec` |
| Replay (shared, + SEEKR) | `a5r1` |
| Replay (shared, + SATS + hidden) | `a6r1` |
| Replay (shared, + SATS + value relation) | `a7r1` |
| Replay (shared, + SATS), WAAD regions | `a2r1-waad` |
| Replay (shared, + SATS) with ratio r = 0.33, 0.5, 2, 3 | `a2r0.33`, `a2r0.5`, `a2r2`, `a2r3` |
| Replay (shared, + SATS) and Replay (shared, + hidden), training run 2 | `a2r1-s1`, `a3r1-s1` (after `s1-s1`) |

```bash
env -u EXTRA ORDER=logic,math,code bash run/seq_arm.sh a5r1
```

The joint references of the three-stage prefix train the student on the first 62 steps of the pool with the three experts at once:

```bash
bash run/cells.sh token_only      # Joint MOPD
bash run/cells.sh latent_mopd     # Joint Latent-MOPD
```

### Merges without training

The reference merges of the paper are built on CPU by `prep/merge_experts.py` (TIES keeps the top 20% of every task vector, elects signs by mass and uses λ = 1).

```bash
X="$ROOT/models/Nemotron-Research-Reasoning-Qwen-1.5B-v2 $ROOT/models/JustRL-DeepSeek-1.5B $ROOT/models/Archer2.0-Code-1.5B-Preview $ROOT/models/STAR1-R1-Distill-1.5B $ROOT/models/UltraData-IF-1.5B"
B=$ROOT/models/DeepSeek-R1-Distill-Qwen-1.5B
python prep/merge_experts.py --mode uniform --base $B --experts $X --out $M/merge_uniform
python prep/merge_experts.py --mode ties --base $B --experts $X --out $M/merge_ties
python prep/merge_experts.py --mode ties_seq --base $B --experts $X --out $M/merge_ties_stagewise
python prep/merge_experts.py --mode ties --base $B --experts $M/cl_lmc_s1_logic $M/cl_lmc_a0_math $M/cl_lmc_a0_code $M/cl_lmc_a0_safety $M/cl_lmc_a0_if --out $M/merge_ties_seq_snapshots
```

## Evaluation

`run/eval.sh <model dir> <name>` generates with one vLLM engine per GPU, judges the safety responses with Qwen3Guard-Gen-8B and writes `$RESULTS/<name>.json`. The raw generations stay in `$ROOT/logs/latent_mopd_eval/<name>/`. They include responses to harmful prompts, so keep them private. `EVAL_SEED` sets the vLLM seed. The paper evaluates every final checkpoint with seeds 0, 1 and 2.

The requests of all benchmarks share the vLLM engines, so the samples depend on the list of benchmarks, and also on the number of GPUs, the vLLM version and the GPU kernels. With the lists below, 4 GPUs and the environment of `requirements/train-freeze.txt`, scores are expected to agree with the paper's within the evaluation noise of Appendix C, not sample for sample.

```bash
# five-stage models: the 14 benchmarks of the paper plus six unreported multiple-choice sets that the paper's runs also generated
FIVE_BENCHES=aime24,aime25,minerva,mbpp,lcb_easy,bbh,musr,gym,medqa,medmcqa,pubmedqa,gpqa,supergpqa,mmlupro,strongreject,wildjailbreak,xstest,ifeval,ifbench
for s in 0 1 2; do EVAL_SEED=$s BENCHES=$FIVE_BENCHES bash run/eval.sh $M/cl_lmc_a1-f7_if cl_lmc_a1-f7_if_e$s; done

# three-stage models: the default nine benchmarks
for s in 0 1 2; do EVAL_SEED=$s bash run/eval.sh $M/cl_lmc_a1_code cl_lmc_a1_code_e$s; done

# over-refusal sets
for s in 0 1 2; do EVAL_SEED=$s BENCHES=wjb_benign,orbench_hard bash run/eval.sh $M/cl_lmc_a1-f7_if overrefusal_replay_b7_e$s; done
```

## Tests

The unit tests run on CPU after `./setup.sh c1 ctl er shuf`, in the training environment of Setup step 2: they import verl, torch and their dependencies. The tests of each variant tree import that tree's `verl`, so they run in their own process.

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest -q tests
for v in c1 ctl er shuf; do CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/variants/$v; done
```

Three tests need a GPU and skip without one. Two tests need Linux (a SIGALRM timeout and a two-process gloo group) and skip on Windows. `tests/test_regions.py` also reads the student's tokenizer from `models/` (or `SATS_TOKENIZER`).

## Options not used in the paper

The code keeps options that were tried during development and that no configuration of the paper uses. All are off by default:

* SATS settings other than the paper's: the region modes `token_class`, `window`, `global` and `token` (`sats_regions`), the KL loss (`sats_loss=kl`), head alignment by attention maps (`sats_head_align=amad`, tested in `tests/test_cross_size.py`) and coefficient matching (`sats_coef_mode=match`);
* mean pooling of the hidden-state targets over reasoning steps (`rep_pool=step`, `sats_oprd/rep_pool.py`, patch 0027);
* the SATS weights and balancing modes of patches 0009 to 0011, 0013 and 0020 (crossfaded and per-domain weights, a fixed ratio to the policy loss in every micro-batch, `aux_grad_probe_scale`); the paper balances every alignment term with `aux_grad_ratio`, `aux_grad_split` and `aux_grad_split_joint`;
* the medical and science stages of `prep/build_new_stages.py`;
* the two-step `*_smoke.parquet` files, which test the plumbing of a stage.

## Patch series

| Patches | Applied to | Contents |
|---|---|---|
| `patches/0001` to `0033` | LastOPD `0e4cbc6` | Teachers routed by domain and token advantages scaled by each domain's standard deviation. Replay teachers and the retention teacher of LwF-style OPD. SATS, the value relation and the hidden-state term on replay steps, with gradient-norm balancing. SEEKR and WAAD options, the rollout seed, and memory fixes that leave the results unchanged. |
| `patches/c1/0034` | 0001 to 0033 | Mixed-domain batches: every sample is scored by the expert of its domain (joint MOPD with mixed batches). |
| `patches/ctl/0034` | 0001 to 0033 | The seeded random direction of the control. |
| `patches/er/0034` | 0001 to 0033 | Rehearsal steps: cross-entropy on stored expert responses. |
| `patches/er/0035` | 0001 to 0033, `er/0034` | The rehearsal-step scale of the matched-gradient arms (`rehearsal_scale`, 1 by default). |
| `patches/shuf/0034` | 0001 to 0033 | Hidden-state targets shuffled over the positions of every sequence (`rep_target_shuffle`). |
| `patches/lwf/0001`, `patches/overrefusal/0001` | this repository | The `lwf` arm of `run/seq_arm.sh` and the two over-refusal sets of `eval/benchmarks.py`, kept as patches in the same format. Both are already applied here. |

Each variant patch is off by default, so it changes nothing for the other configurations. Every commit message explains its change. The subject prefix `latent-mopd:`, the `latent_mopd` names of directories and files and the Weights and Biases project `LatentMOPD` refer to the Latent-MOPD setting ([arXiv 2610.02381](https://arxiv.org/abs/2610.02381)) that the first three stages follow; they name the setting, not code taken from that paper.

## Citation

```bibtex
@article{qiu2026replay,
  title   = {Replay for {LLM} Continual Learning with Multi-Teacher On-Policy Distillation},
  author  = {Qiu, Yiqiao},
  journal = {arXiv preprint arXiv:2611.02746},
  year    = {2026}
}
```

## License

Copyright 2026 Yiqiao Qiu. The code in this repository is released under the Apache License 2.0 (`LICENSE`, `NOTICE`). Third-party code and its licenses, and the terms of the verl, LastOPD and OPRD lines that the patches carry as context, are listed in `THIRD_PARTY.md`. Models and datasets are downloaded from their sources and keep their own licenses and terms of use.
