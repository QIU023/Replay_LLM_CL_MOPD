# Third-party code and licenses

This file lists the third-party code that this repository patches, copies or calls, with the license each one states. It is a record of what was checked, not legal advice.

## Patched, not redistributed

`setup.sh` downloads these projects. `patches/` holds only the changes, as `git am` patches against the commit below.

| Project | Version | License |
|---|---|---|
| [LastOPD](https://github.com/Muyiiiii/LastOPD) | commit `0e4cbc6e925825bb0f9430f0187d4726786829cd` | Its README states: "The verl code base is Apache-2.0 (`verl/LICENSE`) and the LastOPD additions are released under the same license. The upstream OPRD repository does not declare a license for its own modifications; please refer to the OPRD authors for the terms covering that part of the code." |
| [OPRD](https://github.com/ShenzhiYang2000/OPRD), branch `OPRD-Bridge` | commit `93816fdacaf1038ce282bcd6336ab8bbf1559364` (the first code commit of LastOPD imports it unmodified, see `UPSTREAM.md` in LastOPD) | No top-level license file. It contains verl under Apache-2.0 (`verl/LICENSE`, `verl/Notice.txt`) and LlamaFactory under Apache-2.0 (`LlamaFactory/LICENSE`). OPRD's own modifications carry no declared license. |
| [verl](https://github.com/volcengine/verl) | 0.7.0.dev0, as contained in OPRD-Bridge | Apache-2.0. `verl/Notice.txt`: "Copyright 2023-2024 Bytedance Ltd. and/or its affiliates". |

Every file that `patches/0001` to `0033` and the variant patches (`c1`, `ctl`, `er`, `shuf`) change lies under `verl/` of LastOPD. `patches/lwf/0001` and `patches/overrefusal/0001` record changes of this repository's own `run/seq_arm.sh` and `eval/benchmarks.py` and are already applied here. The patched files keep their license headers. The license files and notices stay in the LastOPD checkout that `setup.sh` creates (`LastOPD/verl/LICENSE`, `LastOPD/verl/Notice.txt`, `LastOPD/LlamaFactory/LICENSE`).

The lines a patch adds are this project's code, under the license of this repository. A patch also carries context lines and removed lines of the file it changes, as every diff does. Those lines come from verl (Apache-2.0), from the LastOPD additions (Apache-2.0) or from OPRD's own modifications. OPRD declares no license for its modifications, so the terms for those lines are the OPRD authors'; this repository grants no license to them.

## Copied into this repository

| Path | Source | License |
|---|---|---|
| `eval/lcb/compute_code_generation_metrics.py`, `eval/lcb/pass_k_utils.py`, `eval/lcb/testing_util.py` | [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench) at commit `28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24` (`lcb_runner/evaluation/`), imports made package-relative (`eval/lcb/SOURCE`) | MIT, "Copyright (c) 2024 LiveCodeBench". The license text is kept in `eval/lcb/LICENSE`. |

Some prompt and instruction strings are taken from public evaluation code and model cards so that the evaluation follows them:

| Where | Text | Source |
|---|---|---|
| `eval/benchmarks.py` (`MUSR_SYSTEM`, `MUSR_ANSWER`, `MUSR_HINTS`) | MuSR chain-of-thought prompts | `eval/eval.py` of [MuSR](https://github.com/Zayne-sprague/MuSR) (MIT) |
| `eval/benchmarks.py` (`LCB_WITH_STARTER`, `LCB_WITHOUT_STARTER`) | LiveCodeBench generic prompt | LiveCodeBench (MIT) |
| `eval/benchmarks.py` (`MBPP_PLUS_INSTRUCT`) | `mbpp_plus_instruct` user turn | [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) (MIT) |
| `prep/build_pool.py` (`CODE_TEMPLATE`) | Reasoning prompt for code | Model card of NVIDIA OpenCodeReasoning-Nemotron |

## Called at run time, not redistributed

| Package | Version used | License (package metadata) |
|---|---|---|
| vLLM | 0.11.0 | Apache-2.0 |
| PyTorch | 2.8.0 | BSD-3-Clause |
| transformers | 4.57.3 | Apache-2.0 |
| Ray | 2.58.0 | Apache-2.0 |
| flash-attn | 2.8.1 | BSD |
| EvalPlus | 0.3.1 | Apache-2.0 |
| reasoning-gym | 0.1.19 | Apache-2.0 |
| datasets | 5.0.1 | Apache-2.0 |
| IFBench (`allenai/IFBench`) | commit `1c40f0c10d9b5c5c2f10a175a28007ebb64f7f4d` | Apache-2.0 |

`requirements/train-freeze.txt` and `requirements/if-freeze.txt` list every package of the two environments.

## Models and datasets

Models and datasets are downloaded from Hugging Face or GitHub by the scripts in `prep/` and are not part of this repository. Each one has its own license or terms of use, and some are gated (for example UltraData-SFT-2605). Check the model and dataset cards before use. The pinned revisions are in `prep/download_models.sh`, `prep/new_domain_evals.py`, `prep/build_new_stages.py`, `prep/if_evals.py`, `prep/code_eval.py`, `prep/build_overrefusal_evals.py` and the README. `prep/download_models.sh` also pins the two 7B experts of the testbed whose experts cannot be merged (Polaris-7B-Preview, STAR1-R1-Distill-7B), downloaded only with `WITH_7B=1`.

## Files produced by this project

`data/latent_mopd/SHA256SUMS` holds the checksums of the derived data. `data/latent_mopd/control/*.json` hold the cosine schedules logged by one training run, `data/latent_mopd/waad/head_ranking.json` holds a ranking of attention heads by locality, and `data/latent_mopd/rehearsal_scales.json` holds the rehearsal-step scales computed from the gradient norms logged by training runs. They carry the license of this repository. `data/latent_mopd/eval/gym_eval.jsonl` holds the GYM evaluation set, 950 items with their answers, generated by Reasoning Gym 0.1.19 with seed 4242. The terms of Reasoning Gym (Apache-2.0) and of the data it bundles, some of which carry their own licenses, apply to this file.
