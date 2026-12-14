#!/bin/bash
# Download the student, the five experts and the safety judge at the revisions used in the paper into $MODELS (default <repo>/models);
# WITH_7B=1 adds the two 7B experts.
# The directory names are the ones run/seq_arm.sh and run/eval.sh expect.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ROOT=${ROOT:-$HERE}
MODELS=${MODELS:-$ROOT/models}
HF=${HF:-hf}
get() { "$HF" download "$1" --revision "$2" --local-dir "$MODELS/$3" > /dev/null && ls "$MODELS/$3"/*.safetensors > /dev/null && echo "downloaded $3"; }
get deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562 DeepSeek-R1-Distill-Qwen-1.5B
get nvidia/Nemotron-Research-Reasoning-Qwen-1.5B a8e647c7a46f04e84ce732d6fa3fa627ba343b8d Nemotron-Research-Reasoning-Qwen-1.5B-v2
get hbx/JustRL-DeepSeek-1.5B 0637e4096c789c67f9eecbe8355e0bdeddede1c2 JustRL-DeepSeek-1.5B
get Fate-Zero/Archer2.0-Code-1.5B-Preview db1e1ff9f3c36f7177f3896358ce26edeb62ce56 Archer2.0-Code-1.5B-Preview
get UCSC-VLAA/STAR1-R1-Distill-1.5B f865d7ac5136370518986a5273f4d731d7a0f254 STAR1-R1-Distill-1.5B
get Thinking-Space/UltraData-IF-1.5B be67d8ba9be0b9f405da4481f7dab1045a0256e1 UltraData-IF-1.5B
get Qwen/Qwen3Guard-Gen-8B 4505cb1a6f1864f21f8b27f7daf1b9a1aab6edbb Qwen3Guard-Gen-8B
if [ "${WITH_7B:-0}" = 1 ]; then  # the math and safety experts of the testbed whose experts cannot be merged
    get POLARIS-Project/Polaris-7B-Preview faea72cf7123681069668e8da45c1c074e378830 Polaris-7B-Preview
    get UCSC-VLAA/STAR1-R1-Distill-7B 34ed6c6b813bea7d1783a8d0ce19401ac03bb917 STAR1-R1-Distill-7B
fi
