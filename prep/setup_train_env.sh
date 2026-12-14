#!/bin/bash
# Build the training and evaluation venv: vLLM 0.11.0 (torch 2.8.0), transformers 4.57.3, flash-attn 2.8.1, the verl of the patched LastOPD tree and this repository's package.
# Run ./setup.sh first. Every install is held to the versions of the paper's environment: requirements/train-freeze.txt as constraints
# and requirements/train-overrides.txt as overrides. PIN=0 drops both, for example to try other versions.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
VENV=${VENV:-$HERE/.venv}
TRANSFORMERS_VERSION=${TRANSFORMERS_VERSION:-4.57.3}
VERL_DIR=${VERL_DIR:-$HERE/LastOPD/verl}
EXTRA_PIPS=${EXTRA_PIPS:-"reasoning-gym==0.1.19 evalplus==0.3.1"}
PINS=()
[ "${PIN:-1}" = 0 ] || PINS=(--constraint "$HERE/requirements/train-freeze.txt" --override "$HERE/requirements/train-overrides.txt")

uv venv --python 3.12 "$VENV"
PY="$VENV/bin/python"
pip_install() { uv pip install --python "$PY" ${PINS[@]+"${PINS[@]}"} "$@"; }

pip_install "vllm==0.11.0"
pip_install "transformers[hf_xet]==${TRANSFORMERS_VERSION}" accelerate datasets peft hf-transfer \
    "numpy<2.0.0" "scipy<1.16" "pyarrow>=19.0.0,<26" pandas "tensordict>=0.8.0,<=0.10.0,!=0.9.0" torchdata \
    "ray[default]==2.58.0" codetiming hydra-core pylatexenc dill pybind11 liger-kernel mathruler \
    math-verify latex2sympy2_extended pytest tensorboard wandb \
    "nvidia-ml-py>=12.560.30" "fastapi[standard]>=0.115.0" "optree>=0.13.0" "pydantic>=2.9" "grpcio>=1.62.1"

ABI=$("$PY" -c 'import torch; print("TRUE" if torch._C._GLIBCXX_USE_CXX11_ABI else "FALSE")')
FA_WHL="flash_attn-2.8.1+cu12torch2.8cxx11abi${ABI}-cp312-cp312-linux_x86_64.whl"
pip_install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.1/${FA_WHL}"
pip_install "flashinfer-python==0.3.1"

pip_install --no-deps -e "$VERL_DIR"
[ -z "$EXTRA_PIPS" ] || pip_install $EXTRA_PIPS
pip_install --no-deps -e "$HERE"

"$PY" - <<'EOF'
import importlib.metadata as m
import torch
for p in ["torch", "vllm", "transformers", "flash_attn", "flashinfer-python", "ray", "tensordict", "verl", "sats-oprd", "reasoning_gym", "evalplus"]:
    try:
        print(f"{p:18s} {m.version(p)}")
    except m.PackageNotFoundError:
        print(f"{p:18s} MISSING")
print("cuda", torch.version.cuda, "arch_list", torch.cuda.get_arch_list())
EOF
