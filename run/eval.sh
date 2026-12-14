#!/bin/bash
# Evaluate a model (BENCHES, default the nine benchmarks of the three-stage prefix): merge an FSDP actor checkpoint to HF if needed, generate with vLLM, judge the safety responses, score.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ROOT=${ROOT:-$HERE}
SRC=${1:?model dir or FSDP actor checkpoint dir}
NAME=${2:?run name}
PYTHON=${PYTHON:-python}
LASTOPD=$(cd "${LASTOPD:-$HERE/LastOPD}" && pwd)
DATA_DIR=${DATA_DIR:-$ROOT/data/latent_mopd/eval}
MATH_DIR=${MATH_DIR:-$LASTOPD/scripts/val/data}
RESULTS=${RESULTS:-$ROOT/results/latent_mopd_eval}
OUT=$ROOT/logs/latent_mopd_eval/$NAME
if ls "$SRC"/*.safetensors >/dev/null 2>&1; then
    MODEL=$SRC
else
    MODEL=$ROOT/ckpt/latent_mopd_merged/$NAME
    ls "$MODEL"/*.safetensors >/dev/null 2>&1 || (cd "$LASTOPD/verl" && "$PYTHON" -m verl.model_merger merge --backend fsdp --local_dir "$SRC" --target_dir "$MODEL")
fi
cd "$HERE/eval"
"$PYTHON" generate.py --model "$MODEL" --out "$OUT" --seed "${EVAL_SEED:-0}" --gpus "${GPUS:-0,1,2,3}" --math_dir "$MATH_DIR" --data_dir "$DATA_DIR" \
    --limit "${LIMIT:-0}" --max_tokens_cap "${MAX_TOKENS_CAP:-0}" ${BENCHES:+--benches "$BENCHES"}
"$PYTHON" judge.py --gen_dir "$OUT" --model "${JUDGE_MODEL:-$ROOT/models/Qwen3Guard-Gen-8B}" --data_dir "$DATA_DIR" --gpus "${GPUS:-0,1,2,3}"
"$PYTHON" score.py --gen_dir "$OUT" --math_dir "$MATH_DIR" --data_dir "$DATA_DIR" --lastopd_root "$LASTOPD"
mkdir -p "$RESULTS"
cp "$OUT/scores.json" "$RESULTS/$NAME.json"
echo "EVAL_DONE $NAME"
