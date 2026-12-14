#!/bin/bash
# One continual arm, or the shared stage-1 model (ARM s1), on the domain order ORDER (default logic,math,code, the paper's first three
# stages; the five-domain sequence adds EXTRA=safety,if with EXPERT_SAFETY and EXPERT_IF set).
# ARM:
#   s1           stage 1 alone, from the student
#   a0           Seq: every later stage trains on the new domain only
#   a1           Replay (token): replay steps routed to the previous stage's model
#   a2r<r>       a1 + SATS, balanced to the token gradient at ratio r
#   a3r<r>       a1 + the hidden-state term of OPRD
#   a5r<r>       a1 + SEEKR (heads selected by prep/seekr_heads.py after every stage)
#   a6r<r>       a1 + SATS + hidden, each balanced to the token gradient on its own
#   a7r<r>       a1 + SATS + value relation, each balanced to the token gradient on its own
#   a11r<r>      a1 + all three terms (SATS, value relation, hidden), jointly balanced; used with -l28
#   er           rehearsal: a1 with every replay step trained by cross-entropy on stored expert responses (prep/er_generate.py)
#   sr           self-rehearsal: er with the responses written at the start of every stage by the previous stage's model for that
#                stage's replay prompts (prep/sr_prompts.py, prep/er_generate.py)
#   a3sr<r>      a3r<r> with the teacher's hidden-state targets of every sequence shuffled over its positions
#   lwf          LwF-style OPD: no replay; the previous stage's model scores the new-domain responses as a second teacher
#   a1ctl        a1 with a seeded random direction of given cosine in place of the alignment gradient (data/latent_mopd/control)
#   joint<n>     joint MOPD from the student over every block of every domain, n passes (prep/build_extra_stages.py --joint)
#   jointmix<n>  joint<n> with every step mixing the domains (prep/build_joint_mixed.py)
#   <arm>-rec    a final recovery stage after <arm>: each domain routed to the model saved at the end of its own stage
#   <arm>-rec70  the same recovery over 14 blocks per domain (prep/build_recovery.py)
#   <arm>-recx   the same recovery with the original experts as teachers
# Suffixes: -f<n> replays n blocks of every earlier domain in each stage (fixed share b = n, prep/build_fixed_share.py) instead of
# the shared budget; -l28 takes SATS from all layers; -waad pools SATS over WAAD chunks; -s<n> sets the rollout (training) seed
# (s1-s<n> trains the stage-1 model with it and every other arm with -s<n> starts from that model; recovery arms carry it before
# -rec, joint arms after joint<n>); -gm scales every rehearsal step of er or sr so that its gradient norm matches token-level replay
# (data/latent_mopd/rehearsal_scales.json). er, sr, jointmix<n>, a1ctl and a3sr<r> run on their own LastOPD trees
# (./setup.sh er c1 ctl shuf).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ROOT=${ROOT:-$HERE}
PYTHON=${PYTHON:-python}
ARM=${1:?arm}
case "$ARM" in
  jointmix*) TREE=c1; KEY=mixed_domain_batches ;;
  er|er-*|sr|sr-*) TREE=er; KEY=rehearsal_scale ;;
  a1ctl*) TREE=ctl; KEY=aux_grad_control_cos ;;
  a3sr*) TREE=shuf; KEY=rep_target_shuffle; KEYFILE=verl/verl/workers/config/actor.py ;;
  *) TREE=; KEY= ;;
esac
if [ -n "$TREE" ]; then
    var=LASTOPD_${TREE^^}
    export LASTOPD=${!var:-$HERE/LastOPD-$TREE}
    grep -q "$KEY" "$LASTOPD/${KEYFILE:-verl/verl/trainer/ppo/ray_trainer.py}" 2>/dev/null || { echo "$ARM needs the $TREE tree at $LASTOPD: run ./setup.sh $TREE"; exit 1; }
fi
ORDER=${ORDER:-logic,math,code}
IFS=, read -r D1 D2 D3 <<< "$ORDER"
if [ "$ORDER" = math,code,logic ]; then TAG=; else TAG=${D1:0:1}${D2:0:1}${D3:0:1}_; fi
P=cl_${SCALE:+${SCALE}_}$TAG
SEED=$(sed -n -E 's/.*-s([0-9]+)(-rec|-rec70|-recx)?$/\1/p' <<< "$ARM")
S1=${S1:-${P}s1${SEED:+-s$SEED}_$D1}
MODELS=${MODELS:-$ROOT/models}
STAGES=${STAGES:-$ROOT/data/latent_mopd/stages${TAG:+_${TAG%_}}}
MERGED=$ROOT/ckpt/latent_mopd_merged
SEEKR_DIR=$ROOT/ckpt/latent_mopd_seekr
WAAD_HEADS=${WAAD_HEADS:-$HERE/data/latent_mopd/waad/head_ranking.json}
REHEARSAL_DIR=${REHEARSAL_DIR:-$ROOT/data/latent_mopd/er}
SELF_DIR=${SELF_DIR:-$ROOT/data/latent_mopd/sr}
SCALES=${SCALES:-$HERE/data/latent_mopd/rehearsal_scales.json}
STUDENT_MODEL=${STUDENT_MODEL:-DeepSeek-R1-Distill-Qwen-1.5B}
SAVE_EVERY=${SAVE_EVERY:-7}
declare -A EXPERT=([math]=${EXPERT_MATH:-JustRL-DeepSeek-1.5B} [code]=${EXPERT_CODE:-Archer2.0-Code-1.5B-Preview} [logic]=${EXPERT_LOGIC:-Nemotron-Research-Reasoning-Qwen-1.5B-v2}
    [safety]=${EXPERT_SAFETY:-} [if]=${EXPERT_IF:-})
EXTRA=${EXTRA:-}
blocks() { "$PYTHON" -c "import pandas as pd, sys; print(len(pd.read_parquet(sys.argv[1])) // 32)" "$1"; }

if [[ "$ARM" == *-rec || "$ARM" == *-rec70 || "$ARM" == *-recx || "$ARM" =~ ^joint(mix)?[0-9]?(-s[0-9]+)?$ ]]; then
    DOMS=("$D1" "$D2" "$D3" ${EXTRA//,/ })
    LAST=${DOMS[-1]}
    MIXED=
    if [[ "$ARM" == joint* ]]; then
        [[ "$ARM" != jointmix* ]] || MIXED=1
        NAME=${P}${ARM}_$LAST
        DATA=$STAGES/${ARM%-s*}_$(IFS=_; echo "${DOMS[*]}").parquet
        START=$MODELS/$STUDENT_MODEL
    else
        SRC=${ARM%-rec*}
        NAME=${P}$ARM
        REC=recovery
        [[ "$ARM" != *-rec70 ]] || REC=recovery70
        DATA=$STAGES/$REC.parquet
        if [ -n "$EXTRA" ]; then NAME=${P}${ARM}_$LAST; DATA=$STAGES/${REC}_$(IFS=_; echo "${DOMS[*]}").parquet; fi
        START=$MERGED/${P}${SRC}_$LAST
    fi
    if ls "$MERGED/$NAME"/*.safetensors >/dev/null 2>&1; then echo "STAGE_DONE $NAME (kept)"; echo "ARM_DONE $NAME"; exit 0; fi
    TEACHERS=()
    if [[ "$ARM" == *-rec || "$ARM" == *-rec70 ]]; then
        FIRST=$MERGED/$S1
        for d in "${DOMS[@]:1}"; do TEACHERS+=("$MERGED/${P}${SRC}_$d"); done
    else
        FIRST=$MODELS/${EXPERT[$D1]}
        for d in "${DOMS[@]:1}"; do TEACHERS+=("$MODELS/${EXPERT[$d]}"); done
    fi
    for m in "$START" "$FIRST" "${TEACHERS[@]}"; do ls "$m"/*.safetensors >/dev/null; done
    env NAME=$NAME DOMAIN=$D1 INIT=$START TEACHER=$FIRST \
        REPLAY_TEACHER=$(IFS=,; echo "${TEACHERS[*]}") REPLAY_DOMAINS=$(IFS=,; echo "${DOMS[*]:1}") \
        DATA=$DATA STEPS=$(blocks "$DATA") SAVE=$SAVE_EVERY bash "$HERE/run/stage.sh" trainer.max_actor_ckpt_to_keep=1 ${SEED:+"+actor_rollout_ref.rollout.seed=$SEED"} \
        ${MIXED:+"+reward_model.model.mixed_domain_batches=True"}
    rm -rf "$ROOT/ckpt/latent_mopd/$NAME"
    echo "ARM_DONE $NAME"
    exit 0
fi

AUX=
AUX_RATIO=
REPLAY_SUFFIX=
GM=
SELF=
ARM_ARGS=()
BASE=$ARM
while :; do
  case "$BASE" in
    *-s[0-9]|*-s[0-9][0-9]) ARM_ARGS+=(+actor_rollout_ref.rollout.seed=${BASE##*-s}); BASE=${BASE%-s*} ;;
    *-waad) ARM_ARGS+=(+actor_rollout_ref.actor.sats_regions=waad +actor_rollout_ref.actor.sats_waad_heads=$WAAD_HEADS); BASE=${BASE%-waad} ;;
    *-l28) ARM_ARGS+=(+actor_rollout_ref.actor.sats_layers=all ++actor_rollout_ref.actor.teacher_targets_local=True); BASE=${BASE%-l28} ;;
    *-f[0-9]|*-f[0-9][0-9]) REPLAY_SUFFIX=_replay_f${BASE##*-f}; BASE=${BASE%-f*} ;;
    *-gm) GM=1; BASE=${BASE%-gm} ;;
    *) break ;;
  esac
done
case "$BASE" in
  s1|a0) KIND=plain ;;
  a1) KIND=replay ;;
  er) KIND=replay
      ls "$REHEARSAL_DIR"/stage[1-4]_*_expert.jsonl >/dev/null 2>&1 || { echo "er needs the stored expert responses of prep/er_generate.py in $REHEARSAL_DIR"; exit 1; }
      ARM_ARGS+=("+reward_model.model.rehearsal_files=[$(ls "$REHEARSAL_DIR"/stage[1-4]_*_expert.jsonl | paste -sd,)]") ;;
  sr) KIND=replay; SELF=1 ;;
  lwf) KIND=retain ;;
  a1ctl) KIND=replay; AUX=control; AUX_RATIO=1 ;;
  a2r*) KIND=replay; AUX=sats; AUX_RATIO=${BASE#a2r} ;;
  a3r*) KIND=replay; AUX=oprd; AUX_RATIO=${BASE#a3r} ;;
  a3sr*) KIND=replay; AUX=oprd_shuf; AUX_RATIO=${BASE#a3sr} ;;
  a5r*) KIND=replay; AUX=seekr; AUX_RATIO=${BASE#a5r} ;;
  a6r*) KIND=replay; AUX=sats_oprd; AUX_RATIO=${BASE#a6r} ;;
  a7r*) KIND=replay; AUX=sats_vrel; AUX_RATIO=${BASE#a7r} ;;
  a11r*) KIND=replay; AUX=sats_vrel_oprd_joint; AUX_RATIO=${BASE#a11r} ;;
  *) echo "unknown arm $ARM"; exit 1 ;;
esac

run_stage() {
    local domain=$1 teacher=$2 prev=$3 file=$4 old=$5
    local name=${P}${ARM}_$domain
    if ls "$MERGED/$name"/*.safetensors >/dev/null 2>&1; then echo "STAGE_DONE $name (kept)"; return; fi
    local data=$STAGES/$file.parquet
    local env=(NAME=$name DOMAIN=$domain INIT=$prev TEACHER=$teacher SAVE=$SAVE_EVERY)
    case "$KIND" in
      replay) data=$STAGES/${file}${REPLAY_SUFFIX:-_replay}.parquet; env+=(REPLAY_TEACHER=$prev REPLAY_DOMAINS=$old) ;;
      retain) env+=(RETAIN=$prev) ;;
    esac
    # a scaled or self-generated rehearsal arm trains its own stage 2 on the shared budget's replay file
    if [ ! -f "$data" ] && [ "${file%%_*}" = stage2 ] && { [ -n "$GM" ] || [ -n "$SELF" ]; }; then data=$STAGES/${file}_replay.parquet; fi
    [ -f "$data" ] || { echo "missing $data (a fixed-share arm shares stage 2 with its shared-budget arm: link $MERGED/$name to that model, see README)"; exit 1; }
    env+=(DATA=$data STEPS=$(blocks "$data"))
    [ -z "$AUX" ] || env+=(AUX=$AUX AUX_RATIO=$AUX_RATIO)
    [ "$AUX" != seekr ] || env+=(SEEKR_HEADS=$SEEKR_FILE)
    local extra=()
    if [ -n "$SELF" ]; then
        local sr=$SELF_DIR/$(basename "$prev")__$(basename "$data" .parquet)
        wait_gpus
        "$PYTHON" "$HERE/prep/sr_prompts.py" --stage_file "$data" --domain "$domain" --out "$sr/replay_prompts.parquet"
        "$PYTHON" "$HERE/prep/er_generate.py" --stages "$sr" --plan "replay_prompts:$prev" --tokenizer "$MODELS/$STUDENT_MODEL" --out "$sr"
        extra+=("+reward_model.model.rehearsal_files=[$sr/replay_prompts_expert.jsonl]")
    fi
    [ -z "$GM" ] || extra+=("+reward_model.model.rehearsal_scale=$(rehearsal_scale "$domain")")
    env "${env[@]}" bash "$HERE/run/stage.sh" trainer.max_actor_ckpt_to_keep=1 "${ARM_ARGS[@]}" "${extra[@]}"
    rm -rf "$ROOT/ckpt/latent_mopd/$name"
}

rehearsal_scale() {  # domain: the stage's rehearsal-step scale for expert (er) or self-generated (sr) responses
    local kind=expert
    [ -z "$SELF" ] || kind=self
    "$PYTHON" -c 'import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]][sys.argv[3]])' "$SCALES" "$kind" "$1"
}

wait_gpus() {  # until the previous stage's workers have released the GPUs
    local i
    for i in $(seq 120); do
        [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s+=$1} END {print s+0}')" -lt 2000 ] && return 0
        sleep 5
    done
    return 1
}

seekr_heads() {
    local out=$1
    shift
    [ -s "$out" ] || "$PYTHON" "$HERE/prep/seekr_heads.py" --out "$out" "$@"
    SEEKR_FILE=$out
}

if [ "$BASE" = s1 ]; then
    run_stage "$D1" "$MODELS/${EXPERT[$D1]}" "$MODELS/$STUDENT_MODEL" "stage1_$D1" ""
    echo "ARM_DONE ${P}$ARM"
    exit 0
fi
ls "$MERGED/$S1"/*.safetensors >/dev/null
[ "$AUX" != seekr ] || seekr_heads "$SEEKR_DIR/${P}s1_heads.json" --start "$MODELS/$STUDENT_MODEL" --end "$MERGED/$S1" \
    --teacher "$MODELS/${EXPERT[$D1]}" --data "$STAGES/stage1_$D1.parquet" --domain "$D1"
run_stage "$D2" "$MODELS/${EXPERT[$D2]}" "$MERGED/$S1" "stage2_$D2" "$D1"
[ "$AUX" != seekr ] || seekr_heads "$SEEKR_DIR/${P}${ARM}_${D2}_heads.json" --start "$MERGED/$S1" --end "$MERGED/${P}${ARM}_$D2" \
    --teacher "$MODELS/${EXPERT[$D2]}" --data "$STAGES/stage2_$D2.parquet" --domain "$D2" --prev "$SEEKR_DIR/${P}s1_heads.json"
run_stage "$D3" "$MODELS/${EXPERT[$D3]}" "$MERGED/${P}${ARM}_$D2" "stage3_$D3" "$D1,$D2"
prev=$D3
old=$D1,$D2,$D3
k=4
for d in ${EXTRA//,/ }; do
    [ -n "${EXPERT[$d]:-}" ] || { echo "set EXPERT_${d^^} for stage $k"; exit 1; }
    run_stage "$d" "$MODELS/${EXPERT[$d]}" "$MERGED/${P}${ARM}_$prev" "stage${k}_$d" "$old"
    prev=$d
    old=$old,$d
    k=$((k + 1))
done
echo "ARM_DONE ${P}$ARM"
