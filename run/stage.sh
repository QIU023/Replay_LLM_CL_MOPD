#!/bin/bash
# One stage of sequential distillation: train from INIT on one domain's prompts with that domain's teacher, optionally routing replayed earlier domains to REPLAY_TEACHER (one model, or one per REPLAY_DOMAINS entry) or keeping RETAIN as a second teacher, then merge the final checkpoint to HF.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ROOT=${ROOT:-$HERE}
PYTHON=${PYTHON:-python}
LASTOPD=$(cd "${LASTOPD:-$HERE/LastOPD}" && pwd)
NAME=${NAME:?set NAME}
DOMAIN=${DOMAIN:?set DOMAIN}
INIT=${INIT:?set INIT (HF model dir)}
TEACHER=${TEACHER:?set TEACHER}
DATA=${DATA:?set DATA}
STEPS=${STEPS:?set STEPS}
RETAIN=${RETAIN:-}
RETAIN_COEF=${RETAIN_COEF:-1.0}
REPLAY_TEACHER=${REPLAY_TEACHER:-}
REPLAY_DOMAINS=${REPLAY_DOMAINS:-}
AUX=${AUX:-}
AUX_RATIO=${AUX_RATIO:-}
CONTROL_COS_DIR=${CONTROL_COS_DIR:-$HERE/data/latent_mopd/control}
SAVE=${SAVE:-$STEPS}
MODE=${MODE:-token_only}
EXTRA=()
ENV=()
TEACHERS="$TEACHER"
DOMAINS="$DOMAIN"
if [ -n "$REPLAY_TEACHER" ]; then
    IFS=, read -ra REPLAY_TEACHERS <<< "$REPLAY_TEACHER"
    i=0
    for d in ${REPLAY_DOMAINS//,/ }; do
        TEACHERS="$TEACHERS,${REPLAY_TEACHERS[$i]:-${REPLAY_TEACHERS[0]}}"
        DOMAINS="$DOMAINS,$d"
        i=$((i + 1))
    done
fi
if [ -n "$RETAIN" ]; then
    TEACHERS="$TEACHERS,$RETAIN"
    DOMAINS="$DOMAINS,retain"
    EXTRA+=(+reward_model.model.retain_domain=retain +reward_model.model.retain_coef=$RETAIN_COEF)
fi
if [ -n "$AUX" ]; then
    AUX_DOMAINS=${AUX_DOMAINS:-${REPLAY_DOMAINS:-$DOMAIN}}
    EXTRA+=(+actor_rollout_ref.actor.aux_grad_ratio=${AUX_RATIO:?set AUX_RATIO} "+actor_rollout_ref.actor.aux_domains=[$AUX_DOMAINS]")
    case "$AUX" in
      sats) EXTRA+=(+actor_rollout_ref.actor.use_sats_distillation=True +actor_rollout_ref.actor.sats_coef=1) ;;
      oprd) ENV+=(MODE=combined CROSSFADE=0 REP_LAYERS=all REP_POSITIONS=last_k REP_LAST_K=2000 REP_COEF=1 REP_CACHE_DTYPE=bf16)
            EXTRA+=(+actor_rollout_ref.actor.teacher_targets_local=True) ;;
      oprd_shuf) ENV+=(MODE=combined CROSSFADE=0 REP_LAYERS=all REP_POSITIONS=last_k REP_LAST_K=2000 REP_COEF=1 REP_CACHE_DTYPE=bf16)
            EXTRA+=(+actor_rollout_ref.actor.teacher_targets_local=True +actor_rollout_ref.actor.rep_target_shuffle=True) ;;
      sats_oprd) ENV+=(MODE=combined CROSSFADE=0 REP_LAYERS=all REP_POSITIONS=last_k REP_LAST_K=2000 REP_COEF=1 REP_CACHE_DTYPE=bf16)
            EXTRA+=(+actor_rollout_ref.actor.teacher_targets_local=True +actor_rollout_ref.actor.use_sats_distillation=True +actor_rollout_ref.actor.sats_coef=1
                    +actor_rollout_ref.actor.aux_grad_split=True) ;;
      sats_vrel) EXTRA+=(+actor_rollout_ref.actor.use_sats_distillation=True +actor_rollout_ref.actor.sats_coef=1 +actor_rollout_ref.actor.sats_value_relation=True
                    +actor_rollout_ref.actor.teacher_targets_local=True +actor_rollout_ref.actor.aux_grad_split=True) ;;
      sats_vrel_oprd_joint) ENV+=(MODE=combined CROSSFADE=0 REP_LAYERS=all REP_POSITIONS=last_k REP_LAST_K=2000 REP_COEF=1 REP_CACHE_DTYPE=bf16)
            EXTRA+=(+actor_rollout_ref.actor.teacher_targets_local=True +actor_rollout_ref.actor.use_sats_distillation=True +actor_rollout_ref.actor.sats_coef=1
                    +actor_rollout_ref.actor.sats_value_relation=True +actor_rollout_ref.actor.aux_grad_split=True +actor_rollout_ref.actor.aux_grad_split_joint=True
                    +actor_rollout_ref.actor.aux_grad_rep_weight=2 +actor_rollout_ref.actor.sats_target_dtype=bfloat16) ;;
      seekr) layers=$("$PYTHON" -c "import sys; from sats_oprd.seekr import head_layers; print(','.join(map(str, head_layers(sys.argv[1]))))" "${SEEKR_HEADS:?set SEEKR_HEADS}")
             EXTRA+=(+actor_rollout_ref.actor.use_sats_distillation=True +actor_rollout_ref.actor.sats_coef=1 +actor_rollout_ref.actor.sats_regions=sampled
                     +actor_rollout_ref.actor.sats_loss=seekr +actor_rollout_ref.actor.sats_key_bin=1 "+actor_rollout_ref.actor.sats_layers='$layers'"
                     +actor_rollout_ref.actor.sats_seekr_heads=$SEEKR_HEADS +actor_rollout_ref.actor.teacher_targets_local=True) ;;
      control) EXTRA+=(+actor_rollout_ref.actor.aux_grad_control_cos=$CONTROL_COS_DIR/a11r1-l28_cos_$DOMAIN.json) ;;
      *) echo "unknown AUX $AUX"; exit 1 ;;
    esac
fi
rc=0
env MODE="$MODE" "${ENV[@]}" LASTOPD="$LASTOPD" STUDENT="$INIT" DATA="$DATA" TEACHERS="$TEACHERS" DOMAINS="$DOMAINS" RUN_NAME="$NAME" TOTAL_STEPS=$STEPS SAVE_FREQ=$SAVE \
    bash "$HERE/run/train.sh" "${EXTRA[@]}" "$@" || rc=$?
# A crashed run can leave Ray workers of this user behind that still hold GPU memory.
for p in $(ps -o pid=,ppid=,args= -u "$(id -u)" | awk '$2 == 1 && $3 ~ /^ray::/ {print $1}'); do kill -9 "$p" 2>/dev/null || true; done
if [ "$rc" != 0 ]; then
    saved=$(cat "$ROOT/ckpt/latent_mopd/$NAME/latest_checkpointed_iteration.txt" 2>/dev/null || true)
    [ "$SAVE" != "-1" ] && [ "$saved" = "$STEPS" ] || exit "$rc"
    echo "train.sh exited $rc after saving step $STEPS"
fi
[ "$SAVE" = "-1" ] && exit 0
cd "$LASTOPD/verl"
"$PYTHON" -m verl.model_merger merge --backend fsdp --local_dir "$ROOT/ckpt/latent_mopd/$NAME/global_step_$STEPS/actor" --target_dir "$ROOT/ckpt/latent_mopd_merged/$NAME"
ls "$ROOT/ckpt/latent_mopd_merged/$NAME"/*.safetensors >/dev/null
echo "STAGE_DONE $NAME"
