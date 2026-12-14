#!/bin/bash
# Training on the patched LastOPD tree (LASTOPD): one node, verl + vLLM, its own Ray instance (it never runs `ray stop`).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ROOT=${ROOT:-$HERE}
LASTOPD=$(cd "${LASTOPD:-$HERE/LastOPD}" && pwd)
RUN_NAME=${RUN_NAME:?set RUN_NAME}
MODELS=${MODELS:-$ROOT/models}
DATA=${DATA:-$ROOT/data/latent_mopd/pool/train_pool.parquet}
VAL=${VAL:-$LASTOPD/datasets/test_data/MATH-500/test.parquet}
OUT_DIR=${OUT_DIR:-$ROOT/ckpt/latent_mopd}
LOG_DIR=${LOG_DIR:-$ROOT/logs/latent_mopd}
PYTHON=${PYTHON:-python}
STUDENT=${STUDENT:-$MODELS/DeepSeek-R1-Distill-Qwen-1.5B}
TEACHERS=${TEACHERS:-$MODELS/JustRL-DeepSeek-1.5B,$MODELS/Archer2.0-Code-1.5B-Preview,$MODELS/Nemotron-Research-Reasoning-Qwen-1.5B-v2}
DOMAINS=${DOMAINS:-math,code,logic}
MODE=${MODE:-combined}
REP_LAYERS=${REP_LAYERS:-lastN_3}
REP_POSITIONS=${REP_POSITIONS:-all}
REP_LAST_K=${REP_LAST_K:-2000}
REP_COEF=${REP_COEF:-1}
CROSSFADE=${CROSSFADE:-10}
PACK=${PACK:-24576}
REP_CACHE_DTYPE=${REP_CACHE_DTYPE:-fp32}
TOTAL_STEPS=${TOTAL_STEPS:-62}
SAVE_FREQ=${SAVE_FREQ:-$TOTAL_STEPS}
N_GPUS=${N_GPUS:-4}
MAX_PROMPT=${MAX_PROMPT:-2048}
MAX_RESP=${MAX_RESP:-16384}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.6}
ACTOR_PARAM_OFFLOAD=${ACTOR_PARAM_OFFLOAD:-False}
ACTOR_OPTIM_OFFLOAD=${ACTOR_OPTIM_OFFLOAD:-False}
RM_PARAM_OFFLOAD=${RM_PARAM_OFFLOAD:-False}
SAVE_CONTENTS=${SAVE_CONTENTS:-"['model','optimizer','extra']"}

case "$MODE" in
  combined)   USE_REP=True;  REP_ONLY=False; TOP_K=16 ;;
  token_only) USE_REP=False; REP_ONLY=False; TOP_K=16; CROSSFADE=0 ;;
  *) echo "unknown MODE $MODE"; exit 1 ;;
esac
export REP_TEACHER_CACHE_DTYPE=$REP_CACHE_DTYPE
export RAY_ADDRESS=local
export WANDB_MODE=${WANDB_MODE:-offline}
export PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1 TOKENIZERS_PARALLELISM=true VLLM_USE_FLASHINFER_SAMPLER=0
export NCCL_TIMEOUT=7200 TORCH_NCCL_BLOCKING_WAIT=1
mkdir -p "$LOG_DIR"
cd "$LASTOPD/verl"

"$PYTHON" -m verl.trainer.main_ppo \
    algorithm.adv_estimator=token_reward_domain_std \
    data.shuffle=False \
    data.train_files="$DATA" \
    data.val_files="$VAL" \
    data.train_batch_size=32 \
    data.max_prompt_length=$MAX_PROMPT \
    data.max_response_length=$MAX_RESP \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.return_raw_chat=True \
    +data.apply_chat_template_kwargs.enable_thinking=False \
    actor_rollout_ref.model.path="$STUDENT" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=1e-5 \
    actor_rollout_ref.actor.optim.lr_scheduler_type=constant \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.0 \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.ppo_epochs=1 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$PACK \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    +actor_rollout_ref.actor.use_rep_distillation=$USE_REP \
    +actor_rollout_ref.actor.rep_distillation_coef=$REP_COEF \
    +actor_rollout_ref.actor.rep_distillation_only=$REP_ONLY \
    +actor_rollout_ref.actor.rep_distillation_positions=$REP_POSITIONS \
    +actor_rollout_ref.actor.rep_distillation_last_k=$REP_LAST_K \
    +actor_rollout_ref.actor.rep_distillation_first_k=$REP_LAST_K \
    +actor_rollout_ref.actor.rep_distillation_layers=$REP_LAYERS \
    +actor_rollout_ref.actor.rep_projector_mode=full \
    +actor_rollout_ref.actor.rep_full_projector=linear \
    +actor_rollout_ref.actor.rep_coef_decay_steps=$CROSSFADE \
    +actor_rollout_ref.actor.token_coef_ramp_steps=$CROSSFADE \
    +actor_rollout_ref.actor.rep_sched_style=linear \
    actor_rollout_ref.actor.fsdp_config.param_offload=$ACTOR_PARAM_OFFLOAD \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=$ACTOR_OPTIM_OFFLOAD \
    actor_rollout_ref.actor.checkpoint.save_contents="$SAVE_CONTENTS" \
    actor_rollout_ref.actor.fsdp_config.model_dtype=fp32 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.fsdp_config.model_dtype=fp32 \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$PACK \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$PACK \
    +actor_rollout_ref.rollout.log_prob_top_k=$TOP_K \
    +actor_rollout_ref.rollout.top_k_strategy=only_stu \
    +actor_rollout_ref.rollout.reward_weight_mode=student_p \
    +actor_rollout_ref.rollout.teacher_temperature=1.0 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=$GPU_MEM_UTIL \
    actor_rollout_ref.rollout.max_model_len=$((MAX_PROMPT + MAX_RESP)) \
    actor_rollout_ref.rollout.max_num_batched_tokens=32768 \
    actor_rollout_ref.rollout.n=4 \
    actor_rollout_ref.rollout.repetition_penalty=1.0 \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    reward_model.enable=True \
    +reward_model.reward_kwargs.enable_format_reward=False \
    reward_model.model.path="${TEACHERS%%,*}" \
    +reward_model.model.paths="[$TEACHERS]" \
    +reward_model.model.domains="[$DOMAINS]" \
    reward_model.model.input_tokenizer=null \
    reward_model.model.use_remove_padding=True \
    reward_model.model.fsdp_config.param_offload=$RM_PARAM_OFFLOAD \
    +reward_model.model.dtype=fp32 \
    reward_model.use_dynamic_bsz=True \
    reward_model.forward_max_token_len_per_gpu=$PACK \
    reward_model.micro_batch_size_per_gpu=1 \
    custom_reward_function.path="$LASTOPD/verl/verl/utils/reward_score/latent_mopd/__init__.py" \
    custom_reward_function.name=reward_func \
    trainer.val_before_train=False \
    trainer.test_freq=-1 \
    trainer.logger="['console','wandb']" \
    trainer.output_log_path="$LOG_DIR/$RUN_NAME.metrics.log" \
    trainer.project_name=LatentMOPD \
    trainer.experiment_name="$RUN_NAME" \
    trainer.n_gpus_per_node=$N_GPUS \
    trainer.nnodes=1 \
    trainer.save_freq=$SAVE_FREQ \
    trainer.total_epochs=1 \
    +trainer.total_training_steps=$TOTAL_STEPS \
    trainer.default_local_dir="$OUT_DIR/$RUN_NAME" \
    trainer.is_plot=False "$@"
