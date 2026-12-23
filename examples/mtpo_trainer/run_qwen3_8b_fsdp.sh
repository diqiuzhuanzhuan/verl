#!/usr/bin/env bash
# MTPO-Sqrt and GRPO on GSM8K with Qwen3-8B, FSDP and vLLM on NVIDIA GPUs.
set -euo pipefail

# Run from the repository root in a Python environment with verl and vLLM installed.
# Prepare the default data with: python3 examples/data_preprocess/gsm8k.py
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen3-8B}
TRAIN_FILE=${TRAIN_FILE:-$HOME/data/gsm8k/train.parquet}
TEST_FILE=${TEST_FILE:-$HOME/data/gsm8k/test.parquet}
NNODES=${NNODES:-1}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-8}
ROLLOUT_TP=${ROLLOUT_TP:-2}
ROLLOUT_N=${ROLLOUT_N:-4}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-128}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-32}
MTPO_EPSILON=${MTPO_EPSILON:-0.01}
MTPO_MIN_CLIP_RATIO=${MTPO_MIN_CLIP_RATIO:-0.1}
MTPO_USE_DUAL_CLIP=${MTPO_USE_DUAL_CLIP:-false}
POLICY_LOSS_MODE=${POLICY_LOSS_MODE:-mtpo}
LOSS_AGG_MODE=${LOSS_AGG_MODE:-token-mean}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3_4b_dapo_math_17k_${POLICY_LOSS_MODE}_${MTPO_EPSILON}_${MTPO_USE_DUAL_CLIP}_${MTPO_MIN_CLIP_RATIO}}

DATA=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=false
    algorithm.rollout_correction.bypass_mode=false
    data.train_files="${TRAIN_FILE}"
    data.val_files="${TEST_FILE}"
    data.train_batch_size="${TRAIN_BATCH_SIZE}"
    data.max_prompt_length=1024
    data.max_response_length=2048
    data.filter_overlong_prompts=true
    data.truncation=error
)

MODEL=(
    actor_rollout_ref.model.path="${MODEL_PATH}"
    actor_rollout_ref.model.use_remove_padding=true
    actor_rollout_ref.model.enable_gradient_checkpointing=true
)

ACTOR=(
    actor_rollout_ref.actor.policy_loss.loss_mode="${POLICY_LOSS_MODE}"
    actor_rollout_ref.actor.policy_loss.mtpo_epsilon="${MTPO_EPSILON}"
    actor_rollout_ref.actor.policy_loss.mtpo_min_clip_ratio="$MTPO_MIN_CLIP_RATIO"
    actor_rollout_ref.actor.policy_loss.mtpo_use_dual_clip="${MTPO_USE_DUAL_CLIP}"
    actor_rollout_ref.actor.loss_agg_mode="${LOSS_AGG_MODE}"
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE}"
    actor_rollout_ref.actor.use_dynamic_bsz=true
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=4096
    actor_rollout_ref.actor.use_kl_loss=false
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.tensor_model_parallel_size="${ROLLOUT_TP}"
    actor_rollout_ref.rollout.n="${ROLLOUT_N}"
    actor_rollout_ref.rollout.val_kwargs.n=32
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0
    actor_rollout_ref.rollout.val_kwargs.top_p=1.0
    actor_rollout_ref.rollout.val_kwargs.do_sample=True
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=true
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=4096
)

TRAINER=(
    trainer.balance_batch=true
    trainer.logger='[console]'
    trainer.project_name=verl_mtpo
    trainer.experiment_name="${EXPERIMENT_NAME}"
    trainer.n_gpus_per_node="${NGPUS_PER_NODE}"
    trainer.nnodes="${NNODES}"
    trainer.save_freq=20
    trainer.test_freq=10
    trainer.total_epochs=1
)

# Trailing arguments are Hydra overrides, including --cfg job for config inspection.
exec python3 -m verl.trainer.main_ppo \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${ROLLOUT[@]}" \
    "${TRAINER[@]}" \
    "$@"
