#!/bin/bash
# MATH-500 speculative decoding with a drafter trained by
# bash_scripts/train_seed_tulu3_lora_jacobi.sh (one causal pass per block).
#
# Usage:
#   MODEL_PATH=<run_dir> CUDA_VISIBLE_DEVICES=0 bash bash_scripts/evaluate_math500_lora_jacobi.sh
#   MODEL_PATH=<run_dir> CKPT=latest MATH500_NUM_SAMPLES=50 bash bash_scripts/evaluate_math500_lora_jacobi.sh
# CKPT=best (default) is the checkpoint with the lowest eval loss so far; it can
# be evaluated while the run is still training. Extra arguments go to Hydra.
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."
source setup_env.sh
set -u

MODEL_PATH=${MODEL_PATH:-}  # required: the training run's directory
if ! grep -qs "_target_: src.models.seed_jacobi.SEEDJacobi$" "${MODEL_PATH}/config.yaml"; then
  echo "Error: MODEL_PATH='${MODEL_PATH}' is not a run of train_seed_tulu3_lora_jacobi.sh." >&2
  exit 1
fi
if [[ "${MODEL_PATH,,}" == *"4b"* ]]; then
  QWEN_MODEL=${QWEN_MODEL:-Qwen/Qwen3-4B}
elif [[ "${MODEL_PATH,,}" == *"8b"* ]]; then
  QWEN_MODEL=${QWEN_MODEL:-Qwen/Qwen3-8B}
else
  echo "Error: MODEL_PATH must contain either '4b' or '8b' to determine the QWEN model." >&2
  exit 1
fi
CKPT=${CKPT:-best}
# Either file will do: the weights-only one is extracted from the other when first loaded.
if [[ ! -f "${MODEL_PATH}/checkpoints/${CKPT}-rank0.pt" && ! -f "${MODEL_PATH}/checkpoints/${CKPT}-rank0_weights_only.pt" ]]; then
  echo "Error: neither ${CKPT}-rank0.pt nor ${CKPT}-rank0_weights_only.pt in ${MODEL_PATH}/checkpoints (no checkpoint saved yet?)." >&2
  exit 1
fi
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-4096}
# Positions per drafter block (the last verified token + [MASK]s), which is also the number of draft
# tokens per round; null: the run's training block size.
BLOCK_SIZE=${BLOCK_SIZE:-null}
DO_SAMPLE=${DO_SAMPLE:-false}
TEMPERATURE=${TEMPERATURE:-1.0}
MATH500_NUM_SAMPLES=${MATH500_NUM_SAMPLES:-null}  # null for all, or an integer

# The drafter fills whole blocks: no conf_seg / tree_attn options.
accelerate launch scripts/eval.py \
  task=math500 \
  task.limit="${MATH500_NUM_SAMPLES}" \
  model_path="${MODEL_PATH}" \
  ckpt_file="${CKPT}-rank0.pt" \
  tokenizer.pretrained_model_name_or_path="${QWEN_MODEL}" \
  max_new_tokens="${MAX_NEW_TOKENS}" \
  generation_config.do_sample="${DO_SAMPLE}" \
  generation_config.temperature="${TEMPERATURE}" \
  'stopping_criteria=[eos,max_new_tokens]' \
  seed_decoding.block_size="${BLOCK_SIZE}" \
  '~seed_decoding.conf_seg' \
  '~seed_decoding.tree_attn' \
  "$@"
