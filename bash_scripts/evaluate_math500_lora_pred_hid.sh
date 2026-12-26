#!/bin/bash
# MATH-500 speculative decoding with a drafter trained by
# bash_scripts/run_train_seed_tulu3_lora_pred_hid.sh (predicted drafter inputs).
# As evaluate_math500_lora.sh; the predictor is loaded with the drafter from the
# checkpoint (if it was trained jointly, these are its trained weights). The run
# directory's predictor.pt, which training started from, must still be there.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0 bash bash_scripts/evaluate_math500_lora_pred_hid.sh
#   MODEL_PATH=<run_dir> CKPT=latest MATH500_NUM_SAMPLES=50 bash bash_scripts/evaluate_math500_lora_pred_hid.sh
# CKPT=best (default) is the checkpoint with the lowest eval loss so far; it can
# be evaluated while the run is still training. Extra arguments go to Hydra.
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."
source setup_env.sh
set -u

MODEL_PATH=${MODEL_PATH:-/data/shared_data/hankun/outputs/LoRA-AR-Predict-Hidden-Qwen3-4B}
# if [[ "${MODEL_PATH}" == *"4b"* ]]; then
#   QWEN_MODEL=${QWEN_MODEL:-Qwen/Qwen3-4B}
# elif [[ "${MODEL_PATH}" == *"8b"* ]]; then
#   QWEN_MODEL=${QWEN_MODEL:-Qwen/Qwen3-8B}
# else
#   echo "Error: MODEL_PATH must contain either '4b' or '8b' to determine the QWEN model."
#   exit 1
# fi
QWEN_MODEL=Qwen/Qwen3-4B
CKPT=${CKPT:-best}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-4096}
BLOCK_SIZE=${BLOCK_SIZE:-4}
CONF_SEG=${CONF_SEG:-true}
TREE_ATTN=${TREE_ATTN:-true}
DO_SAMPLE=${DO_SAMPLE:-false}
TEMPERATURE=${TEMPERATURE:-1.0}
MATH500_NUM_SAMPLES=${MATH500_NUM_SAMPLES:-null}  # null for all, or an integer

if [[ ! -f "${MODEL_PATH}/predictor.pt" ]]; then
  echo "Error: ${MODEL_PATH}/predictor.pt not found; MODEL_PATH must be a run of run_train_seed_tulu3_lora_pred_hid.sh." >&2
  exit 1
fi
# Either file will do: the weights-only one is extracted from the other when first loaded.
if [[ ! -f "${MODEL_PATH}/checkpoints/${CKPT}-rank0.pt" && ! -f "${MODEL_PATH}/checkpoints/${CKPT}-rank0_weights_only.pt" ]]; then
  echo "Error: neither ${CKPT}-rank0.pt nor ${CKPT}-rank0_weights_only.pt in ${MODEL_PATH}/checkpoints (no checkpoint saved yet?)." >&2
  exit 1
fi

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
  seed_decoding.conf_seg="${CONF_SEG}" \
  seed_decoding.tree_attn="${TREE_ATTN}" \
  "$@"
