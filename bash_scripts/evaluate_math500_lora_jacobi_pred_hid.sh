#!/bin/bash
# MATH-500 speculative decoding with a drafter trained by
# bash_scripts/train_seed_tulu3_lora_jacobi_pred_hid.sh (one causal pass over predicted states)
# or bash_scripts/train_seed_tulu3_lora_jacobi_pred_hid_self_refine.sh (NUM_STEPS passes;
# also its runs from before it used JetSpec++'s training).
# The predictor is loaded with the drafter from the checkpoint (if it was trained
# jointly, these are its trained weights). The run directory's predictor.pt, which
# training started from, must still be there.
#
# Usage:
#   MODEL_PATH=<run_dir> CUDA_VISIBLE_DEVICES=0 bash bash_scripts/evaluate_math500_lora_jacobi_pred_hid.sh
#   MODEL_PATH=<run_dir> CKPT=latest MATH500_NUM_SAMPLES=50 bash bash_scripts/evaluate_math500_lora_jacobi_pred_hid.sh
# CKPT=best (default) is the checkpoint with the lowest eval loss so far; it can
# be evaluated while the run is still training. Extra arguments go to Hydra.
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."
source setup_env.sh
set -u

MODEL_PATH=${MODEL_PATH:-}  # required: the training run's directory
if ! grep -qsE "_target_: src.models.(seed_jacobi_pred_hid.SEEDJacobiPredHid|seed_jacobi_forcing.SEEDJacobiForcing)$" "${MODEL_PATH}/config.yaml"; then
  echo "Error: MODEL_PATH='${MODEL_PATH}' is not a run of train_seed_tulu3_lora_jacobi_pred_hid[_self_refine].sh." >&2
  exit 1
fi
if [[ ! -f "${MODEL_PATH}/predictor.pt" ]]; then
  echo "Error: ${MODEL_PATH}/predictor.pt not found." >&2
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
# Positions per drafter block (one predicted state each), which is also the number of draft
# tokens per round; null: the run's training block size. At most the predictor's.
BLOCK_SIZE=${BLOCK_SIZE:-null}
# Drafter passes per round (1: draft once, 2: also revise that draft once, ...); null: as
# the training script was given. E.g. NUM_STEPS=1 shows what a self-refining drafter does
# without its revisions. A drafter trained as in JetSpec++ can use any number.
NUM_STEPS=${NUM_STEPS:-null}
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
  +seed_decoding.num_steps="${NUM_STEPS}" \
  '~seed_decoding.conf_seg' \
  '~seed_decoding.tree_attn' \
  "$@"
