#!/bin/bash
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."
source setup_env.sh
set -u

# MATH-500 speculative decoding with a run of bash_scripts/run_train_seed_block_ar_tulu3.sh
# (unit blocks): each round, the drafter drafts TOTAL_BLOCK_SIZE tokens left to right
# in calls of UNIT_BLOCK_SIZE tokens, each call reading the earlier calls' draft
# tokens from the drafter's cache, and the target verifies them all at once.
# Usage: CUDA_VISIBLE_DEVICES=<gpu> MODEL_PATH=<run dir> bash bash_scripts/evaluate_math500_seed_block_ar.sh
MODEL_PATH=${MODEL_PATH:-/data/shared_data/hankun/outputs/tulu3_4096_seed_blockar_total16_unit2_4b_dec5_anchors256_gamma7_lr6e-4_bsz512_20261212_201811}
if [[ -n "${QWEN_MODEL:-}" ]]; then
  :  # the target (for its tokenizer) given explicitly
elif [[ "${MODEL_PATH}" == *"1.7b"* ]]; then
  QWEN_MODEL=Qwen/Qwen3-1.7B
elif [[ "${MODEL_PATH}" == *"4b"* ]]; then
  QWEN_MODEL=Qwen/Qwen3-4B
elif [[ "${MODEL_PATH}" == *"8b"* ]]; then
  QWEN_MODEL=Qwen/Qwen3-8B
else
  echo "Error: MODEL_PATH must contain '1.7b', '4b' or '8b' (or set QWEN_MODEL)."
  exit 1
fi
CKPT=${CKPT:-best}  # best (lowest eval loss) or latest
# Draft tokens per round (verified together); null: the run's TOTAL_BLOCK_SIZE.
TOTAL_BLOCK_SIZE=${TOTAL_BLOCK_SIZE:-null}
# Draft tokens per drafter call; null: the run's UNIT_BLOCK_SIZE. At least
# TOTAL_BLOCK_SIZE: one call per round (plain DFlash decoding).
UNIT_BLOCK_SIZE=${UNIT_BLOCK_SIZE:-null}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-4096}
DO_SAMPLE=${DO_SAMPLE:-false}
TEMPERATURE=${TEMPERATURE:-1.0}
MATH500_NUM_SAMPLES=${MATH500_NUM_SAMPLES:-null}  # null for all, or an integer

# Decodes like the DSpark/DFlash baselines (DeepSpec's loop), stopping at EOS.
accelerate launch scripts/eval.py \
  task=math500 \
  task.limit="${MATH500_NUM_SAMPLES}" \
  model_path="${MODEL_PATH}" \
  ckpt_file="${CKPT}-rank0.pt" \
  seed_decoding.block_size="${TOTAL_BLOCK_SIZE}" \
  seed_decoding.unit_block_size="${UNIT_BLOCK_SIZE}" \
  tokenizer.pretrained_model_name_or_path="${QWEN_MODEL}" \
  max_new_tokens="${MAX_NEW_TOKENS}" \
  generation_config.do_sample="${DO_SAMPLE}" \
  generation_config.temperature="${TEMPERATURE}" \
  +generation_config.top_k=0 \
  +generation_config.top_p=1.0 \
  '+generation_config.eos_token_id=${eos_token_id}' \
  '+generation_config.pad_token_id=${eos_token_id}' \
  "$@"
