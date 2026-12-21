#!/bin/bash
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."
source setup_env.sh
set -u

# A training run directory of bash_scripts/run_train_seed_tulu3.sh.
MODEL_PATH=${MODEL_PATH:-/data/shared_data/hankun/outputs/tulu3_4096_seed_block7_4b_dec5_anchors512_gamma4_lr6e-4_bsz512_20261128_220658}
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
CKPT=${CKPT:-best}
# Positions per drafted block (the last verified token + [MASK]s; drafts BLOCK_SIZE
# tokens); null: the run's training block size.
BLOCK_SIZE=${BLOCK_SIZE:-null}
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
  seed_decoding.block_size="${BLOCK_SIZE}" \
  tokenizer.pretrained_model_name_or_path="${QWEN_MODEL}" \
  max_new_tokens="${MAX_NEW_TOKENS}" \
  generation_config.do_sample="${DO_SAMPLE}" \
  generation_config.temperature="${TEMPERATURE}" \
  +generation_config.top_k=0 \
  +generation_config.top_p=1.0 \
  '+generation_config.eos_token_id=${eos_token_id}' \
  '+generation_config.pad_token_id=${eos_token_id}' \
  "$@"
