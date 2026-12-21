#!/bin/bash
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."
source setup_env.sh
set -u

# MATH-500 speculative decoding with a run of bash_scripts/run_train_baseline_tulu3.sh
# (the self-refinement baseline): each round, the drafter drafts the block, re-drafts
# it REFINE_STEPS - 1 times from its own previous draft, and the target verifies the
# last draft. A later pass reads the previous one as in training: the run's PATTERN
# (naive, learn_proj, or replace_mask with its REMASK_THRESHOLD) comes from the
# run's config.yaml, so any run of that script works here.
# Usage: CUDA_VISIBLE_DEVICES=<gpu> MODEL_PATH=<run dir> bash bash_scripts/evaluate_math500_baseline.sh
# MODEL_PATH=${MODEL_PATH:-/data/shared_data/hankun/outputs/tulu3_4096_baseline_refine2_block16_4b_dec5_anchors64_gamma7_lr5e-5_bsz16_from_dflash_qwen3_4b_block7_20261129_205024}
# MODEL_PATH=${MODEL_PATH:-/data/shared_data/hankun/outputs/tulu3_4096_baseline_refine1_block16_4b_dec5_anchors64_gamma7_lr5e-5_bsz16_from_dflash_qwen3_4b_block7_20261130_075049}
MODEL_PATH=${MODEL_PATH:-/data/shared_data/hankun/outputs/tulu3_4096_baseline_refine2_learnproj_block16_4b_dec5_anchors64_gamma7_lr5e-5_bsz16_from_dflash_qwen3_4b_block7_20261130_210936}
# MODEL_PATH=${MODEL_PATH:-/data/shared_data/hankun/outputs/tulu3_4096_baseline_refine2_remask0.5_block16_4b_dec5_anchors64_gamma7_lr5e-5_bsz16_from_dflash_qwen3_4b_block7_20261130_211036}
# MODEL_PATH=${MODEL_PATH:-/data/shared_data/hankun/outputs/tulu3_4096_baseline_refine2_block32_4b_dec5_anchors64_gamma14_lr5e-5_bsz16_from_dflash_qwen3_4b_block7_20261129_205124}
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
# Drafter passes per block (1: no refinement); null: the run's training value (2).
REFINE_STEPS=${REFINE_STEPS:-null}
# Positions per drafted block (drafts BLOCK_SIZE tokens); null: the training block size.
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
  seed_decoding.refine_steps="${REFINE_STEPS}" \
  tokenizer.pretrained_model_name_or_path="${QWEN_MODEL}" \
  max_new_tokens="${MAX_NEW_TOKENS}" \
  generation_config.do_sample="${DO_SAMPLE}" \
  generation_config.temperature="${TEMPERATURE}" \
  +generation_config.top_k=0 \
  +generation_config.top_p=1.0 \
  '+generation_config.eos_token_id=${eos_token_id}' \
  '+generation_config.pad_token_id=${eos_token_id}' \
  "$@"
