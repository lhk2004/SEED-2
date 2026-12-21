#!/bin/bash
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."
source setup_env.sh
set -u

# Self-refinement baseline: SEED's DFlash drafter (src/models/seed.py) trained to
# re-draft its own block. Refining step 1 drafts the block from [MASK]s; step 2
# writes step 1's argmax draft tokens into the block and drafts it again. The loss
# is the sum of both steps' DFlash losses (step 2's inputs carry no gradient).
# eval/AcceptedTokensPerPass is greedy decoding with step 2's drafts.
#
# PATTERN sets what step 2 reads of step 1 besides its argmax draft tokens:
#   naive         nothing (the baseline above; run names as before PATTERN existed).
#   learn_proj    step 1's output states: a learned linear projection (one for all
#                 block positions, starting at zero) of the state that drafted each
#                 token is added to that token's embedding.
#   replace_mask  step 1's confidences: draft tokens whose probability is below
#                 REMASK_THRESHOLD are replaced by [MASK].
#
# The drafter starts from DeepSpec's Qwen3-4B DFlash (trained on blocks of 7) and
# is fine-tuned on the frozen Qwen3-4B with its self-distilled Tulu 3 data.
# Usage: CUDA_VISIBLE_DEVICES=0,1 BLOCK_SIZE=16 PATTERN=naive bash bash_scripts/run_train_baseline_tulu3.sh
PYTHON=${PYTHON:-python}
MODEL_NAME_OR_PATH=${MODEL_NAME_OR_PATH:-Qwen/Qwen3-4B}
INIT_DRAFTER_PATH=${INIT_DRAFTER_PATH:-deepseek-ai/dflash_qwen3_4b_block7}
MAX_SEQ_LEN=${MAX_SEQ_LEN:-4096}
DISTILL_DATA_ROOT=${DISTILL_DATA_ROOT:-/data/shared_data/hankun/datasets/tulu3_qwen3_4b_selfdistill_maxlen${MAX_SEQ_LEN}}
DISTILL_FILE_STEM=${DISTILL_FILE_STEM:-tulu3_qwen3_4b}
DISTILL_RAW_FILE=${DISTILL_RAW_FILE:-${DISTILL_DATA_ROOT}/${DISTILL_FILE_STEM}.jsonl}
DISTILL_TOKENIZER_NAME_OR_PATH=${DISTILL_TOKENIZER_NAME_OR_PATH:-${MODEL_NAME_OR_PATH}}
OUTPUT_ROOT=${OUTPUT_ROOT:-/data/shared_data/hankun/outputs}
BLOCK_SIZE=${BLOCK_SIZE:-16}  # positions per block: the anchor + BLOCK_SIZE - 1 [MASK]s; drafts BLOCK_SIZE tokens
REFINE_STEPS=${REFINE_STEPS:-2}  # drafter passes per block (1: plain DFlash)
PATTERN=${PATTERN:-naive}  # naive | learn_proj | replace_mask (see above; needs REFINE_STEPS > 1 unless naive)
REMASK_THRESHOLD=${REMASK_THRESHOLD:-0.5}  # replace_mask: draft tokens with probability below this become [MASK]
case "${PATTERN}" in
  naive) PATTERN_TAG="" ;;
  learn_proj) PATTERN_TAG="_learnproj" ;;
  replace_mask) PATTERN_TAG="_remask${REMASK_THRESHOLD}" ;;
  *)
    echo "PATTERN must be naive, learn_proj or replace_mask (got ${PATTERN})." >&2
    exit 1
    ;;
esac
NUM_DRAFT_LAYERS=${NUM_DRAFT_LAYERS:-5}  # must match INIT_DRAFTER_PATH
TARGET_LAYER_IDS=${TARGET_LAYER_IDS:-null}  # null: DFlash's spacing ([1,9,17,25,33]), as DeepSpec's
MASK_TOKEN_ID=${MASK_TOKEN_ID:-151669}
NUM_ANCHORS=${NUM_ANCHORS:-64}  # random blocks per training sequence
LR=${LR:-5e-5}
WARMUP_DURATION=${WARMUP_DURATION:-50ba}
ALPHA_F=${ALPHA_F:-0.1}  # final LR / peak LR of the cosine schedule
WEIGHT_DECAY=${WEIGHT_DECAY:-0.0}
ADAM_BETAS=${ADAM_BETAS:-[0.9,0.999]}
BATCH_SIZE=${BATCH_SIZE:-16}  # sequences per optimizer step (all GPUs)
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
NUM_WORKERS=${NUM_WORKERS:-0}
# Steps for ~9 hours on 2 A6000s, timed on 2026-11-29 with MICRO_BATCH_SIZE=1 (2 was
# slower): 4.1 s/step and ~170 s per evaluation + checkpoints at block 16; 6.6 s/step
# and ~365 s at block 32.
if [[ -z "${MAX_DURATION:-}" ]]; then
  case "${BLOCK_SIZE}" in
    16) MAX_DURATION=7500ba ;;
    32) MAX_DURATION=4700ba ;;
    *)
      echo "No calibrated MAX_DURATION for BLOCK_SIZE=${BLOCK_SIZE}; set it (e.g. 5000ba)." >&2
      exit 1
      ;;
  esac
fi
EVAL_INTERVAL=${EVAL_INTERVAL:-1000ba}  # also evaluates at the end of training
SAVE_INTERVAL=${SAVE_INTERVAL:-1000ba}
EVAL_SUBSET_NUM_BATCHES=${EVAL_SUBSET_NUM_BATCHES:-100}  # eval sequences per GPU (the first of the eval split)
EVAL_CHUNK_SIZE=${EVAL_CHUNK_SIZE:-$(( 4096 / BLOCK_SIZE ))}  # blocks per evaluation forward
# DFlash loss decay: draft token k = 0..BLOCK_SIZE-1 of a block gets weight exp(-k/gamma).
if [[ -z "${LOSS_DECAY_GAMMA:-}" ]]; then
  case "${BLOCK_SIZE}" in
    7|8) LOSS_DECAY_GAMMA=4 ;;
    15|16) LOSS_DECAY_GAMMA=7 ;;
    31|32) LOSS_DECAY_GAMMA=14 ;;
    *)
      echo "No gamma for BLOCK_SIZE=${BLOCK_SIZE}; set LOSS_DECAY_GAMMA (or null)." >&2
      exit 1
      ;;
  esac
fi

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  NUM_VISIBLE_DEVICES=${NUM_VISIBLE_DEVICES:-1}
else
  IFS=',' read -r -a DEVICES <<< "${CUDA_VISIBLE_DEVICES}"
  NUM_VISIBLE_DEVICES=${NUM_VISIBLE_DEVICES:-${#DEVICES[@]}}
fi
if (( BATCH_SIZE < NUM_VISIBLE_DEVICES * MICRO_BATCH_SIZE || BATCH_SIZE % (NUM_VISIBLE_DEVICES * MICRO_BATCH_SIZE) != 0 )); then
  echo "BATCH_SIZE must be divisible by NUM_VISIBLE_DEVICES * MICRO_BATCH_SIZE." >&2
  exit 1
fi

if [[ ! -d "${DISTILL_DATA_ROOT}/train_preprocessed" || ! -d "${DISTILL_DATA_ROOT}/eval_preprocessed" ]]; then
  if [[ ! -f "${DISTILL_RAW_FILE}" ]]; then
    echo "ERROR: Missing self-distilled Tulu3 JSONL: ${DISTILL_RAW_FILE}" >&2
    exit 1
  fi
  echo "[data] Preprocessing available Tulu3 responses in ${DISTILL_DATA_ROOT}."
  "${PYTHON}" scripts/data/preprocess_distilled_jsonl.py \
    --input-jsonl "${DISTILL_RAW_FILE}" \
    --data-root "${DISTILL_DATA_ROOT}" \
    --tokenizer-name-or-path "${DISTILL_TOKENIZER_NAME_OR_PATH}" \
    --max-length "${MAX_SEQ_LEN}" \
    --eval-ratio "${EVAL_RATIO:-0.01}" \
    --seed "${SPLIT_SEED:-42}" \
    --num-proc "${PREPROCESS_NUM_PROC:-4}"
else
  echo "[data] Reusing Tulu3 cache: ${DISTILL_DATA_ROOT}"
fi

# Prevent accidentally reusing a cache prepared for a different context length.
if [[ -f "${DISTILL_DATA_ROOT}/preprocessing_metadata.json" ]]; then
  "${PYTHON}" - "${DISTILL_DATA_ROOT}/preprocessing_metadata.json" "${MAX_SEQ_LEN}" <<'PY_CHECK'
import json
import sys
with open(sys.argv[1]) as handle:
    metadata = json.load(handle)
if metadata["max_length"] != int(sys.argv[2]):
    raise SystemExit("Cache max_length differs from MAX_SEQ_LEN; use a matching preprocessed dataset.")
PY_CHECK
fi

if [[ "${MODEL_NAME_OR_PATH}" == *"1.7B"* ]]; then
  MODEL_TAG="1.7b"
elif [[ "${MODEL_NAME_OR_PATH}" == *"4B"* ]]; then
  MODEL_TAG="4b"
elif [[ "${MODEL_NAME_OR_PATH}" == *"8B"* ]]; then
  MODEL_TAG="8b"
else
  MODEL_TAG="unknown"
fi
INIT_TAG=$(basename "${INIT_DRAFTER_PATH}")

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
RUN_NAME=${RUN_NAME:-tulu3_${MAX_SEQ_LEN}_baseline_refine${REFINE_STEPS}${PATTERN_TAG}_block${BLOCK_SIZE}_${MODEL_TAG}_dec${NUM_DRAFT_LAYERS}_anchors${NUM_ANCHORS}_gamma${LOSS_DECAY_GAMMA}_lr${LR}_bsz${BATCH_SIZE}_from_${INIT_TAG}_${TIMESTAMP}}
RUN_DIR="${OUTPUT_ROOT}/${RUN_NAME}"
mkdir -p "${RUN_DIR}"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# The target model is frozen; only the drafter is trained (and checkpointed).
composer -n "${NUM_VISIBLE_DEVICES}" scripts/train.py \
  run_name="${RUN_NAME}" \
  pretrained_model_name_or_path="${MODEL_NAME_OR_PATH}" \
  train_dataset.dataset_path="${DISTILL_DATA_ROOT}/train_preprocessed" \
  eval_dataset.dataset_path="${DISTILL_DATA_ROOT}/eval_preprocessed" \
  max_seq_length="${MAX_SEQ_LEN}" \
  model=seed \
  model.block_size="${BLOCK_SIZE}" \
  model.refine_steps="${REFINE_STEPS}" \
  model.pattern="${PATTERN}" \
  model.remask_threshold="${REMASK_THRESHOLD}" \
  model.init_drafter_path="${INIT_DRAFTER_PATH}" \
  model.num_draft_layers="${NUM_DRAFT_LAYERS}" \
  model.target_layer_ids="${TARGET_LAYER_IDS}" \
  model.mask_token_id="${MASK_TOKEN_ID}" \
  model.anchor_sampling=random \
  model.num_anchors="${NUM_ANCHORS}" \
  model.loss_decay_gamma="${LOSS_DECAY_GAMMA}" \
  model.eval_chunk_size="${EVAL_CHUNK_SIZE}" \
  training.global_batch_size="${BATCH_SIZE}" \
  training.grad_accum="$(( BATCH_SIZE / NUM_VISIBLE_DEVICES / MICRO_BATCH_SIZE ))" \
  composer.optimizer.lr="${LR}" \
  composer.optimizer.betas="${ADAM_BETAS}" \
  composer.optimizer.weight_decay="${WEIGHT_DECAY}" \
  composer.trainer.precision=amp_bf16 \
  composer.trainer.max_duration="${MAX_DURATION}" \
  composer.trainer.eval_interval="${EVAL_INTERVAL}" \
  composer.trainer.eval_subset_num_batches="${EVAL_SUBSET_NUM_BATCHES}" \
  composer.trainer.save_interval="${SAVE_INTERVAL}" \
  composer.trainer.save_num_checkpoints_to_keep=1 \
  composer.lr_scheduler.t_warmup="${WARMUP_DURATION}" \
  composer.lr_scheduler.alpha_f="${ALPHA_F}" \
  composer.loggers.name="${RUN_NAME}" \
  train_dataloader.num_workers="${NUM_WORKERS}" \
  eval_dataloader.batch_size=1 \
  hydra.run.dir="${RUN_DIR}" \
  "$@"
