#!/bin/bash
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."
source setup_env.sh
set -u

# Trains SEED's DFlash drafter (src/models/seed.py) with unit blocks, on the frozen
# target and with the recipe of run_train_seed_tulu3.sh (DeepSpec's DFlash). Each
# round, the drafter drafts TOTAL_BLOCK_SIZE tokens left to right in calls of
# UNIT_BLOCK_SIZE tokens each (the last call may draft fewer), and the target
# verifies them all at once. A call is a DFlash block: its tokens (the last
# verified token, or the previous call's draft tokens) and UNIT_BLOCK_SIZE - 1
# [MASK]s, attending without a causal mask to themselves, the target features of
# the verified tokens, and the earlier calls' tokens. Training runs all calls of a
# block in one forward, with the true tokens in place of earlier draft tokens
# (exact for greedy decoding). UNIT_BLOCK_SIZE=TOTAL_BLOCK_SIZE is plain DFlash.
# Evaluate with bash_scripts/evaluate_math500_seed_block_ar.sh.
# Usage: CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 TOTAL_BLOCK_SIZE=16 UNIT_BLOCK_SIZE=2 bash bash_scripts/run_train_seed_block_ar_tulu3.sh
PYTHON=${PYTHON:-python}
MODEL_NAME_OR_PATH=${MODEL_NAME_OR_PATH:-Qwen/Qwen3-4B}
MAX_SEQ_LEN=${MAX_SEQ_LEN:-4096}
DISTILL_DATA_ROOT=${DISTILL_DATA_ROOT:-/data/shared_data/hankun/datasets/tulu3_qwen3_4b_selfdistill_maxlen${MAX_SEQ_LEN}}
DISTILL_FILE_STEM=${DISTILL_FILE_STEM:-tulu3_qwen3_4b}
DISTILL_RAW_FILE=${DISTILL_RAW_FILE:-${DISTILL_DATA_ROOT}/${DISTILL_FILE_STEM}.jsonl}
DISTILL_TOKENIZER_NAME_OR_PATH=${DISTILL_TOKENIZER_NAME_OR_PATH:-${MODEL_NAME_OR_PATH}}
OUTPUT_ROOT=${OUTPUT_ROOT:-/data/shared_data/hankun/outputs}
TOTAL_BLOCK_SIZE=${TOTAL_BLOCK_SIZE:-16}  # draft tokens per round, verified together
UNIT_BLOCK_SIZE=${UNIT_BLOCK_SIZE:-2}  # draft tokens per drafter call
if (( UNIT_BLOCK_SIZE < 1 || UNIT_BLOCK_SIZE > TOTAL_BLOCK_SIZE )); then
  echo "UNIT_BLOCK_SIZE must be in [1, TOTAL_BLOCK_SIZE]." >&2
  exit 1
fi
NUM_DRAFT_LAYERS=${NUM_DRAFT_LAYERS:-5}
TARGET_LAYER_IDS=${TARGET_LAYER_IDS:-null}  # e.g. "[1,9,17,25,33]"; null: DFlash's spacing
MASK_TOKEN_ID=${MASK_TOKEN_ID:-151669}  # [MASK] embedding row (unused by Qwen3's tokenizer)
ANCHOR_SAMPLING=${ANCHOR_SAMPLING:-random}  # random: NUM_ANCHORS random blocks; fixed: every TOTAL_BLOCK_SIZE-th position
# Blocks (rounds) per sequence (random sampling only). A block of TOTAL 16 / UNIT 2
# trains as 23 slots (DFlash: 16), and attention under the dense training mask
# grows with (NUM_ANCHORS * slots)^2. Measured on Qwen3-4B, A6000s (48 GiB),
# 2026-12-12, per example of mean length (953 tokens) / peak memory on 3k-token
# examples: 256 anchors 1.4 s / 28 GiB on one GPU; 512 (run_train_seed_tulu3.sh's)
# 4.1 s / 45.4 GiB allocated, 46.8 reserved under 2-GPU DDP (allocator retries),
# too tight for units with more slots (UNIT 4: 25). For a DFlash control with the
# same anchors: UNIT_BLOCK_SIZE=TOTAL_BLOCK_SIZE.
NUM_ANCHORS=${NUM_ANCHORS:-256}
LR=${LR:-6e-4}
WARMUP_DURATION=${WARMUP_DURATION:-0.04dur}
ALPHA_F=${ALPHA_F:-0.0}  # final LR / LR of the cosine schedule
WEIGHT_DECAY=${WEIGHT_DECAY:-0.0}
ADAM_BETAS=${ADAM_BETAS:-[0.9,0.999]}
MAX_DURATION=${MAX_DURATION:-6ep}
BATCH_SIZE=${BATCH_SIZE:-512}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
NUM_WORKERS=${NUM_WORKERS:-0}
SAVE_INTERVAL=${SAVE_INTERVAL:-100ba}
EVAL_INTERVAL=${EVAL_INTERVAL:-100ba}
EVAL_CHUNK_SIZE=${EVAL_CHUNK_SIZE:-null}  # blocks per evaluation forward; null: NUM_ANCHORS
# DFlash loss decay over a round: draft token k = 0..TOTAL_BLOCK_SIZE-1 gets weight
# exp(-k/gamma) (null = uniform). DeepSpec uses 4 for its blocks of 7; DFlash (App.
# A.1) 7/5/4 for 16/10/8.
if [[ -z "${LOSS_DECAY_GAMMA:-}" ]]; then
  case "${TOTAL_BLOCK_SIZE}" in
    7|8) LOSS_DECAY_GAMMA=4 ;;
    9|10) LOSS_DECAY_GAMMA=5 ;;
    15|16) LOSS_DECAY_GAMMA=7 ;;
    31|32) LOSS_DECAY_GAMMA=14 ;;
    *)
      echo "No DFlash gamma for TOTAL_BLOCK_SIZE=${TOTAL_BLOCK_SIZE}; set LOSS_DECAY_GAMMA (or null)." >&2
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
if [[ "${ANCHOR_SAMPLING}" == "random" ]]; then
  ANCHOR_TAG="anchors${NUM_ANCHORS}"
else
  ANCHOR_TAG="${ANCHOR_SAMPLING}blocks"
fi

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
RUN_NAME=${RUN_NAME:-tulu3_${MAX_SEQ_LEN}_seed_blockar_total${TOTAL_BLOCK_SIZE}_unit${UNIT_BLOCK_SIZE}_${MODEL_TAG}_dec${NUM_DRAFT_LAYERS}_${ANCHOR_TAG}_gamma${LOSS_DECAY_GAMMA}_lr${LR}_bsz${BATCH_SIZE}_${TIMESTAMP}}
if (( ${#RUN_NAME} > 128 )); then
  echo "RUN_NAME has ${#RUN_NAME} characters; W&B accepts at most 128." >&2
  exit 1
fi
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
  model.block_size="${TOTAL_BLOCK_SIZE}" \
  model.unit_block_size="${UNIT_BLOCK_SIZE}" \
  model.num_draft_layers="${NUM_DRAFT_LAYERS}" \
  model.target_layer_ids="${TARGET_LAYER_IDS}" \
  model.mask_token_id="${MASK_TOKEN_ID}" \
  model.anchor_sampling="${ANCHOR_SAMPLING}" \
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
  composer.trainer.save_interval="${SAVE_INTERVAL}" \
  composer.trainer.save_num_checkpoints_to_keep=1 \
  composer.lr_scheduler.t_warmup="${WARMUP_DURATION}" \
  composer.lr_scheduler.alpha_f="${ALPHA_F}" \
  composer.loggers.name="${RUN_NAME}" \
  train_dataloader.num_workers="${NUM_WORKERS}" \
  eval_dataloader.batch_size=1 \
  hydra.run.dir="${RUN_DIR}" \
  "$@"
