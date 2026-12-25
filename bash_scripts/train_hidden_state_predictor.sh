#!/bin/bash
# Train the hidden-state predictor z = W2 SiLU(W1 [RMSNorm(e) || RMSNorm(h)]) of
# src/models/hidden_state_predictor.py on the self-distilled Tulu3 data.
#
# For each input token x_i of the drafter, z predicts the output of target layer
# L - N_DECODER_LAYERS (the encoder's last layer) at x_i, from the embedding e
# of x_i and the encoder's output h at the last context token. Training is
# online: every batch runs through the frozen target's first
# L - N_DECODER_LAYERS layers, whose outputs are the targets of a SmoothL1 loss.
# Only W1 and W2 are trained (and checkpointed).
#
# Usage (any GPU count; BATCH_SIZE must be divisible by it):
#   CUDA_VISIBLE_DEVICES=0,1,2,3 bash bash_scripts/train_single_hidden_state_predictor.sh
# Override any variable below from the environment, e.g.
# MODEL_NAME_OR_PATH=Qwen/Qwen3-8B or N_DECODER_LAYERS=2; extra arguments are passed
# to Hydra. Rerunning with the same RUN_NAME resumes from the run's latest checkpoint.
# Speed with one L40S: ~10 sequences/s for Qwen3-8B (encoder = first 31 layers),
# ~17 for Qwen3-4B.
#
# Chain mode (CHAIN=1), for the drafter of run_train_seed_tulu3_lora_pred_hid.sh:
# there, only the first draft step's context h is a true encoder output; every
# later step's h is the predictor's own previous output. A predictor trained
# only on true contexts (CHAIN=0) diverges after ~6 chained steps; CHAIN=1
# trains the chain itself (BLOCK_SIZE steps from every start, backpropagating
# through it). Fine-tune a CHAIN=0 predictor this way with INIT_CKPT, e.g.
#   CHAIN=1 INIT_CKPT=<run_dir>/checkpoints/best-rank0.pt MAX_DURATION=2048ba \
#     CUDA_VISIBLE_DEVICES=2 bash bash_scripts/train_single_hidden_state_predictor.sh
#
# Diffusion mode (DIFFUSION=1), for the drafter of
# run_train_seed_tulu3_lora_diffusion_pred_hid.sh: that drafter fills a whole block
# in one pass, so the predictor must give all BLOCK_SIZE states before any token
# after the first (the anchor) is known. CHAIN=0 is not enough: it reads the true
# token x_{s+k} at offset k, which is unknown while drafting, and for [MASK]s in its
# place it would return the same state at every offset. DIFFUSION=1 instead trains
#   z_k = W2 SiLU(W1 [RMSNorm(e(x_s)) || RMSNorm(h)] + p_k),  k = 0, ..., BLOCK_SIZE - 1,
# with a learned vector p_k per offset, on the same targets. Its loss is not
# comparable with that of CHAIN=0/1, which see the true tokens. It implies CHAIN=0,
# and INIT_CKPT must be another DIFFUSION=1 predictor with the same BLOCK_SIZE.
#   DIFFUSION=1 CUDA_VISIBLE_DEVICES=0,1,2,3 bash bash_scripts/train_hidden_state_predictor.sh
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."
source setup_env.sh
set -u

PYTHON=${PYTHON:-python}
MODEL_NAME_OR_PATH=${MODEL_NAME_OR_PATH:-Qwen/Qwen3-4B}
if [[ "${MODEL_NAME_OR_PATH}" == *"1.7B"* ]]; then
  MODEL_TAG="1.7b"
elif [[ "${MODEL_NAME_OR_PATH}" == *"4B"* ]]; then
  MODEL_TAG="4b"
elif [[ "${MODEL_NAME_OR_PATH}" == *"8B"* ]]; then
  MODEL_TAG="8b"
else
  MODEL_TAG="unknown"
fi
MAX_SEQ_LEN=${MAX_SEQ_LEN:-4096}
# Tulu3 prompts with the target's own (self-distilled) responses; prepared for Qwen3-4B and Qwen3-8B.
DISTILL_DATA_ROOT=${DISTILL_DATA_ROOT:-/data/shared_data/hankun/datasets/tulu3_qwen3_${MODEL_TAG}_selfdistill_maxlen${MAX_SEQ_LEN}}
DISTILL_FILE_STEM=${DISTILL_FILE_STEM:-tulu3_qwen3_${MODEL_TAG}}
DISTILL_RAW_FILE=${DISTILL_RAW_FILE:-${DISTILL_DATA_ROOT}/${DISTILL_FILE_STEM}.jsonl}
DISTILL_TOKENIZER_NAME_OR_PATH=${DISTILL_TOKENIZER_NAME_OR_PATH:-${MODEL_NAME_OR_PATH}}
OUTPUT_ROOT=${OUTPUT_ROOT:-/data/shared_data/hankun/outputs}
N_DECODER_LAYERS=${N_DECODER_LAYERS:-2}  # ground truth: output of target layer L - N_DECODER_LAYERS
DIFFUSION=${DIFFUSION:-0}  # 1: train a predictor for diffusion drafting (all states of a block from its first token)
CHAIN=${CHAIN:-$(( DIFFUSION == 1 ? 0 : 1 ))}  # 1: train chained predictions (best for AR drafting). 0: train all predictions based on the last context token's target hidden state
INIT_CKPT=${INIT_CKPT:-}  # optional predictor checkpoint to start from (weights only)
BLOCK_SIZE=${BLOCK_SIZE:-16}

SMOOTH_L1_BETA=${SMOOTH_L1_BETA:-1.0}
LR=${LR:-2e-3}  # best at batch 16 (scale it with BATCH_SIZE) in sweeps with constant input scales, before RMSNorm
WARMUP_DURATION=${WARMUP_DURATION:-0.01dur}
ALPHA_F=${ALPHA_F:-0.0}  # cosine decay to ALPHA_F * LR
WEIGHT_DECAY=${WEIGHT_DECAY:-1e-5}
MAX_DURATION=${MAX_DURATION:-16384ba}  # optimizer steps: 8192 x 16 = 131k sequences (~15% of the data)
BATCH_SIZE=${BATCH_SIZE:-16}  # sequences per optimizer step (all GPUs)
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}  # 1 = no padding (fastest; padding is trimmed per micro-batch)
NUM_WORKERS=${NUM_WORKERS:-0}
EVAL_INTERVAL=${EVAL_INTERVAL:-512ba}
SAVE_INTERVAL=${SAVE_INTERVAL:-512ba}
EVAL_SEQS=${EVAL_SEQS:-512}  # first EVAL_SEQS sequences of the eval split

if [[ "${DIFFUSION}" == 1 && "${CHAIN}" == 1 ]]; then
  echo "DIFFUSION=1 and CHAIN=1 are different modes; set only one." >&2
  exit 1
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
if (( EVAL_SEQS < NUM_VISIBLE_DEVICES || EVAL_SEQS % NUM_VISIBLE_DEVICES != 0 )); then
  echo "EVAL_SEQS must be divisible by NUM_VISIBLE_DEVICES." >&2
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

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
MODE_TAG=""
CHAIN_ARG=false
if [[ "${CHAIN}" == 1 ]]; then
  MODE_TAG="_chain"
  CHAIN_ARG=true
fi
DIFFUSION_ARG=false
if [[ "${DIFFUSION}" == 1 ]]; then
  MODE_TAG="_diffusion"
  DIFFUSION_ARG=true
fi
INIT_ARGS=()
if [[ -n "${INIT_CKPT}" ]]; then
  if [[ ! -f "${INIT_CKPT}" ]]; then
    echo "INIT_CKPT not found: ${INIT_CKPT}" >&2
    exit 1
  fi
  MODE_TAG="${MODE_TAG}_ft"
  # Used only when the run has no checkpoint of its own yet (autoresume wins).
  INIT_ARGS=(composer.trainer.load_path="${INIT_CKPT}" composer.trainer.load_weights_only=true)
fi
RUN_NAME=${RUN_NAME:-tulu3_${MAX_SEQ_LEN}_hidden_state_predictor${MODE_TAG}_block${BLOCK_SIZE}_${MODEL_TAG}_dec${N_DECODER_LAYERS}_rmsnorm_lr${LR}_bsz${BATCH_SIZE}_${TIMESTAMP}}
RUN_DIR="${OUTPUT_ROOT}/${RUN_NAME}"
mkdir -p "${RUN_DIR}"
if [[ -n "${INIT_CKPT}" ]]; then
  echo "${INIT_CKPT}" > "${RUN_DIR}/init_ckpt.txt"
fi

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Checkpoints hold only the predictor (the frozen encoder is not part of the
# model's state); checkpoints/best-rank0.pt has the lowest eval loss.
composer -n "${NUM_VISIBLE_DEVICES}" scripts/train.py \
  run_name="${RUN_NAME}" \
  pretrained_model_name_or_path="${MODEL_NAME_OR_PATH}" \
  train_dataset.dataset_path="${DISTILL_DATA_ROOT}/train_preprocessed" \
  eval_dataset.dataset_path="${DISTILL_DATA_ROOT}/eval_preprocessed" \
  max_seq_length="${MAX_SEQ_LEN}" \
  model=hidden_state_predictor \
  model.num_draft_layers="${N_DECODER_LAYERS}" \
  model.block_size="${BLOCK_SIZE}" \
  model.smooth_l1_beta="${SMOOTH_L1_BETA}" \
  model.chain="${CHAIN_ARG}" \
  model.diffusion="${DIFFUSION_ARG}" \
  model.train_on_context=false \
  training.global_batch_size="${BATCH_SIZE}" \
  training.grad_accum="$(( BATCH_SIZE / NUM_VISIBLE_DEVICES / MICRO_BATCH_SIZE ))" \
  composer.optimizer.lr="${LR}" \
  composer.optimizer.weight_decay="${WEIGHT_DECAY}" \
  composer.trainer.precision=amp_bf16 \
  composer.trainer.max_duration="${MAX_DURATION}" \
  composer.trainer.eval_interval="${EVAL_INTERVAL}" \
  composer.trainer.eval_subset_num_batches="$(( EVAL_SEQS / NUM_VISIBLE_DEVICES ))" \
  composer.trainer.save_interval="${SAVE_INTERVAL}" \
  composer.trainer.save_num_checkpoints_to_keep=1 \
  composer.lr_scheduler.t_warmup="${WARMUP_DURATION}" \
  composer.lr_scheduler.alpha_f="${ALPHA_F}" \
  composer.loggers.name="${RUN_NAME}" \
  train_dataloader.num_workers="${NUM_WORKERS}" \
  eval_dataloader.batch_size=1 \
  hydra.run.dir="${RUN_DIR}" \
  "${INIT_ARGS[@]}" \
  "$@"
