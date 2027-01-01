#!/bin/bash
# Train only the hidden-state predictor. For Jacobi self-refinement the defaults
# are Qwen3-4B, top five layers, block size 16 and a 512-wide causal branch.
#
# From scratch, JACOBI_STAGE=both runs clean regression in <RUN_NAME>_hidden
# followed by forward KL in <RUN_NAME>, initialized from the best hidden checkpoint.
# With INIT_CKPT=<run_dir or checkpoint> the default is JACOBI_STAGE=kl. Both
# old token-reading MLPs and matching Transformers can initialize a new branch.
# Set JACOBI_STAGE=hidden for clean regression only. TRANSFORMER_WIDTH=0 keeps
# the MLP. KL uses one pass with a clean prefix and a noisy suffix per block.
# The target, its top layers and its LM head stay frozen in both stages.
#
#   RUN_NAME=jacobi_dec5 bash bash_scripts/train_hidden_state_predictor.sh
#   INIT_CKPT=/path/to/old_jacobi RUN_NAME=jacobi_ft bash bash_scripts/train_hidden_state_predictor.sh
#   PREDICTOR_CKPT=/path/to/outputs/jacobi_ft bash bash_scripts/train_seed_tulu3_lora_jacobi_pred_hid_self_refine.sh
#
# CHOICE=chain and CHOICE=diffusion retain their original MLP regression paths
# (two top layers by default). Pass extra Hydra overrides to all invoked stages.
# Use the same RUN_NAME and settings to resume. Each stage has its own optimizer,
# checkpoint history and W&B run. The final checkpoint is under <RUN_NAME>.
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
CHOICE=${CHOICE:-jacobi}
INIT_CKPT=${INIT_CKPT:-}
BLOCK_SIZE=${BLOCK_SIZE:-16}
if [[ "${CHOICE}" == jacobi ]]; then
  N_DECODER_LAYERS=${N_DECODER_LAYERS:-5}
  TRANSFORMER_WIDTH=${TRANSFORMER_WIDTH:-512}
  if [[ -n "${INIT_CKPT}" ]]; then
    JACOBI_STAGE=${JACOBI_STAGE:-kl}
  else
    JACOBI_STAGE=${JACOBI_STAGE:-both}
  fi
  case "${JACOBI_STAGE}" in
    hidden|kl|both) ;;
    *) echo "JACOBI_STAGE must be hidden, kl or both." >&2; exit 1 ;;
  esac
else
  N_DECODER_LAYERS=${N_DECODER_LAYERS:-2}
  TRANSFORMER_WIDTH=0
  JACOBI_STAGE=hidden
fi
TRANSFORMER_HEADS=${TRANSFORMER_HEADS:-4}
TRANSFORMER_FFN_SIZE=${TRANSFORMER_FFN_SIZE:-1024}
FULLY_NOISED_PROB=${FULLY_NOISED_PROB:-0.25}
KL_CHUNK_SIZE=${KL_CHUNK_SIZE:-128}
KL_HIDDEN_WEIGHT=${KL_HIDDEN_WEIGHT:-0.0}  # optional clean-only SmoothL1
KL_LR=${KL_LR:-2e-4}
KL_MAX_DURATION=${KL_MAX_DURATION:-${MAX_DURATION:-4096ba}}
SMOOTH_L1_BETA=${SMOOTH_L1_BETA:-1.0}
LR=${LR:-2e-3}  # hidden stage
WARMUP_DURATION=${WARMUP_DURATION:-0.01dur}
ALPHA_F=${ALPHA_F:-0.0}  # cosine decay to ALPHA_F * LR
WEIGHT_DECAY=${WEIGHT_DECAY:-1e-5}
MAX_DURATION=${MAX_DURATION:-16384ba}  # hidden stage
BATCH_SIZE=${BATCH_SIZE:-16}  # sequences per optimizer step (all GPUs)
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}  # 1 = no padding (fastest; padding is trimmed per micro-batch)
NUM_WORKERS=${NUM_WORKERS:-0}
EVAL_INTERVAL=${EVAL_INTERVAL:-512ba}
SAVE_INTERVAL=${SAVE_INTERVAL:-512ba}
EVAL_SEQS=${EVAL_SEQS:-512}  # first EVAL_SEQS sequences of the eval split

case "${CHOICE}" in
  chain|diffusion|jacobi) ;;
  *) echo "CHOICE must be chain, diffusion, or jacobi." >&2; exit 1 ;;
esac
if [[ -n "${CHAIN:-}${DIFFUSION:-}" ]]; then
  echo "CHAIN and DIFFUSION were replaced by CHOICE=chain|diffusion|jacobi; unset them." >&2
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
MODE_TAG="_${CHOICE}"
if [[ "${CHOICE}" == jacobi ]]; then
  MODE_TAG="${MODE_TAG}_w${TRANSFORMER_WIDTH}_${JACOBI_STAGE}"
fi
if [[ -n "${INIT_CKPT}" ]]; then
  MODE_TAG="${MODE_TAG}_ft"
  if [[ -d "${INIT_CKPT}" ]]; then
    INIT_CKPT="${INIT_CKPT}/checkpoints/best-rank0.pt"
  fi
fi
RUN_LR=${LR}
if [[ "${JACOBI_STAGE}" != hidden ]]; then RUN_LR=${KL_LR}; fi
RUN_NAME=${RUN_NAME:-tulu3_${MAX_SEQ_LEN}_hidden_state_predictor${MODE_TAG}_block${BLOCK_SIZE}_${MODEL_TAG}_dec${N_DECODER_LAYERS}_rmsnorm_lr${RUN_LR}_bsz${BATCH_SIZE}_${TIMESTAMP}}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

train_predictor_stage() {
  local objective="$1" name="$2" init="$3" lr="$4" duration="$5"
  shift 5
  local dir="${OUTPUT_ROOT}/${name}"
  local -a init_args=()
  mkdir -p "${dir}"
  if [[ -f "${dir}/checkpoints/latest-rank0.pt" ]]; then
    # Only resume like-for-like runs. In particular, never compare a resumed
    # SmoothL1 best loss with KL or silently start a new branch mid-optimizer.
    "${PYTHON}" - "${dir}/config.yaml" "${objective}" "${TRANSFORMER_WIDTH}" "${TRANSFORMER_HEADS}" \
      "${TRANSFORMER_FFN_SIZE}" "${CHOICE}" "${MODEL_NAME_OR_PATH}" "${N_DECODER_LAYERS}" "${BLOCK_SIZE}" <<'PY_RESUME'
import sys, yaml
path, objective, width, heads, ffn_size, choice, target, depth, size = sys.argv[1:]
with open(path) as f:
    cfg = yaml.safe_load(f)["model"]
if (cfg.get("objective", "hidden") != objective or
    cfg.get("transformer_width", 0) != int(width) or
    (int(width) and cfg.get("transformer_heads") != int(heads)) or
    (int(width) and cfg.get("transformer_ffn_size") != int(ffn_size)) or
    cfg.get("choice", choice) != choice or cfg.get("pretrained_model_name_or_path") != target or
    cfg.get("num_draft_layers") != int(depth) or cfg.get("block_size") != int(size)):
    raise SystemExit(f"Settings differ from {path}. Resume with the original settings or use a new RUN_NAME.")
PY_RESUME
  elif [[ -n "${init}" ]]; then
    if [[ ! -f "${init}" ]]; then
      echo "Predictor checkpoint not found: ${init}" >&2
      exit 1
    fi
    init="$(realpath "${init}")"
    echo "${init}" > "${dir}/init_ckpt.txt"
    if [[ "${CHOICE}" == jacobi ]]; then
      init_args=(model.init_checkpoint="${init}")
    else
      init_args=(composer.trainer.load_path="${init}" composer.trainer.load_weights_only=true)
    fi
  fi
  echo "[predictor] ${objective} stage -> ${dir}"
  composer -n "${NUM_VISIBLE_DEVICES}" scripts/train.py \
    run_name="${name}" \
    pretrained_model_name_or_path="${MODEL_NAME_OR_PATH}" \
    train_dataset.dataset_path="${DISTILL_DATA_ROOT}/train_preprocessed" \
    eval_dataset.dataset_path="${DISTILL_DATA_ROOT}/eval_preprocessed" \
    max_seq_length="${MAX_SEQ_LEN}" \
    model=hidden_state_predictor \
    model.num_draft_layers="${N_DECODER_LAYERS}" \
    model.block_size="${BLOCK_SIZE}" \
    model.smooth_l1_beta="${SMOOTH_L1_BETA}" \
    model.choice="${CHOICE}" \
    model.objective="${objective}" \
    model.transformer_width="${TRANSFORMER_WIDTH}" \
    model.transformer_heads="${TRANSFORMER_HEADS}" \
    model.transformer_ffn_size="${TRANSFORMER_FFN_SIZE}" \
    model.fully_noised_prob="${FULLY_NOISED_PROB}" \
    model.kl_chunk_size="${KL_CHUNK_SIZE}" \
    model.kl_hidden_weight="${KL_HIDDEN_WEIGHT}" \
    model.train_on_context=false \
    training.global_batch_size="${BATCH_SIZE}" \
    training.grad_accum="$(( BATCH_SIZE / NUM_VISIBLE_DEVICES / MICRO_BATCH_SIZE ))" \
    composer.optimizer.lr="${lr}" \
    composer.optimizer.weight_decay="${WEIGHT_DECAY}" \
    composer.trainer.precision=amp_bf16 \
    composer.trainer.max_duration="${duration}" \
    composer.trainer.eval_interval="${EVAL_INTERVAL}" \
    composer.trainer.eval_subset_num_batches="$(( EVAL_SEQS / NUM_VISIBLE_DEVICES ))" \
    composer.trainer.save_interval="${SAVE_INTERVAL}" \
    composer.trainer.save_num_checkpoints_to_keep=1 \
    composer.lr_scheduler.t_warmup="${WARMUP_DURATION}" \
    composer.lr_scheduler.alpha_f="${ALPHA_F}" \
    composer.loggers.name="${name}" \
    train_dataloader.num_workers="${NUM_WORKERS}" \
    eval_dataloader.batch_size=1 \
    hydra.run.dir="${dir}" \
    "${init_args[@]}" \
    "$@"
}

if [[ "${JACOBI_STAGE}" == both && ! -f "${OUTPUT_ROOT}/${RUN_NAME}/checkpoints/latest-rank0.pt" ]]; then
  train_predictor_stage hidden "${RUN_NAME}_hidden" "${INIT_CKPT}" "${LR}" "${MAX_DURATION}" "$@"
  INIT_CKPT="${OUTPUT_ROOT}/${RUN_NAME}_hidden/checkpoints/best-rank0.pt"
fi
if [[ "${JACOBI_STAGE}" == hidden ]]; then
  train_predictor_stage hidden "${RUN_NAME}" "${INIT_CKPT}" "${LR}" "${MAX_DURATION}" "$@"
else
  train_predictor_stage kl "${RUN_NAME}" "${INIT_CKPT}" "${KL_LR}" "${KL_MAX_DURATION}" "$@"
fi
echo "[predictor] PREDICTOR_CKPT=${OUTPUT_ROOT}/${RUN_NAME}"
