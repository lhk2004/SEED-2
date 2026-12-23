#!/bin/bash
# bash_scripts/run_train_seed_tulu3_lora.sh with predicted drafter inputs
# (src/models/seed_pred_hid.py): the drafter reads the hidden states that a
# pretrained hidden-state predictor z = W2 SiLU(W1 [RMSNorm(e) || RMSNorm(h)])
# predicts for its input tokens, instead of their raw token embeddings:
#   first draft step: z_0 = P(e(anchor), target's layer-(L - N) state of the last verified token)
#   later steps:      z_k = P(e(k-th token after the anchor), z_{k-1})
# Training builds the same chain in every block of BLOCK_SIZE drafter positions.
# Everything else (LoRA drafter, data, hyperparameters) is as in
# run_train_seed_tulu3_lora.sh.
#
# TRAIN_PREDICTOR=1 (default) trains W1 and W2 together with the LoRA weights:
# the drafter's next-token loss backpropagates through the chain, with the same
# optimizer settings (LR etc.) for both. TRAIN_PREDICTOR=0 keeps the predictor
# frozen and trains the LoRA weights only.
#
# The predictor must be pretrained for the same target and N_DECODER_LAYERS, with
# bash_scripts/train_hidden_state_predictor.sh; PREDICTOR_CKPT is its run
# directory (then checkpoints/best-rank0.pt is used) or a checkpoint file;
# predictors trained with constant input scales instead of RMSNorm (run names with
# "_ch<scale>") work too, and keep their constants. Its
# weights are copied into the run directory (predictor.pt) when a run starts, so
# later changes to PREDICTOR_CKPT do not affect the run, its resumption, or
# evaluation. With TRAIN_PREDICTOR=1, predictor.pt is only the starting point;
# the trained predictor is in the run's checkpoints, with the LoRA weights.
#
# Usage (any GPU count; BATCH_SIZE must be divisible by it):
#   CUDA_VISIBLE_DEVICES=2 bash bash_scripts/run_train_seed_tulu3_lora_pred_hid.sh
# Override any variable below from the environment; extra arguments go to Hydra.
# Rerunning with the same RUN_NAME resumes from the run's latest checkpoint.
# Evaluate on MATH-500 with bash_scripts/evaluate_math500_lora_pred_hid.sh.
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."
source setup_env.sh
set -u

PYTHON=${PYTHON:-python}
MODEL_NAME_OR_PATH=${MODEL_NAME_OR_PATH:-Qwen/Qwen3-4B}
MAX_SEQ_LEN=${MAX_SEQ_LEN:-4096}
DISTILL_DATA_ROOT=${DISTILL_DATA_ROOT:-/data/shared_data/hankun/datasets/tulu3_qwen3_4b_selfdistill_maxlen${MAX_SEQ_LEN}}
DISTILL_FILE_STEM=${DISTILL_FILE_STEM:-tulu3_qwen3_4b}
DISTILL_RAW_FILE=${DISTILL_RAW_FILE:-${DISTILL_DATA_ROOT}/${DISTILL_FILE_STEM}.jsonl}
DISTILL_TOKENIZER_NAME_OR_PATH=${DISTILL_TOKENIZER_NAME_OR_PATH:-Qwen/Qwen3-4B}
OUTPUT_ROOT=${OUTPUT_ROOT:-/data/shared_data/hankun/outputs}
PREDICTOR_CKPT=${PREDICTOR_CKPT:-/data/shared_data/hankun/outputs/tulu3_4096_hidden_state_predictor_chain_block16_4b_dec2_ch0.22_lr2e-3_bsz16_20261221_113132/checkpoints/best-rank0.pt}
TRAIN_PREDICTOR=${TRAIN_PREDICTOR:-1}  # 1: train the predictor with the LoRA weights. 0: keep it frozen
BLOCK_SIZE=${BLOCK_SIZE:-16}
N_DECODER_LAYERS=${N_DECODER_LAYERS:-2}  # must equal the predictor's
LORA_RANK=${LORA_RANK:-512}
LORA_ALPHA=${LORA_ALPHA:-1024}
LORA_DROPOUT=${LORA_DROPOUT:-0.0}
LR=${LR:-2e-4}
WARMUP_DURATION=${WARMUP_DURATION:-0.01dur}
ALPHA_F=${ALPHA_F:-0.5}
MAX_DURATION=${MAX_DURATION:-6ep}
BATCH_SIZE=${BATCH_SIZE:-32}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
NUM_WORKERS=${NUM_WORKERS:-0}
SAVE_INTERVAL=${SAVE_INTERVAL:-1000ba}
EVAL_INTERVAL=${EVAL_INTERVAL:-1000ba}
# Sequences per evaluation: the first EVAL_SEQS of the eval split, or -1 for
# all 8,946 (as run_train_seed_tulu3_lora.sh; ~2 h per evaluation on one L40S).
EVAL_SEQS=${EVAL_SEQS:-512}

case "${TRAIN_PREDICTOR}" in
  1) TRAIN_PREDICTOR_ARG=true; MODE_TAG="_joint" ;;
  0) TRAIN_PREDICTOR_ARG=false; MODE_TAG="" ;;
  *) echo "TRAIN_PREDICTOR must be 0 or 1." >&2; exit 1 ;;
esac
if [[ -d "${PREDICTOR_CKPT}" ]]; then
  PREDICTOR_CKPT="${PREDICTOR_CKPT}/checkpoints/best-rank0.pt"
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
if (( MAX_SEQ_LEN % BLOCK_SIZE != 0 )); then
  echo "MAX_SEQ_LEN must be divisible by BLOCK_SIZE." >&2
  exit 1
fi
if (( EVAL_SEQS == -1 )); then
  EVAL_BATCHES=-1
elif (( EVAL_SEQS < NUM_VISIBLE_DEVICES || EVAL_SEQS % NUM_VISIBLE_DEVICES != 0 )); then
  echo "EVAL_SEQS must be -1 or divisible by NUM_VISIBLE_DEVICES." >&2
  exit 1
else
  EVAL_BATCHES=$(( EVAL_SEQS / NUM_VISIBLE_DEVICES ))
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

# set model tag if "1.7B" or "4B" is in the model name
if [[ "${MODEL_NAME_OR_PATH}" == *"1.7B"* ]]; then
  MODEL_TAG="1.7b"
elif [[ "${MODEL_NAME_OR_PATH}" == *"4B"* ]]; then
  MODEL_TAG="4b"
elif [[ "${MODEL_NAME_OR_PATH}" == *"8B"* ]]; then
  MODEL_TAG="8b"
else
  MODEL_TAG="unknown"
fi

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
RUN_NAME=${RUN_NAME:-tulu3_${MAX_SEQ_LEN}_seed_lora_predhid${MODE_TAG}_block${BLOCK_SIZE}_${MODEL_TAG}_dec${N_DECODER_LAYERS}_rank${LORA_RANK}_lr${LR}_bsz${BATCH_SIZE}_${TIMESTAMP}}
RUN_DIR="${OUTPUT_ROOT}/${RUN_NAME}"
mkdir -p "${RUN_DIR}"

# The run's own copy of the predictor (kept when the run resumes).
if [[ ! -f "${RUN_DIR}/predictor.pt" ]]; then
  "${PYTHON}" - "${PREDICTOR_CKPT}" "${RUN_DIR}/predictor.pt" "${MODEL_NAME_OR_PATH}" "${N_DECODER_LAYERS}" <<'PY_EXPORT'
import sys
from src.models.hidden_state_predictor import export_hidden_state_predictor, hidden_state_predictor_config
source, output, model, num_layers = sys.argv[1:]
config = hidden_state_predictor_config(source)
if config is None:
    raise SystemExit(f"No config.yaml for predictor {source}; expected <run_dir>/checkpoints/<file>.")
if config["pretrained_model_name_or_path"] != model or config["num_draft_layers"] != int(num_layers):
    raise SystemExit(
        f"Predictor {source} is for {config['pretrained_model_name_or_path']} with "
        f"num_draft_layers={config['num_draft_layers']}, not {model} with {num_layers}."
    )
if not config.get("chain", False):
    print("WARNING: the predictor was not trained in chain mode (CHAIN=1); its chained "
          "predictions diverge after a few draft steps.", file=sys.stderr)
export_hidden_state_predictor(source, output)
print(f"[predictor] {source} -> {output}")
PY_EXPORT
else
  echo "[predictor] Reusing ${RUN_DIR}/predictor.pt"
fi

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Trainable: the drafter's LoRA parameters and, with TRAIN_PREDICTOR=1, the
# predictor's W1 and W2. The target model is frozen.
composer -n "${NUM_VISIBLE_DEVICES}" scripts/train.py \
  run_name="${RUN_NAME}" \
  pretrained_model_name_or_path="${MODEL_NAME_OR_PATH}" \
  train_dataset.dataset_path="${DISTILL_DATA_ROOT}/train_preprocessed" \
  eval_dataset.dataset_path="${DISTILL_DATA_ROOT}/eval_preprocessed" \
  max_seq_length="${MAX_SEQ_LEN}" \
  model=seed_pred_hid \
  model.predictor_checkpoint="${RUN_DIR}/predictor.pt" \
  model.train_predictor="${TRAIN_PREDICTOR_ARG}" \
  model.block_size="${BLOCK_SIZE}" \
  model.num_draft_layers="${N_DECODER_LAYERS}" \
  model.lora_rank="${LORA_RANK}" \
  model.lora_alpha="${LORA_ALPHA}" \
  model.lora_dropout="${LORA_DROPOUT}" \
  model.train_on_context=false \
  training.global_batch_size="${BATCH_SIZE}" \
  training.grad_accum="$(( BATCH_SIZE / NUM_VISIBLE_DEVICES / MICRO_BATCH_SIZE ))" \
  composer.optimizer.lr="${LR}" \
  composer.trainer.precision=amp_bf16 \
  composer.trainer.max_duration="${MAX_DURATION}" \
  composer.trainer.eval_interval="${EVAL_INTERVAL}" \
  composer.trainer.eval_subset_num_batches="${EVAL_BATCHES}" \
  composer.trainer.save_interval="${SAVE_INTERVAL}" \
  composer.trainer.save_num_checkpoints_to_keep=1 \
  composer.lr_scheduler.t_warmup="${WARMUP_DURATION}" \
  composer.lr_scheduler.alpha_f="${ALPHA_F}" \
  composer.loggers.name="${RUN_NAME}" \
  train_dataloader.num_workers="${NUM_WORKERS}" \
  eval_dataloader.batch_size=1 \
  hydra.run.dir="${RUN_DIR}" \
  "$@"
