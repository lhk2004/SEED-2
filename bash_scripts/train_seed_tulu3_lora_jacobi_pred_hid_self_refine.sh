#!/bin/bash
# bash_scripts/train_seed_tulu3_lora_jacobi_pred_hid.sh with self-refinement: the drafter
# runs NUM_STEPS times on every block and learns to correct its own draft
# (src/models/seed_diffusion_pred_hid.py).
#
#   NUM_STEPS=1  draft the block once: exactly train_seed_tulu3_lora_jacobi_pred_hid.sh.
#   NUM_STEPS=2  (default) draft it, then revise the draft once; 3, 4, ...: more revisions.
#
# Step 1 reads the states z_0, ..., z_(BLOCK_SIZE-1) that the hidden-state predictor gives
# for the block before any of its tokens is known. Every later step reads the tokens
# d_1, d_2, ... drafted by the step before, also through the predictor, never as raw
# embeddings:
#   z_k <- W2 SiLU(W1 [RMSNorm(e(d_k)) || RMSNorm(z_(k-1))] + p_0),  k = 1, ..., BLOCK_SIZE - 1,
# all k at once, with z_(k-1) from the step before (z_0, the last verified token's, stays).
# In a revision, a position reads the old draft only up to its own input token (causal
# attention), so it predicts the next token again rather than editing its old guess, and
# NUM_STEPS=s makes at least the first s draft tokens those the drafter would give one
# token at a time.
#
# Training runs the same steps on every block. Each step predicts the true next tokens
# from the previous step's own (greedy) draft; the loss is the mean over the steps. There
# are no new parameters: all steps share the LoRA weights and the predictor.
#
# W&B: eval/AcceptedTokensPerPass is for the last draft (the one that is verified),
# eval/AcceptedTokensStep1, ... for the drafts before it, so their difference is what
# the revisions add. eval/loss and train/loss are means over the steps, so do not
# compare them between different NUM_STEPS.
#
# The predictor is the one for NUM_STEPS=1: pretrained with CHOICE=jacobi (or diffusion, the
# same predictor) for the same target and N_DECODER_LAYERS, and a BLOCK_SIZE at least as large:
#   CHOICE=jacobi CUDA_VISIBLE_DEVICES=0,1,2,3 bash bash_scripts/train_hidden_state_predictor.sh
# PREDICTOR_CKPT is its run directory (then checkpoints/best-rank0.pt is used) or a
# checkpoint file; it is copied into the run directory (predictor.pt) when a run starts.
# TRAIN_PREDICTOR=1 (default) trains it together with the LoRA weights, 0 keeps it frozen.
# Keep 1 for NUM_STEPS > 1: in its own training the predictor never read predicted states
# z_(k-1), as it does in a revision.
#
# Usage (any GPU count; BATCH_SIZE must be divisible by it):
#   NUM_STEPS=2 PREDICTOR_CKPT=<predictor run_dir> CUDA_VISIBLE_DEVICES=2 \
#     bash bash_scripts/train_seed_tulu3_lora_jacobi_pred_hid_self_refine.sh
# Override any variable below from the environment; extra arguments go to Hydra.
# Rerunning with the same RUN_NAME (and NUM_STEPS) resumes from the run's latest checkpoint.
# Evaluate on MATH-500 with the script for NUM_STEPS=1, which uses the run's NUM_STEPS
# (or the one it is given):
#   MODEL_PATH=<run_dir> bash bash_scripts/evaluate_math500_lora_jacobi_pred_hid.sh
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
PREDICTOR_CKPT=${PREDICTOR_CKPT:-}  # required for a new run: a CHOICE=jacobi (or diffusion) predictor (run directory or checkpoint)
TRAIN_PREDICTOR=${TRAIN_PREDICTOR:-1}  # 1: train the predictor with the LoRA weights. 0: keep it frozen
NUM_STEPS=${NUM_STEPS:-2}  # drafter passes per block: 1 = no refinement, 2 = one revision, ...
BLOCK_SIZE=${BLOCK_SIZE:-16}  # positions per block (drafts BLOCK_SIZE tokens); at most the predictor's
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
# all 8,946.
EVAL_SEQS=${EVAL_SEQS:-512}
# DFlash loss decay: draft token k of a block gets weight exp(-(k-1)/gamma) (null = uniform).
# DFlash (App. A.1) uses gamma 7/5/4 for its blocks of 16/10/8, which draft 15/9/7 tokens;
# a block here drafts BLOCK_SIZE tokens, so either reading of "block size" gives the same gamma.
if [[ -z "${LOSS_DECAY_GAMMA:-}" ]]; then
  case "${BLOCK_SIZE}" in
    7|8) LOSS_DECAY_GAMMA=4 ;;
    9|10) LOSS_DECAY_GAMMA=5 ;;
    15|16) LOSS_DECAY_GAMMA=7 ;;
    *)
      echo "No DFlash gamma for BLOCK_SIZE=${BLOCK_SIZE}; set LOSS_DECAY_GAMMA (or null)." >&2
      exit 1
      ;;
  esac
fi

case "${TRAIN_PREDICTOR}" in
  1) TRAIN_PREDICTOR_ARG=true; MODE_TAG="_joint" ;;
  0) TRAIN_PREDICTOR_ARG=false; MODE_TAG="" ;;
  *) echo "TRAIN_PREDICTOR must be 0 or 1." >&2; exit 1 ;;
esac
if [[ ! "${NUM_STEPS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "NUM_STEPS must be a positive integer." >&2
  exit 1
fi
if (( NUM_STEPS > 1 )); then
  MODE_TAG="${MODE_TAG}_refine${NUM_STEPS}"
fi
if [[ -d "${PREDICTOR_CKPT}" ]]; then
  PREDICTOR_CKPT="${PREDICTOR_CKPT}/checkpoints/best-rank0.pt"
fi
# A resumed run (RUN_NAME of an existing one) uses its own copy.
if [[ ! -f "${PREDICTOR_CKPT}" && ! -f "${OUTPUT_ROOT}/${RUN_NAME:-}/predictor.pt" ]]; then
  echo "PREDICTOR_CKPT not found: '${PREDICTOR_CKPT}'. Set it to a predictor trained with CHOICE=jacobi or diffusion (bash_scripts/train_hidden_state_predictor.sh)." >&2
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
RUN_NAME=${RUN_NAME:-tulu3_${MAX_SEQ_LEN}_seed_lora_jacobi_predhid${MODE_TAG}_block${BLOCK_SIZE}_${MODEL_TAG}_dec${N_DECODER_LAYERS}_rank${LORA_RANK}_gamma${LOSS_DECAY_GAMMA}_lr${LR}_bsz${BATCH_SIZE}_${TIMESTAMP}}
RUN_DIR="${OUTPUT_ROOT}/${RUN_NAME}"
mkdir -p "${RUN_DIR}"

# The run's own copy of the predictor (kept when the run resumes).
if [[ ! -f "${RUN_DIR}/predictor.pt" ]]; then
  "${PYTHON}" - "${PREDICTOR_CKPT}" "${RUN_DIR}/predictor.pt" "${MODEL_NAME_OR_PATH}" "${N_DECODER_LAYERS}" "${BLOCK_SIZE}" <<'PY_EXPORT'
import sys
from src.models.hidden_state_predictor import export_hidden_state_predictor, hidden_state_predictor_config
source, output, model, num_layers, block_size = sys.argv[1:]
config = hidden_state_predictor_config(source)
if config is None:
    raise SystemExit(f"No config.yaml for predictor {source}; expected <run_dir>/checkpoints/<file>.")
if config["pretrained_model_name_or_path"] != model or config["num_draft_layers"] != int(num_layers):
    raise SystemExit(
        f"Predictor {source} is for {config['pretrained_model_name_or_path']} with "
        f"num_draft_layers={config['num_draft_layers']}, not {model} with {num_layers}."
    )
if config["choice"] not in ("diffusion", "jacobi"):
    raise SystemExit(
        f"Predictor {source} was trained with CHOICE={config['choice']}, not for one-pass "
        "drafting; train one with CHOICE=jacobi or diffusion "
        "(bash_scripts/train_hidden_state_predictor.sh)."
    )
if config["block_size"] < int(block_size):
    raise SystemExit(
        f"Predictor {source} was trained for blocks of {config['block_size']} positions, "
        f"fewer than BLOCK_SIZE={block_size}."
    )
export_hidden_state_predictor(source, output)
print(f"[predictor] {source} -> {output}")
PY_EXPORT
else
  echo "[predictor] Reusing ${RUN_DIR}/predictor.pt"
fi

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Trainable: the drafter's LoRA parameters and, with TRAIN_PREDICTOR=1, the
# predictor. The target model is frozen.
composer -n "${NUM_VISIBLE_DEVICES}" scripts/train.py \
  run_name="${RUN_NAME}" \
  pretrained_model_name_or_path="${MODEL_NAME_OR_PATH}" \
  train_dataset.dataset_path="${DISTILL_DATA_ROOT}/train_preprocessed" \
  eval_dataset.dataset_path="${DISTILL_DATA_ROOT}/eval_preprocessed" \
  max_seq_length="${MAX_SEQ_LEN}" \
  model=seed_jacobi_pred_hid \
  model.predictor_checkpoint="${RUN_DIR}/predictor.pt" \
  model.train_predictor="${TRAIN_PREDICTOR_ARG}" \
  model.num_steps="${NUM_STEPS}" \
  model.block_size="${BLOCK_SIZE}" \
  model.num_draft_layers="${N_DECODER_LAYERS}" \
  model.lora_rank="${LORA_RANK}" \
  model.lora_alpha="${LORA_ALPHA}" \
  model.lora_dropout="${LORA_DROPOUT}" \
  model.train_on_context=false \
  model.loss_decay_gamma="${LOSS_DECAY_GAMMA}" \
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
