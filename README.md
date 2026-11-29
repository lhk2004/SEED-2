# SEED-2

Speculative decoding with a block drafter on top of a frozen target LLM. The
target (verifier) is an unmodified pretrained causal LM. SEED's drafter, its
training, and its decoding are currently those of DeepSpec's DFlash
([deepseek-ai/DeepSpec](https://github.com/deepseek-ai/DeepSpec) at commit
005e03b, i.e. DSpark without its Markov and confidence heads):

- The drafter fills a block `[last verified token, [MASK] x 6]` in one forward
  pass. Each position predicts the token after it, so a block of 7 drafts 7 tokens.
- It has 5 freshly initialized decoder layers that read the hidden states of
  target layers `[1, 9, 17, 25, 33]` (Qwen3-4B/8B), and it shares the target's
  frozen embeddings and LM head.
- Training: the frozen target runs once per sequence. Up to 512 random anchors
  among the response tokens each start a block that sees the target features
  before the anchor (`ANCHOR_SAMPLING=fixed`: non-overlapping blocks at every 7th
  position). The loss is cross-entropy with weight exp(-k/4) on draft token k.
- Decoding is DeepSpec's loop, shared with the DSpark/DFlash baselines.

Only the drafter is trained and saved. An autoregressive (AR) baseline and the
EAGLE-3, DFlash, and DSpark speculative decoding baselines are included for
comparison.

## Layout

```
bash_scripts/   entry points (see below)
configs/        Hydra configs: train.yaml, eval.yaml, model/, task/
scripts/        train.py, eval.py, data/ (dataset generation + tokenization)
src/
  models/       seed.py (SEED, Drafter), ar.py, common.py,
                speculative.py (outputs, statistics, DeepSpec's decoding loop),
                baselines.py (EAGLE-3, DFlash, DSpark, evaluated like SEED),
                dspark_drafter.py (port of DeepSpec's drafter)
  data.py       tokenized datasets, the padding collator, micro-batch trimming
  training.py   Composer wrapper, metrics, best-checkpoint callback
  checkpoint.py loading trained runs
  evaluation/   lm-eval-harness adapter, GSM8K / MATH-500 answer scoring
```

## Setup

```bash
conda env create -f environment.yml  # creates seed-env
source setup_env.sh                  # activates it and sets PYTHONPATH / HF_HOME
# EAGLE-3 baseline only (--no-deps: its setup.py pins torch 2.0 / transformers 4.46)
pip install --no-deps "git+https://github.com/SafeAILab/EAGLE.git@cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b"
```

## Scripts

All scripts can be run from any directory and are configured with environment
variables (see the top of each script); extra Hydra overrides can be appended.

| Script | Purpose |
| --- | --- |
| `generate_tulu3_selfdistill_advanced.sh` | Self-distill Tulu 3 responses with vLLM |
| `run_train_seed_tulu3.sh` | Tokenize the distilled data (if needed) and train the SEED drafter (DeepSpec's DFlash recipe) |
| `evaluate_math500_seed.sh` | Evaluate a SEED run (`MODEL_PATH=<run dir>`) |
| `evaluate_{gsm8k,math500,humaneval,mbpp}.sh` | Evaluate the untuned model with plain autoregressive decoding |
| `evaluate_math500_{eagle3,dflash,dspark}.sh` | Evaluate the EAGLE-3 / DFlash / DSpark baselines (public Qwen3-4B/8B drafters; see below) |

HumanEval and MBPP are generation-only (no generated code is executed).

DeepSeek's DeepSpec released DSpark drafters (`deepseek-ai/dspark_qwen3_{4b,8b}_block7`)
together with DFlash drafters trained on the same data with the same recipe
(`deepseek-ai/dflash_qwen3_{4b,8b}_block7`; pass them as `DRAFT_MODEL` to the DFlash
script). Use those for a DSpark vs. DFlash comparison that differs only in the
method; the z-lab DFlash drafters were trained on other data, with 16-token blocks.
