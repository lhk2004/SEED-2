"""Training data: tokenized datasets saved with `datasets.save_to_disk`, and padding.

Rows hold `input_ids`, `attention_mask`, and `context_mask` (1 for prompt
tokens); see scripts/data/preprocess_distilled_jsonl.py.
"""

import os
from typing import Any

import torch
from composer.core.data_spec import default_split_batch
from datasets import Dataset, load_from_disk
from transformers import DataCollatorWithPadding, PreTrainedTokenizerBase


def load_preprocessed_dataset(dataset_path: str) -> Dataset:
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found at {dataset_path}.")
    return load_from_disk(dataset_path).with_format("torch")


class PaddingCollator:
    """Right-pad the examples (including their `context_mask`) to the longest
    one (``padding="longest"``) or to ``max_length`` (``"max_length"``)."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int,
        padding: str = "longest",
    ):
        if tokenizer.padding_side != "right":
            raise ValueError("Training batches must be right-padded.")
        if padding not in ("longest", "max_length"):
            raise ValueError("padding must be 'longest' or 'max_length'.")
        self.pad = DataCollatorWithPadding(
            tokenizer=tokenizer,
            padding=padding,
            max_length=max_length,
            return_tensors="pt",
        )
        self.max_length = max_length

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        if any(len(f["input_ids"]) > self.max_length for f in features):
            raise ValueError(f"An example is longer than {self.max_length} tokens.")
        context_mask = [f.pop("context_mask", None) for f in features]
        batch = self.pad(features)
        if all(c is not None for c in context_mask):
            context_mask = torch.nn.utils.rnn.pad_sequence(
                context_mask, batch_first=True
            )
            padding = batch["input_ids"].shape[-1] - context_mask.shape[-1]
            batch["context_mask"] = torch.nn.functional.pad(context_mask, (0, padding))
        return batch


def split_and_trim_batch(
    batch: dict[str, torch.Tensor], microbatch_size: int
) -> list[dict[str, torch.Tensor]]:
    """Composer `split_batch`: split a right-padded batch into micro-batches and
    drop the padding columns each micro-batch does not need."""
    microbatches = []
    for microbatch in default_split_batch(batch, microbatch_size):
        length = int(microbatch["attention_mask"].sum(dim=1).max())
        microbatches.append(
            {key: value[:, :length] for key, value in microbatch.items()}
        )
    return microbatches
