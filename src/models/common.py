"""Pieces shared by the AR and SEED models (training outputs)."""

from dataclasses import dataclass

import torch
from transformers.modeling_outputs import ModelOutput


@dataclass
class LMOutput(ModelOutput):
    """Forward output used by the training loss and metrics.

    ``accepted_tokens`` (SEED only) holds, per evaluated draft block, the tokens
    gained by one target forward pass (accepted draft tokens + the bonus token).
    """

    loss: torch.FloatTensor | None = None
    logits: torch.FloatTensor | None = None
    accepted_tokens: torch.LongTensor | None = None


def loss_mask(
    attention_mask: torch.LongTensor,
    context_mask: torch.LongTensor,
    include_context: bool,
) -> torch.LongTensor:
    """Tokens that contribute to the loss: non-padding, and non-prompt unless
    ``include_context``."""
    return attention_mask if include_context else attention_mask * (1 - context_mask)
