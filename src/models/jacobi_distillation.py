"""Train just the Jacobi predictor through the frozen target's last N layers."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM
from transformers.cache_utils import DynamicCache

from src.models.jacobi import jacobi_inputs
from src.models.seed import additive_mask, drafter_block_mask


def frozen_readout(
    target: nn.Module,
    num_layers: int,
    states: torch.Tensor,
    attention_mask: torch.Tensor,
    cache: DynamicCache,
    block_size: int,
) -> torch.Tensor:
    """Replay the top N layers with gradients to states only. Consumes the cache.

    A draft query can see true KVs strictly before its block and draft KVs
    through itself within the block. No true KV from this block is visible.
    """
    length = states.shape[1]
    positions = torch.arange(length, device=states.device)[None]
    visible = drafter_block_mask(length, block_size, device=states.device)
    keys = torch.cat([attention_mask, attention_mask], dim=1).bool()
    mask = additive_mask(visible[None, None] & keys[:, None, None, :], torch.float)
    rope = target.model.rotary_emb(states, positions)
    for layer in target.model.layers[-num_layers:]:
        states = layer(
            hidden_states=states,
            attention_mask=mask,
            position_ids=positions,
            past_key_value=cache,
            use_cache=True,
            cache_position=positions[0],
            position_embeddings=rope,
        )[0]
    return target.model.norm(states)


def forward_kl(
    lm_head: nn.Module, student: torch.Tensor, teacher: torch.Tensor, chunk_size: int
) -> torch.Tensor:
    """Exact full-vocabulary KL(p_target || q_draft) at T=1, averaged by token.

    Checkpoint the head and KL together to bound the live vocabulary activations
    even on the backward pass. Only hidden states are retained between chunks.
    """

    def chunk_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            log_p = lm_head(y).float().log_softmax(-1)
        log_q = lm_head(x).float().log_softmax(-1)
        return F.kl_div(log_q, log_p, reduction="sum", log_target=True)

    total = 0.0
    for x, y in zip(student.split(chunk_size), teacher.split(chunk_size)):
        if torch.is_grad_enabled():
            total = total + checkpoint(
                chunk_loss, x, y, use_reentrant=False, preserve_rng_state=False
            )
        else:
            total = total + chunk_loss(x, y)
    return total / student.shape[0]


class JacobiTeacher(nn.Module):
    """Frozen target held outside Composer's model and optimizer state."""

    def __init__(self, model_name: str, num_layers: int, torch_dtype: str | None):
        super().__init__()
        self.target = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch_dtype, attn_implementation="sdpa"
        )
        if not 1 <= num_layers < len(self.target.model.layers):
            raise ValueError("num_draft_layers must leave at least one encoder layer.")
        self.num_layers = num_layers
        self.requires_grad_(False)
        self.eval()

    def forward(
        self,
        predictor: nn.Module,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        trained: torch.Tensor,
        block_size: int,
        fully_noised_prob: float,
        chunk_size: int,
        training: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return KL and clean pairs for auxiliary regression and evaluation."""
        target = self.target
        if target.model.embed_tokens.weight.device != input_ids.device:
            self.to(input_ids.device)
        with torch.no_grad():
            out = target.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=True,
                output_hidden_states=True,
            )
            hidden = out.hidden_states[-self.num_layers - 1]
            cache = out.past_key_values
            truth = out.last_hidden_state[:, :-1][trained]
            del out
            tokens, clean = jacobi_inputs(
                input_ids, block_size, fully_noised_prob, training=training
            )
            embeds = target.model.embed_tokens(tokens)
            batch, length, d = embeds.shape
            blocks = F.pad(embeds, (0, 0, 0, -length % block_size)).view(
                batch, -1, block_size, d
            )
            # An anchor at s=0 has no verified predecessor.
            context = F.pad(
                hidden[:, block_size - 1 : length - 1 : block_size], (0, 0, 1, 0)
            )

        dtype = predictor.w1.weight.dtype
        predictions = predictor.block_states(blocks.to(dtype), context.to(dtype))
        z = predictions.view(batch, -1, d)[:, :length]
        output = frozen_readout(
            target,
            self.num_layers,
            z.to(hidden.dtype),
            attention_mask,
            cache,
            block_size,
        )
        kl = forward_kl(target.lm_head, output[:, :-1][trained], truth, chunk_size)
        # Match the next-token mask, but compare z_i against H_i (no shift).
        valid = clean[:, :-1] & trained
        return kl, z[:, :-1][valid], hidden[:, :-1][valid]
