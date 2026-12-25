"""Hidden-state predictor: what the target's encoder would output for a token.

A SEED drafter is a LoRA copy of the target's last ``num_draft_layers`` decoder
layers. Call the target's first ``L - num_draft_layers`` layers (of ``L``) the
encoder. The drafter's inputs (the anchor token and the drafted tokens) are fed
to it as raw token embeddings, whereas the layers it was copied from read the
encoder's output. This module predicts that output for an input token x_i:

    z = W2 SiLU(W1 [RMSNorm(e) ‖ RMSNorm(h)]),    W1 ∈ R^{d×2d}, W2 ∈ R^{d×d},

(no biases; RMSNorm(x) = x / RMS(x), without parameters), where e is the
target's (frozen) embedding of x_i and h is the encoder's output for the last
context token, i.e. the last token whose target states are cached.
In a block that starts at position s (the anchor), every position s + k shares
h = encoder output at s - 1.

A diffusion drafter (`SEEDDiffusion`) needs the states of a whole block before any
of its tokens is drafted, so only the anchor's embedding is known. Its predictor
(``diffusion`` mode) reads the anchor at every offset k and tells the offsets apart
by a learned vector p_k:

    z_k = W2 SiLU(W1 [RMSNorm(e(anchor)) ‖ RMSNorm(h)] + p_k),   k < block_size.

Training (`HiddenStatePredictorTraining`) is online: each batch runs through the
frozen encoder, and the predictor regresses the encoder's own outputs with a
SmoothL1 loss. Nothing is collected beforehand.
"""

import os
from dataclasses import dataclass

import torch
import yaml
from torch import nn
from transformers import AutoConfig, AutoModel
from transformers.modeling_outputs import ModelOutput

from src.models.common import loss_mask


@dataclass
class HiddenStatePredictorOutput(ModelOutput):
    """``loss``: SmoothL1 between predicted and true encoder outputs, averaged
    over all (pair, dimension) entries. ``relative_error`` (evaluation only):
    mean over pairs of ||z - h_i|| / ||h_i||."""

    loss: torch.FloatTensor | None = None
    relative_error: torch.FloatTensor | None = None


def rms_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """``x / sqrt(mean(x^2) + eps)`` over the last dimension, computed in at least
    float32 and returned in ``x``'s dtype (Qwen3's RMSNorm without its weight,
    which would be redundant in front of ``W1``)."""
    dtype = torch.promote_types(x.dtype, torch.float32)
    return nn.functional.rms_norm(x.to(dtype), (x.shape[-1],), eps=eps).to(x.dtype)


class HiddenStatePredictor(nn.Module):
    """``z = W2 SiLU(W1 [RMSNorm(e) ‖ RMSNorm(h)])``, where ``W1`` is ``w1.weight``
    and ``W2`` is ``w2.weight``.

    The normalization brings ``e`` and ``h`` to the same scale for any target and
    layer (an embedding element is ~0.02, an encoder-output element ~10), and
    keeps chained predictions, whose ``h`` is the previous output, from growing.

    Predictors trained before the normalization was added multiplied ``e`` and
    ``h`` by two constants instead. Their checkpoints hold these as
    ``input_scale``; pass ``constant_scales=True`` to load them.

    With ``num_offsets > 0`` (for diffusion drafting) the predictor also has a
    vector ``p_k`` (``offset_embeds[k]``, initially zero) per block offset, added
    to ``W1``'s output, and every call must give the ``offsets``.
    """

    def __init__(
        self, hidden_size: int, constant_scales: bool = False, num_offsets: int = 0
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.w1 = nn.Linear(2 * hidden_size, hidden_size, bias=False)
        self.w2 = nn.Linear(hidden_size, hidden_size, bias=False)
        self.register_buffer("input_scale", torch.ones(2) if constant_scales else None)
        self.num_offsets = num_offsets
        self.offset_embeds = (
            nn.Parameter(torch.zeros(num_offsets, hidden_size)) if num_offsets else None
        )

    def _scale_inputs(
        self, token_embeds: torch.Tensor, context_hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The two inputs of ``W1``."""
        if self.input_scale is None:
            return rms_normalize(token_embeds), rms_normalize(context_hidden)
        return (
            token_embeds * self.input_scale[0].to(token_embeds.dtype),
            context_hidden * self.input_scale[1].to(context_hidden.dtype),
        )

    def _add_offsets(
        self, pre_activation: torch.Tensor, offsets: torch.LongTensor | None
    ) -> torch.Tensor:
        """``W1``'s output plus ``p_k`` for each offset k, if the predictor has them."""
        if (offsets is None) != (self.offset_embeds is None):
            raise ValueError("Give offsets exactly if the predictor has num_offsets.")
        if offsets is None:
            return pre_activation
        return pre_activation + self.offset_embeds[offsets]

    def forward(
        self,
        token_embeds: torch.Tensor,
        context_hidden: torch.Tensor,
        offsets: torch.LongTensor | None = None,
    ) -> torch.Tensor:
        """Predicted encoder outputs, shape (..., d).

        Args:
            token_embeds: Embeddings ``e`` of the input tokens, shape (..., d).
            context_hidden: Encoder output ``h`` of the last context token,
                broadcastable to ``token_embeds`` (e.g. (batch, 1, d) for a block).
            offsets: Block offsets k (predictors with ``num_offsets`` only),
                broadcastable to ``token_embeds.shape[:-1]``. Inputs of shape
                (..., 1, d) and offsets of shape (n,) give the states of n
                offsets, shape (..., n, d), with one ``W1`` product.
        """
        token_embeds, context_hidden = self._scale_inputs(token_embeds, context_hidden)
        inputs = torch.cat([token_embeds, context_hidden.expand_as(token_embeds)], dim=-1)
        return self.w2(nn.functional.silu(self._add_offsets(self.w1(inputs), offsets)))

    def forward_pairs(
        self,
        token_embeds: torch.Tensor,
        context_hidden: torch.Tensor,
        token_index: torch.LongTensor,
        context_index: torch.LongTensor,
        offsets: torch.LongTensor | None = None,
    ) -> torch.Tensor:
        """`forward` for pairs (``token_embeds[token_index[j]]``,
        ``context_hidden[context_index[j]]``), shape (num_pairs, d).

        Each position appears in many pairs, so its (normalized) ``W1_e e`` and
        ``W1_h h`` are computed once per position (``W1 = [W1_e, W1_h]``) and summed
        per pair.

        Args:
            token_embeds, context_hidden: Shape (num_positions, d).
            token_index, context_index: Shape (num_pairs,).
            offsets: Shape (num_pairs,), for predictors with ``num_offsets`` only.
        """
        d = self.hidden_size
        weight = self.w1.weight
        token_embeds, context_hidden = self._scale_inputs(token_embeds, context_hidden)
        from_tokens = nn.functional.linear(token_embeds, weight[:, :d])
        from_context = nn.functional.linear(context_hidden, weight[:, d:])
        # Sum (and backpropagate the gathers) in at least float32.
        dtype = torch.promote_types(from_tokens.dtype, torch.float32)
        pre_activation = (
            from_tokens.to(dtype)[token_index] + from_context.to(dtype)[context_index]
        )
        pre_activation = self._add_offsets(pre_activation, offsets)
        return self.w2(nn.functional.silu(pre_activation).to(self.w2.weight.dtype))


def load_hidden_state_predictor(
    checkpoint_path: str, map_location: str = "cpu"
) -> HiddenStatePredictor:
    """The predictor of a checkpoint saved by
    bash_scripts/train_hidden_state_predictor.sh (e.g.
    ``<run_dir>/checkpoints/best-rank0.pt``) or by `export_hidden_state_predictor`,
    with RMS-normalized inputs or (older checkpoints) constant input scales."""
    checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    if "predictor" in checkpoint:  # exported
        state = checkpoint["predictor"]
    else:
        state = checkpoint["state"]["model"] if "state" in checkpoint else checkpoint
        prefix = "model.predictor."
        state = {
            k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)
        }
    predictor = HiddenStatePredictor(
        state["w2.weight"].shape[0],
        constant_scales="input_scale" in state,
        num_offsets=len(state["offset_embeds"]) if "offset_embeds" in state else 0,
    )
    predictor.load_state_dict(state)
    return predictor


def hidden_state_predictor_config(checkpoint_path: str) -> dict | None:
    """Model config of the run that trained a predictor (target model,
    ``num_draft_layers``, ...): stored in an exported file, else read from
    ``<run_dir>/config.yaml`` for ``<run_dir>/checkpoints/<file>``; None if
    neither exists."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "predictor" in checkpoint:
        return checkpoint.get("config")
    config_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(checkpoint_path))), "config.yaml"
    )
    if not os.path.exists(config_path):
        return None
    with open(config_path) as f:
        return yaml.safe_load(f)["model"]


def export_hidden_state_predictor(checkpoint_path: str, output_path: str) -> None:
    """Save just the predictor of a training checkpoint and its run's model
    config, as one small file that `load_hidden_state_predictor` reads."""
    torch.save(
        {
            "predictor": load_hidden_state_predictor(checkpoint_path).state_dict(),
            "config": hidden_state_predictor_config(checkpoint_path),
            "source": os.path.abspath(checkpoint_path),
        },
        output_path,
    )


def block_pairs(
    loss_positions: torch.Tensor, block_size: int
) -> tuple[torch.LongTensor, torch.LongTensor, torch.LongTensor]:
    """Training pairs for blocks of ``block_size`` drafter positions.

    A block starting at position s (the anchor) has positions s, ..., s +
    block_size - 1, and all of them read the encoder output at s - 1. Every
    position i can be at any offset k = i - s of a block, so each valid (i, k)
    is one pair: the token at i, the context at i - k - 1.

    Args:
        loss_positions: Bool (batch, seq_len - 1): positions whose next token is
            trained (the drafter's loss positions). Both i and the block start s
            must be such positions (and s >= 1).

    Returns:
        Row, token position i, and offset k of every pair (each of shape
        (num_pairs,)); the context position is ``i - k - 1``.
    """
    rows, positions, offsets = [], [], []
    for k in range(block_size):
        if k + 1 >= loss_positions.shape[1]:
            break
        # i >= k + 1 keeps the block start i - k >= 1 (its context i - k - 1 >= 0).
        valid = loss_positions[:, k + 1 :] & loss_positions[:, 1 : loss_positions.shape[1] - k]
        row, i = valid.nonzero(as_tuple=True)
        rows.append(row)
        positions.append(i + k + 1)
        offsets.append(torch.full_like(i, k))
    return torch.cat(rows), torch.cat(positions), torch.cat(offsets)


def load_encoder(
    pretrained_model_name_or_path: str,
    num_draft_layers: int,
    torch_dtype: str | torch.dtype | None = "bfloat16",
) -> nn.Module:
    """The target's first ``L - num_draft_layers`` decoder layers (and its
    embeddings), returning the last of them's output without the final norm,
    i.e. ``hidden_states[L - num_draft_layers]`` of the full model."""
    config = AutoConfig.from_pretrained(pretrained_model_name_or_path)
    total_layers = config.num_hidden_layers
    if not 1 <= num_draft_layers < total_layers:
        raise ValueError(f"num_draft_layers must be between 1 and {total_layers - 1}.")
    encoder = AutoModel.from_pretrained(
        pretrained_model_name_or_path,
        num_hidden_layers=total_layers - num_draft_layers,
        torch_dtype=torch_dtype,
        attn_implementation="sdpa",
    )
    encoder.norm = nn.Identity()
    encoder.requires_grad_(False)
    return encoder.eval()


class HiddenStatePredictorTraining(nn.Module):
    """Frozen target encoder + `HiddenStatePredictor`, trained with SmoothL1.

    For each sequence, the encoder gives the ground-truth outputs H; the
    predictor sees (embedding of x_i, H[s - 1]) for every position i and block
    offset k = i - s < block_size (`block_pairs`) and regresses H[i].

    With ``chain``, the context of offset k > 0 is instead the predictor's own
    output for the previous position, as in `SEEDPredHid`'s drafter inputs:
    z_0 = P(e_s, H[s - 1]), z_k = P(e_{s+k}, z_{k-1}); every z_k regresses
    H[s + k], and the loss backpropagates through the whole chain.

    With ``diffusion``, the predictor sees the anchor's embedding e_s instead of
    that of x_i, plus the offset: z_k = P(e_s, H[s - 1], k) regresses H[s + k], as in
    `SEEDDiffusionPredHid`'s drafter inputs, where x_i is not drafted yet for k > 0.

    The encoder is kept out of the module tree: it is never trained, never
    saved in checkpoints (which hold only the predictor), and is moved to the
    inputs' device on first use.
    """

    def __init__(
        self,
        pretrained_model_name_or_path: str,
        num_draft_layers: int,
        block_size: int,
        smooth_l1_beta: float = 1.0,
        torch_dtype: str | None = "bfloat16",
        train_on_context: bool = False,
        chain: bool = False,
        diffusion: bool = False,
    ):
        """
        Args:
            pretrained_model_name_or_path: Target model id or path.
            num_draft_layers: Number of top target layers the drafter reuses;
                the predictor targets the output of the layer below them.
            block_size: Drafter positions per block (the anchor and the
                drafted tokens); offsets 0, ..., block_size - 1 are trained.
            smooth_l1_beta: Beta of the SmoothL1 loss.
            torch_dtype: dtype of the encoder weights.
            train_on_context: Also train on prompt positions.
            chain: Train the chained predictions (see the class docstring).
            diffusion: Train a predictor for diffusion drafting (see the class
                docstring); excludes ``chain``.
        """
        super().__init__()
        if chain and diffusion:
            raise ValueError("chain and diffusion are different modes; set only one.")
        if block_size < 1 or not smooth_l1_beta > 0:
            raise ValueError("block_size and smooth_l1_beta must be positive.")
        self.num_draft_layers = num_draft_layers
        self.block_size = block_size
        self.smooth_l1_beta = smooth_l1_beta
        self.train_on_context = train_on_context
        self.chain = chain
        self.diffusion = diffusion
        # Not a submodule (see the class docstring).
        self.__dict__["encoder"] = load_encoder(
            pretrained_model_name_or_path, num_draft_layers, torch_dtype
        )
        self.predictor = HiddenStatePredictor(
            self.encoder.embed_tokens.weight.shape[1],
            num_offsets=block_size if diffusion else 0,
        )

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.LongTensor | None = None,
        context_mask: torch.LongTensor | None = None,
    ) -> HiddenStatePredictorOutput:
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        if context_mask is None:
            context_mask = torch.zeros_like(attention_mask)
        attention_mask = attention_mask.long()
        context_mask = context_mask.long()
        # Drop trailing padding (inputs are right-padded to a fixed length).
        length = int(attention_mask.sum(dim=1).max())
        input_ids = input_ids[:, :length]
        attention_mask = attention_mask[:, :length]
        context_mask = context_mask[:, :length]
        if self.encoder.embed_tokens.weight.device != input_ids.device:
            self.encoder.to(input_ids.device)

        with torch.no_grad():
            hidden = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask if bool((attention_mask == 0).any()) else None,
            ).last_hidden_state
            embeds = self.encoder.embed_tokens(input_ids)

        loss_positions = loss_mask(
            attention_mask,
            context_mask,
            include_context=self.training and self.train_on_context,
        )[:, 1:].bool()
        if self.chain:
            return self._chain_loss(embeds, hidden, loss_positions)
        rows, positions, offsets = block_pairs(loss_positions, self.block_size)
        if rows.numel() == 0:  # nothing to train on; keeps the graph for DDP
            zero = sum(p.sum() for p in self.predictor.parameters()) * 0.0
            return HiddenStatePredictorOutput(
                loss=zero, relative_error=None if self.training else zero.detach()
            )
        seq_len = input_ids.shape[1]
        flat_hidden = hidden.reshape(-1, hidden.shape[-1])
        token_index = rows * seq_len + positions
        anchor_index = token_index - offsets
        prediction = self.predictor.forward_pairs(
            embeds.reshape(-1, embeds.shape[-1]),
            flat_hidden,
            token_index=anchor_index if self.diffusion else token_index,
            context_index=anchor_index - 1,
            offsets=offsets if self.diffusion else None,
        ).float()
        truth = flat_hidden[token_index].float()
        loss = nn.functional.smooth_l1_loss(prediction, truth, beta=self.smooth_l1_beta)
        relative_error = None
        if not self.training:
            relative_error = (
                (prediction - truth).norm(dim=-1) / truth.norm(dim=-1)
            ).mean()
        return HiddenStatePredictorOutput(loss=loss, relative_error=relative_error)

    def _chain_loss(
        self,
        embeds: torch.Tensor,
        hidden: torch.Tensor,
        loss_positions: torch.BoolTensor,
    ) -> HiddenStatePredictorOutput:
        """Loss of the chained predictions from every block start s >= 1: step
        k predicts H[s + k] for all starts at once. The pairs (s, k) are those
        of `block_pairs` (s and s + k loss positions), so both modes average
        the loss over the same pairs."""
        num_starts = hidden.shape[1] - 2  # s = 1, ..., seq_len - 2
        context = hidden[:, :num_starts]  # H[s - 1]
        loss_sum = error_sum = 0.0
        count = 0
        for k in range(min(self.block_size, num_starts)):
            m = num_starts - k  # starts s = 1, ..., m whose s + k <= seq_len - 2
            context = self.predictor(embeds[:, 1 + k : 1 + k + m], context[:, :m])
            valid = loss_positions[:, 1 + k : 1 + k + m] & loss_positions[:, 1 : 1 + m]
            prediction = context[valid].float()
            truth = hidden[:, 1 + k : 1 + k + m][valid].float()
            loss_sum = loss_sum + nn.functional.smooth_l1_loss(
                prediction, truth, beta=self.smooth_l1_beta, reduction="sum"
            )
            count += prediction.shape[0]
            if not self.training:
                error_sum = error_sum + (
                    (prediction - truth).norm(dim=-1) / truth.norm(dim=-1)
                ).sum()
        if count == 0:  # nothing to train on; keeps the graph for DDP
            zero = sum(p.sum() for p in self.predictor.parameters()) * 0.0
            return HiddenStatePredictorOutput(
                loss=zero, relative_error=None if self.training else zero.detach()
            )
        loss = loss_sum / (count * hidden.shape[-1])
        relative_error = None if self.training else error_sum / count
        return HiddenStatePredictorOutput(loss=loss, relative_error=relative_error)
