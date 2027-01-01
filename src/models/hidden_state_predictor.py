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

How it is applied to a block of drafter positions s, ..., s + block_size - 1 (s is
the anchor, the last verified token; H is the encoder's output) depends on how the
drafter fills the block. ``choice`` names the drafter:

- ``"chain"``, for one token per drafter pass (`SEEDPredHid`): every input token is
  known when its state is needed, and the previous prediction serves as h:
  z_0 = P(e(x_s), H[s - 1]), z_k = P(e(x_{s+k}), z_{k-1}).
- ``"diffusion"``, for a whole block in one drafter pass (`SEEDDiffusionPredHid`,
  `SEEDJacobiPredHid`): the states are needed before any token after the anchor is
  drafted, so all of them are predicted from the anchor, and a learned vector p_k
  tells the offsets apart:
  z_k = W2 SiLU(W1 [RMSNorm(e(x_s)) ‖ RMSNorm(H[s - 1])] + p_k).
- ``"jacobi"``, for Jacobi iterations on a whole block (`SEEDJacobiForcing`): every
  position has an input token y_k in every drafter pass (y_0 = x_s, then the previous
  draft, or noise in the first pass) and reads it, together with the anchor's state:
  z_0 = P(e(x_s), H[s - 1], p_0), z_k = P(e(y_k), z_0, p_k) for k > 0, where
  P(e, h, p) = W2 SiLU(W1 [RMSNorm(e) ‖ RMSNorm(h)] + p)
  (`HiddenStatePredictor.block_states`).
  With transformer_width > 0, a causal Transformer adds a residual to W2 at
  each position. Its attention reads the anchor and all preceding positions in
  the same block. The suffix is still processed in parallel.

Training (`HiddenStatePredictorTraining`) is online: each batch runs through the
frozen encoder for clean SmoothL1 regression. Jacobi predictors can then learn
from mixed clean/noisy inputs by distillation through the frozen top layers.
"""

import math
import os
from dataclasses import dataclass

import torch
import yaml
from torch import nn
from transformers import AutoConfig, AutoModel
from transformers.modeling_outputs import ModelOutput

from src.models.common import loss_mask
from src.models.jacobi import JacobiTransformer
from src.models.jacobi_distillation import JacobiTeacher

# How the drafter a predictor is trained for fills a block (see above).
PREDICTOR_CHOICES = ("chain", "diffusion", "jacobi")


@dataclass
class JacobiAnchor:
    """Block-invariant inputs to the parallel suffix, including during revisions."""

    state: torch.Tensor
    projected: torch.Tensor | None = None
    qkv: torch.Tensor | None = None


@dataclass
class HiddenStatePredictorOutput(ModelOutput):
    """SmoothL1 or forward KL plus optional clean-state supervision.
    Relative error is evaluated on clean inputs only."""

    loss: torch.FloatTensor | None = None
    relative_error: torch.FloatTensor | None = None
    kl_loss: torch.FloatTensor | None = None
    hidden_loss: torch.FloatTensor | None = None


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

    With ``num_offsets > 0`` (``choice`` "diffusion" or "jacobi") the predictor also
    has a vector ``p_k`` (``offset_embeds[k]``, initially zero) per block offset,
    added to ``W1``'s output, and every call must give the ``offsets``.

    ``reads_tokens`` (``choice`` "jacobi") marks a predictor trained to read the input
    token of every block position (`block_states`), not only the anchor. Only
    this mode supports a narrow causal residual branch (transformer_width > 0).
    """

    def __init__(
        self,
        hidden_size: int,
        constant_scales: bool = False,
        num_offsets: int = 0,
        reads_tokens: bool = False,
        transformer_width: int = 0,
        transformer_heads: int = 4,
        transformer_ffn_size: int = 1024,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.w1 = nn.Linear(2 * hidden_size, hidden_size, bias=False)
        self.w2 = nn.Linear(hidden_size, hidden_size, bias=False)
        self.register_buffer("input_scale", torch.ones(2) if constant_scales else None)
        self.register_buffer("reads_tokens", torch.ones(()) if reads_tokens else None)
        self.num_offsets = num_offsets
        self.offset_embeds = (
            nn.Parameter(torch.zeros(num_offsets, hidden_size)) if num_offsets else None
        )
        self.transformer = None
        if transformer_width:
            if not reads_tokens or not num_offsets or constant_scales:
                raise ValueError("The Transformer requires a Jacobi RMSNorm predictor.")
            self.transformer = JacobiTransformer(
                hidden_size, transformer_width, transformer_heads, transformer_ffn_size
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
        if self.transformer is not None:
            raise ValueError("Use block_states for the causal Jacobi predictor.")
        token_embeds, context_hidden = self._scale_inputs(token_embeds, context_hidden)
        inputs = torch.cat(
            [token_embeds, context_hidden.expand_as(token_embeds)], dim=-1
        )
        return self.w2(nn.functional.silu(self._add_offsets(self.w1(inputs), offsets)))

    def block_states(
        self, token_embeds: torch.Tensor, context_hidden: torch.Tensor
    ) -> torch.Tensor:
        """States of a block whose n positions all have an input token, for
        ``reads_tokens`` predictors: ``z_0 = P(e_0, h, p_0)`` for the anchor, then
        ``z_k = P(e_k, z_0, p_k)`` for all k > 0 at once.

        Args:
            token_embeds: Embeddings of the block's input tokens, shape (..., n, d).
            context_hidden: Encoder output ``h`` of the token before the anchor,
                shape (..., d).

        Returns:
            Shape (..., n, d).
        """
        anchor = self.jacobi_anchor(token_embeds[..., :1, :], context_hidden)
        return self.jacobi_states(anchor, token_embeds[..., 1:, :])

    def jacobi_anchor(self, token: torch.Tensor, context: torch.Tensor) -> JacobiAnchor:
        """Predict z_0 from (..., 1, d) anchor embeddings and (..., d) context."""
        if self.transformer is None:
            zero = torch.zeros(1, dtype=torch.long, device=token.device)
            return JacobiAnchor(self(token, context.unsqueeze(-2), zero))
        e, h = self._scale_inputs(token, context.unsqueeze(-2))
        x = nn.functional.silu(
            self.w1(torch.cat([e, h], dim=-1)) + self.offset_embeds[:1]
        )
        residual, qkv = self.transformer(rms_normalize(x))
        z0 = self.w2(x) + residual
        # W1 = [W_e | W_h]. All suffix positions and revisions share W_h N(z0).
        projected = nn.functional.linear(
            rms_normalize(z0), self.w1.weight[:, self.hidden_size :]
        )
        return JacobiAnchor(z0, projected, qkv)

    def jacobi_states(self, anchor: JacobiAnchor, suffix: torch.Tensor) -> torch.Tensor:
        """Read the current suffix in parallel, prepending the unchanged z_0."""
        length = suffix.shape[-2] + 1
        if length > self.num_offsets:
            raise ValueError("Jacobi block exceeds predictor num_offsets.")
        if length == 1:
            return anchor.state
        if self.transformer is None:
            offsets = torch.arange(1, length, device=suffix.device)
            others = self(suffix, anchor.state, offsets)
        else:
            tokens = nn.functional.linear(
                rms_normalize(suffix), self.w1.weight[:, : self.hidden_size]
            )
            x = nn.functional.silu(
                tokens + anchor.projected + self.offset_embeds[1:length]
            )
            residual, _ = self.transformer(rms_normalize(x), anchor.qkv)
            others = self.w2(x) + residual
        return torch.cat([anchor.state, others], dim=-2)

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
        if self.transformer is not None:
            raise ValueError("Flattening pairs loses the causal block context.")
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
    state = _predictor_state(
        torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    )
    branch = {}
    if "transformer.project_in.weight" in state:
        branch = dict(
            transformer_width=state["transformer.project_in.weight"].shape[0],
            transformer_heads=int(state["transformer.head_count"]),
            transformer_ffn_size=state["transformer.down.weight"].shape[1],
        )
    predictor = HiddenStatePredictor(
        state["w2.weight"].shape[0],
        constant_scales="input_scale" in state,
        num_offsets=len(state["offset_embeds"]) if "offset_embeds" in state else 0,
        reads_tokens="reads_tokens" in state,
        **branch,
    )
    predictor.load_state_dict(state)
    return predictor


def _predictor_state(checkpoint: dict) -> dict[str, torch.Tensor]:
    """The predictor's weights in a loaded training checkpoint or exported file."""
    if "predictor" in checkpoint:  # exported
        return checkpoint["predictor"]
    state = checkpoint["state"]["model"] if "state" in checkpoint else checkpoint
    prefix = "model.predictor."
    return {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}


def hidden_state_predictor_config(checkpoint_path: str) -> dict | None:
    """Model config of the run that trained a predictor (target model,
    ``num_draft_layers``, ``choice``, ...): stored in an exported file, else read
    from ``<run_dir>/config.yaml`` for ``<run_dir>/checkpoints/<file>``; None if
    neither exists.

    Runs from before ``choice`` had two switches, ``chain`` and ``diffusion``. With
    both off, every state was predicted from its own token and the true H[s - 1];
    this can no longer be trained, and is reported as ``choice="unchained"``. Later,
    until its predictor read the block's tokens, ``choice="jacobi"`` trained the same
    predictor as ``"diffusion"``, and is reported as that."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "predictor" in checkpoint:
        config = checkpoint.get("config")
    else:
        run_dir = os.path.dirname(os.path.dirname(os.path.abspath(checkpoint_path)))
        config_path = os.path.join(run_dir, "config.yaml")
        if not os.path.exists(config_path):
            return None
        with open(config_path) as f:
            config = yaml.safe_load(f)["model"]
    if config is not None and "choice" not in config:
        chain, diffusion = config.pop("chain", False), config.pop("diffusion", False)
        config["choice"] = (
            "chain" if chain else "diffusion" if diffusion else "unchained"
        )
    if (
        config is not None
        and config["choice"] == "jacobi"
        and "reads_tokens" not in _predictor_state(checkpoint)
    ):
        config["choice"] = "diffusion"
    return config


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
        valid = (
            loss_positions[:, k + 1 :]
            & loss_positions[:, 1 : loss_positions.shape[1] - k]
        )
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
    """Predictor-only training, using either hidden regression or Jacobi KL.

    In the hidden stage, the encoder gives the ground-truth outputs H. Every
    position s of the response starts a block; the predictor computes the block's
    states z_0, ..., z_{block_size - 1} as its drafter will (see the module docstring),
    and each z_k regresses H[s + k], the state of the true token there:

    - ``choice="chain"``: z_0 = P(e_s, H[s - 1]), z_k = P(e_{s+k}, z_{k-1}); the loss
      backpropagates through the whole chain (`_chain_loss`).
    - ``choice="diffusion"``: z_k = P(e_s, H[s - 1], p_k) (`_block_loss`).
    - ``choice="jacobi"``: the MLP reads x_s and x_{s+k} (`_token_loss`). The
      optional causal branch also reads the intervening tokens (`_causal_block_loss`).
      Both propagate gradients from the suffix through the anchor.

    The KL stage uses non-overlapping blocks and the same corruption as
    SEEDJacobiForcing. Frozen modules stay out of the optimizer and checkpoints,
    and move to the inputs' device on first use.
    """

    def __init__(
        self,
        pretrained_model_name_or_path: str,
        num_draft_layers: int,
        block_size: int,
        smooth_l1_beta: float = 1.0,
        torch_dtype: str | None = "bfloat16",
        train_on_context: bool = False,
        choice: str = "chain",
        objective: str = "hidden",
        transformer_width: int = 0,
        transformer_heads: int = 4,
        transformer_ffn_size: int = 1024,
        fully_noised_prob: float = 0.25,
        kl_chunk_size: int = 128,
        kl_hidden_weight: float = 0.0,
        init_checkpoint: str | None = None,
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
            choice: The drafter to train for: "chain", "diffusion", or "jacobi".
            objective: "hidden" or "kl" (Jacobi only).
            transformer_width: 0 keeps the MLP. Positive enables a Jacobi branch.
            transformer_heads: Attention heads in the branch.
            transformer_ffn_size: SwiGLU intermediate width.
            fully_noised_prob: Probability of a noise-only suffix in KL training.
            kl_chunk_size: Maximum number of logit rows per KL computation.
            kl_hidden_weight: Additional SmoothL1 weight on clean positions.
            init_checkpoint: Optional Jacobi warm start, including an old MLP.
        """
        super().__init__()
        if choice not in PREDICTOR_CHOICES:
            raise ValueError(
                f"choice must be one of {PREDICTOR_CHOICES}, not {choice!r}."
            )
        if block_size < 1 or not smooth_l1_beta > 0:
            raise ValueError("block_size and smooth_l1_beta must be positive.")
        if objective not in ("hidden", "kl"):
            raise ValueError("objective must be hidden or kl.")
        if objective == "kl" and (choice != "jacobi" or block_size < 2):
            raise ValueError("KL distillation requires Jacobi and block_size >= 2.")
        if kl_chunk_size < 1 or not 0 <= fully_noised_prob <= 1:
            raise ValueError("Invalid KL chunk size or fully_noised_prob.")
        if not math.isfinite(kl_hidden_weight) or kl_hidden_weight < 0:
            raise ValueError("kl_hidden_weight must be finite and nonnegative.")
        self.num_draft_layers = num_draft_layers
        self.block_size = block_size
        self.smooth_l1_beta = smooth_l1_beta
        self.train_on_context = train_on_context
        self.choice = choice
        self.objective = objective
        self.fully_noised_prob = fully_noised_prob
        self.kl_chunk_size = kl_chunk_size
        self.kl_hidden_weight = kl_hidden_weight
        # Neither frozen model is registered. Only the predictor is saved.
        if objective == "kl":
            self.__dict__["teacher"] = JacobiTeacher(
                pretrained_model_name_or_path, num_draft_layers, torch_dtype
            )
            hidden_size = self.teacher.target.config.hidden_size
        else:
            self.__dict__["encoder"] = load_encoder(
                pretrained_model_name_or_path, num_draft_layers, torch_dtype
            )
            hidden_size = self.encoder.embed_tokens.weight.shape[1]
        self.predictor = HiddenStatePredictor(
            hidden_size,
            num_offsets=0 if choice == "chain" else block_size,
            reads_tokens=choice == "jacobi",
            transformer_width=transformer_width,
            transformer_heads=transformer_heads,
            transformer_ffn_size=transformer_ffn_size,
        )
        if init_checkpoint:
            self._initialize_jacobi(init_checkpoint, pretrained_model_name_or_path)

    def _initialize_jacobi(self, path: str, model_name: str) -> None:
        cfg = hidden_state_predictor_config(path)
        if (
            self.choice != "jacobi"
            or cfg is None
            or cfg["choice"] != "jacobi"
            or cfg["pretrained_model_name_or_path"] != model_name
            or cfg["num_draft_layers"] != self.num_draft_layers
            or cfg["block_size"] != self.block_size
        ):
            raise ValueError("Expected a matching Jacobi target, depth and block size.")
        source = load_hidden_state_predictor(path)
        branch = self.predictor.transformer
        state = source.state_dict()
        if source.transformer is None and branch is not None:
            # Only the new, zero-output branch may be missing.
            state.update(branch.state_dict(prefix="transformer."))
        elif source.transformer is not None and (
            branch is None or source.transformer.heads != branch.heads
        ):
            raise ValueError("Incompatible Jacobi Transformer or head count.")
        self.predictor.load_state_dict(state, strict=True)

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
        # Clean regression needs a predecessor, the anchor and a next token.
        if length < 2 or (self.objective == "hidden" and length < 3):
            return self._empty_loss()
        input_ids = input_ids[:, :length]
        attention_mask = attention_mask[:, :length]
        context_mask = context_mask[:, :length]
        loss_positions = loss_mask(
            attention_mask,
            context_mask,
            include_context=self.training and self.train_on_context,
        )[:, 1:].bool()
        if self.objective == "kl":
            if not loss_positions.any():
                return self._empty_loss()
            kl, prediction, truth = self.teacher(
                self.predictor,
                input_ids,
                attention_mask,
                loss_positions,
                self.block_size,
                self.fully_noised_prob,
                self.kl_chunk_size,
                self.training,
            )
            loss = kl
            hidden_loss = relative_error = None
            if prediction.numel():
                if not self.kl_hidden_weight:
                    prediction = prediction.detach()
                clean = self._pair_loss(prediction, truth)
                if self.kl_hidden_weight:
                    loss = loss + self.kl_hidden_weight * clean.loss
                hidden_loss = clean.loss.detach()
                relative_error = clean.relative_error
            return HiddenStatePredictorOutput(
                loss=loss,
                relative_error=relative_error,
                kl_loss=kl.detach(),
                hidden_loss=hidden_loss,
            )
        if self.encoder.embed_tokens.weight.device != input_ids.device:
            self.encoder.to(input_ids.device)

        with torch.no_grad():
            hidden = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask
                if bool((attention_mask == 0).any())
                else None,
            ).last_hidden_state
            embeds = self.encoder.embed_tokens(input_ids)

        if self.choice == "chain":
            return self._chain_loss(embeds, hidden, loss_positions)
        if self.choice == "jacobi":
            if self.predictor.transformer is not None:
                return self._causal_block_loss(embeds, hidden, loss_positions)
            return self._token_loss(embeds, hidden, loss_positions)
        return self._block_loss(embeds, hidden, loss_positions)

    def _pair_loss(
        self, prediction: torch.Tensor, truth: torch.Tensor
    ) -> HiddenStatePredictorOutput:
        """Mean loss of predicted states, shape (num_pairs, d)."""
        prediction, truth = prediction.float(), truth.float()
        loss = nn.functional.smooth_l1_loss(prediction, truth, beta=self.smooth_l1_beta)
        relative_error = None
        if not self.training:
            relative_error = (
                (prediction - truth).norm(dim=-1) / truth.norm(dim=-1).clamp_min(1e-8)
            ).mean()
        return HiddenStatePredictorOutput(loss=loss, relative_error=relative_error)

    def _empty_loss(self) -> HiddenStatePredictorOutput:
        """Zero, for a batch with nothing to train on; keeps the graph for DDP."""
        zero = sum(p.sum() for p in self.predictor.parameters()) * 0.0
        return HiddenStatePredictorOutput(loss=zero)

    def _causal_block_loss(
        self, embeds: torch.Tensor, hidden: torch.Tensor, loss_positions: torch.Tensor
    ) -> HiddenStatePredictorOutput:
        """Same valid pairs as _token_loss, retaining the block axis for SDPA."""
        rows, starts = loss_positions[:, 1:].nonzero(as_tuple=True)
        if not rows.numel():
            return self._empty_loss()
        starts = starts + 1
        positions = starts[:, None] + torch.arange(
            self.block_size, device=embeds.device
        )
        in_range = positions < loss_positions.shape[1]
        positions = positions.clamp_max(loss_positions.shape[1] - 1)
        valid = in_range & loss_positions[rows[:, None], positions]
        z = self.predictor.block_states(
            embeds[rows[:, None], positions].to(self.predictor.w1.weight.dtype),
            hidden[rows, starts - 1].to(self.predictor.w1.weight.dtype),
        )
        block, offset = valid.nonzero(as_tuple=True)
        return self._pair_loss(
            z[block, offset], hidden[rows[block], starts[block] + offset]
        )

    def _token_loss(
        self,
        embeds: torch.Tensor,
        hidden: torch.Tensor,
        loss_positions: torch.BoolTensor,
    ) -> HiddenStatePredictorOutput:
        """Loss of `HiddenStatePredictor.block_states` for the block of true tokens at
        every block start, over the (block start, offset) pairs of `_block_loss`."""
        rows, positions, offsets = block_pairs(loss_positions, self.block_size)
        if rows.numel() == 0:
            return self._empty_loss()
        # The anchor state z_0 of the block starting at each position. Position 0
        # starts no block (see `block_pairs`); its entry only keeps the indices aligned.
        anchors = self.predictor(
            embeds, hidden.roll(1, dims=1), offsets=offsets.new_zeros(1)
        )
        flat_embeds = embeds.reshape(-1, embeds.shape[-1])
        flat_anchors = anchors.reshape(-1, anchors.shape[-1])
        flat_hidden = hidden.reshape(-1, hidden.shape[-1])
        token_index = rows * hidden.shape[1] + positions
        is_anchor = offsets == 0
        anchor_pairs, other_pairs = token_index[is_anchor], token_index[~is_anchor]
        others = self.predictor.forward_pairs(
            flat_embeds,
            flat_anchors,
            token_index=other_pairs,
            context_index=other_pairs - offsets[~is_anchor],
            offsets=offsets[~is_anchor],
        )
        return self._pair_loss(
            torch.cat([flat_anchors[anchor_pairs].to(others.dtype), others]),
            flat_hidden[torch.cat([anchor_pairs, other_pairs])],
        )

    def _block_loss(
        self,
        embeds: torch.Tensor,
        hidden: torch.Tensor,
        loss_positions: torch.BoolTensor,
    ) -> HiddenStatePredictorOutput:
        """Loss of the states predicted at once from each block's anchor."""
        rows, positions, offsets = block_pairs(loss_positions, self.block_size)
        if rows.numel() == 0:
            return self._empty_loss()
        seq_len = hidden.shape[1]
        flat_hidden = hidden.reshape(-1, hidden.shape[-1])
        token_index = rows * seq_len + positions
        anchor_index = token_index - offsets
        prediction = self.predictor.forward_pairs(
            embeds.reshape(-1, embeds.shape[-1]),
            flat_hidden,
            token_index=anchor_index,
            context_index=anchor_index - 1,
            offsets=offsets,
        )
        return self._pair_loss(prediction, flat_hidden[token_index])

    def _chain_loss(
        self,
        embeds: torch.Tensor,
        hidden: torch.Tensor,
        loss_positions: torch.BoolTensor,
    ) -> HiddenStatePredictorOutput:
        """Loss of the chained predictions from every block start s >= 1: step
        k predicts H[s + k] for all starts at once. The pairs (s, k) are those
        of `block_pairs` (s and s + k loss positions), as in `_block_loss`."""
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
                error_sum = (
                    error_sum
                    + ((prediction - truth).norm(dim=-1) / truth.norm(dim=-1)).sum()
                )
        if count == 0:
            return self._empty_loss()
        loss = loss_sum / (count * hidden.shape[-1])
        relative_error = None if self.training else error_sum / count
        return HiddenStatePredictorOutput(loss=loss, relative_error=relative_error)
