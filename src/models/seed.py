"""SEED: a DFlash block drafter on top of a frozen target LLM.

The target is the unmodified pretrained causal LM; it verifies drafted tokens.
The drafter, its training, and decoding are those of DeepSpec's DFlash
(https://github.com/deepseek-ai/DeepSpec, commit 005e03b: config/dflash/ and
deepspec/modeling/dspark/, i.e. DSpark without its Markov and confidence heads):

- A block holds the last verified token followed by ``block_size - 1`` [MASK]
  tokens. Position k of the block predicts the token after it, so one drafter
  pass drafts ``block_size`` tokens.
- The drafter has ``num_draft_layers`` freshly initialized decoder layers. Block
  positions attend, without a causal mask, to the whole block and to features
  of all earlier tokens: the concatenated hidden states of the target layers
  ``target_layer_ids``, projected by ``fc`` and normalized by ``hidden_norm``
  (each layer reads them through its own key/value projections).
- Token embeddings and the LM head are the target's, frozen (DeepSpec trains
  frozen copies of them).

Training: the frozen target runs once over the clean sequence. Anchors are
response tokens whose next token is a response token too. Each anchor starts a
block ``[anchor token, [MASK] x (block_size - 1)]`` at the anchor's positions,
which sees the target features of the tokens before the anchor. Up to
``num_anchors`` anchors are sampled at random per sequence (blocks may
overlap), or every ``block_size``-th position is one (non-overlapping blocks).
The loss is the cross-entropy of draft token k = 0 .. block_size - 1 weighted
by exp(-k / loss_decay_gamma), over the targets of a block up to its first
non-response one. Evaluation reports the loss over blocks at every position and
the tokens per target forward pass of greedy decoding along the responses.

Refinement (``refine_steps`` > 1): the drafter runs several passes over a block.
Step 1 drafts from the [MASK]s; each later step writes the previous step's argmax
draft tokens into the block after the anchor (draft token k into position k + 1)
and drafts the block again. ``pattern`` sets what else a step reads of the one
before it:

- ``naive``: nothing else.
- ``learn_proj``: its output states. The state that drafted token k, through a
  learned linear projection shared by all positions (``refine_proj``, which
  starts at zero), is added to the embedding of token k at position k + 1.
- ``replace_mask``: its confidences. Draft tokens whose probability (the softmax
  maximum) is below ``remask_threshold`` stay [MASK].

Training sums the losses of all steps; no gradient flows into an earlier step
(its tokens, states, and confidences are detached). Evaluation reports that sum
and the greedy acceptance of the last step; decoding verifies the last step's
draft.

Unit blocks (``unit_block_size`` < ``block_size``): the drafter drafts a block's
``block_size`` tokens left to right in calls of ``unit_block_size`` tokens each
(the last call may draft fewer); the target then verifies them all at once. Call
1 is a DFlash block of ``unit_block_size`` positions: the anchor and [MASK]s.
Each later call holds the tokens the previous call drafted, at their positions,
followed by [MASK]s; its last token and its [MASK]s draft the next tokens. A call
attends, without a causal mask, to itself, to the target features of the tokens
before the anchor, and to the tokens (not the [MASK]s) of the earlier calls,
which decoding keeps in the drafter's cache until the block is drafted.

Training runs all calls of a block in one forward (`unit_layout`), with the
response's tokens where decoding has earlier draft tokens (teacher forcing). For
greedy decoding this is exact wherever it matters: a call's draft tokens can
only be accepted if every earlier one was, i.e. equals the target's greedy
token, which is the response's token in the target's self-distilled greedy data.
So evaluation's greedy acceptance is that of decoding with unit blocks.

Only the drafter is trained; checkpoints (`state_dict`) hold only the drafter.
It starts from random weights or from a DeepSpec DFlash checkpoint
(``init_drafter_path``).
"""

import copy
import functools
import os
from typing import NamedTuple

import torch
import torch.distributed as dist
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from torch import nn
from transformers import AutoModelForCausalLM, GenerationConfig, Qwen3Config
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
)

from src.models.common import LMOutput
from src.models.dspark_drafter import (
    DSparkDecoderLayer,
    backbone_forward,
    build_target_layer_ids,
    is_deepspec_drafter,
    load_drafter_config,
)
from src.models.speculative import (
    SpeculativeOutput,
    block_speculative_generate,
    sample_tokens,
)

ANCHOR_SAMPLING = ("random", "fixed")
PATTERNS = ("naive", "learn_proj", "replace_mask")


class Drafts(NamedTuple):
    """What a refinement pass reads of the pass before it, per block position
    (..., block_size); none of it carries gradient (`SEED._drafts`)."""

    tokens: torch.LongTensor  # argmax draft tokens
    confidence: torch.Tensor | None = None  # replace_mask: their probabilities
    states: torch.Tensor | None = None  # learn_proj: output states (..., hidden)


class UnitLayout(NamedTuple):
    """The slots of one block in training, in drafter-call order (`unit_layout`)."""

    offsets: torch.LongTensor  # (slots,) each slot's position after the anchor
    is_token: torch.BoolTensor  # (slots,) whether it holds a token (else [MASK])
    visible: torch.BoolTensor  # (slots, slots) which slots each slot attends to
    draft_slots: torch.LongTensor  # (block_size,) the slot that drafts token k


def unit_layout(block_size: int, unit_block_size: int) -> UnitLayout:
    """Slots of a block whose ``block_size`` draft tokens come from successive
    drafter calls of ``unit_block_size`` tokens each (the last may draft fewer).

    Draft token k is the token at offset k + 1 from the anchor (offset 0). The
    call that drafts tokens f .. f + n - 1 holds the anchor (the first call) or
    the previous call's draft tokens (offsets f - unit_block_size + 1 .. f),
    then [MASK]s at offsets f + 1 .. f + n - 1; the slot at offset k drafts token
    k (the call's last token, then its [MASK]s). A slot attends to all of its
    call and to the token slots, not the [MASK]s, of earlier calls. With
    ``unit_block_size == block_size`` this is a DFlash block: the anchor and
    ``block_size - 1`` [MASK]s, all visible to each other.
    """
    offsets, is_token, calls, draft_slots = [], [], [], []
    for call, first in enumerate(range(0, block_size, unit_block_size)):
        size = min(unit_block_size, block_size - first)
        num_tokens = unit_block_size if call else 1
        offsets += range(first - num_tokens + 1, first + size)
        is_token += [True] * num_tokens + [False] * (size - 1)
        calls += [call] * (num_tokens + size - 1)
        draft_slots += range(len(offsets) - size, len(offsets))
    calls, is_token = torch.tensor(calls), torch.tensor(is_token)
    visible = (calls[:, None] == calls) | ((calls < calls[:, None]) & is_token)
    return UnitLayout(
        torch.tensor(offsets), is_token, visible, torch.tensor(draft_slots)
    )


class Drafter(nn.Module):
    """DeepSpec's DFlash backbone (without embeddings and LM head). Parameter
    names match DeepSpec's checkpoints, except SEED's own ``refine_proj``."""

    def __init__(
        self, config: Qwen3Config, num_context_layers: int, refine_proj: bool = False
    ):
        """
        Args:
            config: The target's config with ``num_hidden_layers`` drafter layers.
            num_context_layers: Number of target layers whose states are read.
            refine_proj: Whether to add ``refine_proj`` (pattern ``learn_proj``):
                a linear map, starting at zero, from a pass's output states to
                the next pass's input embeddings.
        """
        super().__init__()
        self.layers = nn.ModuleList(
            DSparkDecoderLayer(config, i) for i in range(config.num_hidden_layers)
        )
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config)
        self.fc = nn.Linear(
            num_context_layers * config.hidden_size, config.hidden_size, bias=False
        )
        self.hidden_norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # Qwen3PreTrainedModel's initialization, as in DeepSpec (norms start at 1).
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=config.initializer_range)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        self.refine_proj = None
        if refine_proj:
            # Created after the loop and without drawing random numbers, so the
            # other weights are those of a drafter without it. At zero, the
            # refinement starts as the naive one.
            self.refine_proj = nn.utils.skip_init(
                nn.Linear, config.hidden_size, config.hidden_size, bias=False
            )
            nn.init.zeros_(self.refine_proj.weight)

    def forward(
        self,
        hidden_states: torch.Tensor,
        context: torch.Tensor,
        position_ids: torch.LongTensor,
        past_key_values: DynamicCache | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Normalized block states (`backbone_forward`)."""
        return backbone_forward(
            self, hidden_states, context, position_ids, past_key_values, attention_mask
        )


def _drop_target_weights(module, state_dict, prefix, local_metadata) -> None:
    """State dict post-hook: keep only the drafter (the target is frozen)."""
    for key in [key for key in state_dict if key.startswith(prefix + "target.")]:
        del state_dict[key]


class SEED(nn.Module):
    def __init__(
        self,
        pretrained_model_name_or_path: str,
        block_size: int = 7,
        num_draft_layers: int = 5,
        target_layer_ids: list[int] | None = None,
        mask_token_id: int = 151669,
        num_anchors: int = 512,
        anchor_sampling: str = "random",
        loss_decay_gamma: float | None = 4.0,
        torch_dtype: str | None = "bfloat16",
        refine_steps: int = 1,
        init_drafter_path: str | None = None,
        eval_chunk_size: int | None = None,
        pattern: str = "naive",
        remask_threshold: float = 0.5,
        unit_block_size: int | None = None,
    ):
        """
        Args:
            pretrained_model_name_or_path: Target (verifier) model id or path
                (a Qwen3 model).
            block_size: Positions per block: the anchor (at inference, the last
                verified token) and ``block_size - 1`` [MASK]s; it drafts
                ``block_size`` tokens, which the target verifies together.
            num_draft_layers: Number of drafter decoder layers.
            target_layer_ids: Target layers whose output states the drafter
                reads (-1: the embeddings); None: `build_target_layer_ids`.
            mask_token_id: Token whose (frozen) target embedding is the [MASK]
                input (151669: unused by Qwen3's tokenizer).
            num_anchors: Blocks per training sequence with random anchors.
            anchor_sampling: ``"random"``: up to ``num_anchors`` random anchors
                per sequence; ``"fixed"``: every ``block_size``-th position
                (``num_anchors`` is ignored).
            loss_decay_gamma: Draft token k = 0 .. block_size - 1 of a block gets
                loss weight exp(-k / loss_decay_gamma); None: uniform weights.
            torch_dtype: dtype to load the target weights in.
            refine_steps: Drafter passes per block (1: DFlash's single pass);
                each pass after the first re-drafts the block from the previous
                pass's argmax tokens.
            init_drafter_path: DeepSpec DFlash checkpoint (Hugging Face id or
                local directory) to start the drafter from; its block size may
                differ from ``block_size``. None: random initialization.
            eval_chunk_size: Blocks per drafter forward in evaluation (None:
                ``num_anchors``); it does not change the results.
            pattern: What a refinement pass reads of the pass before it besides
                its argmax draft tokens (`_block_embeddings`): ``"naive"``:
                nothing; ``"learn_proj"``: the output state that drafted each
                token, through the learned ``drafter.refine_proj``;
                ``"replace_mask"``: the tokens' probabilities, to put [MASK]
                in place of those below ``remask_threshold``.
            remask_threshold: The probability below which ``replace_mask``
                re-masks a draft token.
            unit_block_size: Draft tokens per drafter call (unit blocks): a
                block's ``block_size`` tokens come from successive calls, each
                conditioned on the tokens the earlier calls drafted (see the
                module docstring). None or ``block_size``: one call (DFlash).
        """
        super().__init__()
        if block_size < 1 or num_anchors < 1 or refine_steps < 1:
            raise ValueError("block_size, num_anchors, refine_steps must be positive.")
        if unit_block_size is not None and not 1 <= unit_block_size <= block_size:
            raise ValueError("unit_block_size must be in [1, block_size] (or None).")
        if unit_block_size == block_size:
            unit_block_size = None
        if unit_block_size is not None and refine_steps > 1:
            raise ValueError("unit_block_size does not combine with refine_steps.")
        if eval_chunk_size is not None and eval_chunk_size < 1:
            raise ValueError("eval_chunk_size must be positive (or None).")
        if pattern not in PATTERNS:
            raise ValueError(f"pattern must be one of {PATTERNS}.")
        if pattern != "naive" and refine_steps < 2:
            raise ValueError(f"pattern {pattern!r} needs refine_steps > 1.")
        if not 0 <= remask_threshold <= 1:
            raise ValueError("remask_threshold must be in [0, 1].")
        if anchor_sampling not in ANCHOR_SAMPLING:
            raise ValueError(f"anchor_sampling must be one of {ANCHOR_SAMPLING}.")
        if loss_decay_gamma is not None and not loss_decay_gamma > 0:
            raise ValueError("loss_decay_gamma must be positive (or None).")
        self.target = AutoModelForCausalLM.from_pretrained(
            pretrained_model_name_or_path,
            attn_implementation="sdpa",
            torch_dtype=torch_dtype,
        )
        self.target.requires_grad_(False)
        self.target.eval()
        config = self.target.config
        if config.model_type != "qwen3":
            raise ValueError(f"SEED's drafter supports Qwen3 targets, not {config}.")
        num_target_layers = config.num_hidden_layers
        if target_layer_ids is None:
            target_layer_ids = build_target_layer_ids(
                num_target_layers, num_draft_layers
            )
        target_layer_ids = [int(i) for i in target_layer_ids]
        if (
            not target_layer_ids
            or sorted(set(target_layer_ids)) != target_layer_ids
            or target_layer_ids[0] < -1
            or target_layer_ids[-1] >= num_target_layers - 1
        ):
            raise ValueError(
                "target_layer_ids must increase strictly, within "
                f"[-1, {num_target_layers - 2}]."
            )
        if not 0 <= mask_token_id < config.vocab_size:
            raise ValueError(f"mask_token_id must be in [0, {config.vocab_size}).")
        self.block_size = block_size
        self.target_layer_ids = target_layer_ids
        self.mask_token_id = mask_token_id
        self.num_anchors = num_anchors
        self.anchor_sampling = anchor_sampling
        self.loss_decay_gamma = loss_decay_gamma
        self.refine_steps = refine_steps
        self.eval_chunk_size = eval_chunk_size or num_anchors
        self.pattern = pattern
        self.remask_threshold = remask_threshold
        self.unit_block_size = unit_block_size
        layout = unit_layout(block_size, unit_block_size or block_size)
        self.register_buffer("slot_offsets", layout.offsets, persistent=False)
        self.register_buffer("slot_is_token", layout.is_token, persistent=False)
        self.register_buffer("slot_visible", layout.visible, persistent=False)
        self.register_buffer("draft_slots", layout.draft_slots, persistent=False)

        draft_config = copy.deepcopy(config)
        draft_config.num_hidden_layers = num_draft_layers
        self.drafter = Drafter(
            draft_config, len(target_layer_ids), refine_proj=pattern == "learn_proj"
        )
        if init_drafter_path is not None:
            self._load_deepspec_drafter(init_drafter_path)
        decay = torch.ones(block_size)
        if loss_decay_gamma is not None:
            decay = torch.exp(-torch.arange(block_size) / loss_decay_gamma)
        self.register_buffer("loss_weights", decay, persistent=False)
        self.register_state_dict_post_hook(_drop_target_weights)

    def _load_deepspec_drafter(self, path: str) -> None:
        """Load the drafter weights of a DeepSpec DFlash checkpoint. Its
        architecture, target layers, and mask token must match; its frozen copies
        of the embeddings and LM head must equal the target's (SEED uses the
        target's own)."""
        local_path = path if os.path.isdir(path) else snapshot_download(path)
        if not is_deepspec_drafter(local_path):
            raise ValueError(f"{path} is not a DeepSpec drafter.")
        config, target_config = load_drafter_config(local_path), self.target.config
        shared = (
            "hidden_size",
            "intermediate_size",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "rms_norm_eps",
            "rope_theta",
            "rope_scaling",
            "attention_bias",
        )
        if (
            config.num_hidden_layers != len(self.drafter.layers)
            or [int(i) for i in config.target_layer_ids] != self.target_layer_ids
            or int(config.mask_token_id) != self.mask_token_id
            or int(getattr(config, "markov_rank", 0))
            or getattr(config, "enable_confidence_head", False)
            or any(getattr(config, k) != getattr(target_config, k) for k in shared)
        ):
            raise ValueError(f"{path} does not match this drafter and target.")
        state = load_file(os.path.join(local_path, "model.safetensors"))
        for name, weight in (
            ("embed_tokens.weight", self.target.get_input_embeddings().weight),
            ("lm_head.weight", self.target.lm_head.weight),
        ):
            if not torch.equal(state.pop(name).to(weight), weight):
                raise ValueError(f"{path}: {name} differs from the target's.")
        # SEED's own refine_proj keeps its zero initialization.
        incompatible = self.drafter.load_state_dict(state, strict=False)
        if incompatible.unexpected_keys or (
            set(incompatible.missing_keys) - {"refine_proj.weight"}
        ):
            raise ValueError(f"{path}: drafter weights do not match ({incompatible}).")

    def train(self, mode: bool = True) -> "SEED":
        super().train(mode)
        self.target.eval()
        return self

    def _context_features(
        self, hidden_states: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """Target features the drafter reads (index 0 is the embeddings)."""
        return torch.cat([hidden_states[i + 1] for i in self.target_layer_ids], dim=-1)

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.LongTensor | None = None,
        context_mask: torch.LongTensor | None = None,
    ) -> LMOutput:
        """DeepSpec's DFlash loss on right-padded sequences, summed over the
        ``refine_steps`` drafter passes.

        ``context_mask`` marks prompt tokens; responses are the other non-padding
        tokens. Training uses the sampled anchors (`_sample_anchors`).
        Evaluation uses every anchor, ``eval_chunk_size`` blocks at a time, so
        its loss is deterministic, and also returns ``accepted_tokens``: the
        tokens each round of greedy decoding with the last step's drafts gains
        along the responses (`_greedy_rounds`).
        """
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        if context_mask is None:
            context_mask = torch.zeros_like(input_ids)
        response = attention_mask.bool() & ~context_mask.bool()

        # The target runs causally without a padding mask: with right padding,
        # padding is never visible to real tokens, and a block only sees the
        # features of tokens before its anchor, a response token.
        with torch.no_grad():
            hidden_states = self.target.model(
                input_ids=input_ids, use_cache=False, output_hidden_states=True
            ).hidden_states
            context = self._context_features(hidden_states)
            del hidden_states

        if self.training:
            anchors, keep = self._sample_anchors(response)
            total, drafts = 0.0, None
            for step in range(self.refine_steps):
                losses, weights, _, drafts = self._block_losses(
                    input_ids,
                    response,
                    context,
                    anchors,
                    keep,
                    prev_drafts=drafts,
                    return_drafts=step + 1 < self.refine_steps,
                )
                total = total + (losses * weights).sum()
            return LMOutput(loss=self._normalize(total, weights.sum()))

        anchors, keep = self._sample_anchors(response, every_anchor=True)
        total = weight = 0.0
        # Greedy acceptance of the block at each position (dummy anchors write to
        # the last position, which is never an anchor).
        accepted = torch.zeros_like(input_ids)
        for start in range(0, anchors.shape[1], self.eval_chunk_size):
            chunk_anchors = anchors[:, start : start + self.eval_chunk_size]
            chunk_keep = keep[:, start : start + self.eval_chunk_size]
            drafts = None
            for step in range(self.refine_steps):
                last = step + 1 == self.refine_steps
                losses, weights, chunk_accepted, drafts = self._block_losses(
                    input_ids,
                    response,
                    context,
                    chunk_anchors,
                    chunk_keep,
                    greedy=last,
                    prev_drafts=drafts,
                    return_drafts=not last,
                )
                total = total + (losses * weights).sum()
            weight = weight + weights.sum()
            accepted.scatter_(
                1,
                chunk_anchors.masked_fill(~chunk_keep, input_ids.shape[1] - 1),
                chunk_accepted,
            )
        return LMOutput(
            loss=self._normalize(total, weight),
            accepted_tokens=self._greedy_rounds(accepted, response),
        )

    def _block_losses(
        self,
        input_ids: torch.LongTensor,
        response: torch.BoolTensor,
        context: torch.Tensor,
        anchors: torch.LongTensor,
        keep: torch.BoolTensor,
        greedy: bool = False,
        prev_drafts: Drafts | None = None,
        return_drafts: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.LongTensor | None, Drafts | None]:
        """Per draft token of the blocks at ``anchors`` (batch, blocks): the
        cross-entropy and the loss weight (0 where unsupervised), both of shape
        (batch, blocks, block_size). With ``greedy``, also each block's greedy
        acceptance: its leading argmax draft tokens that equal the response.
        With ``return_drafts``, also what a refinement pass reads of this one
        (`Drafts` of shape (batch, blocks, block_size, ...)).

        A block's slots (`unit_layout`) are its anchor and [MASK]s or, with unit
        blocks, those of all its drafter calls, whose tokens are the response's
        (teacher forcing); one forward drafts all blocks.

        ``prev_drafts``, the previous pass's `Drafts`, makes this a refinement
        pass: they fill the blocks after their anchors in place of the [MASK]s
        (`_block_embeddings`)."""
        batch, seq_len = input_ids.shape
        device = input_ids.device
        # (batch, blocks, slots)
        slot_positions = anchors[..., None] + self.slot_offsets
        block_ids = input_ids.gather(
            1, slot_positions.clamp(max=seq_len - 1).flatten(1)
        ).view_as(slot_positions)
        block_ids = block_ids.masked_fill(
            ~self.slot_is_token | ~keep[..., None], self.mask_token_id
        )
        position_ids = torch.cat(
            [
                torch.arange(seq_len, device=device).expand(batch, -1),
                slot_positions.flatten(1),
            ],
            dim=1,
        )
        hidden = self.drafter(
            self._block_embeddings(block_ids, prev_drafts).flatten(1, 2),
            context,
            position_ids,
            attention_mask=self._block_attention_mask(anchors, keep, seq_len),
        )
        # The state of the slot that drafts each token: (batch, blocks, block_size, ·).
        hidden = hidden.unflatten(1, slot_positions.shape[1:])[:, :, self.draft_slots]
        logits = self.target.lm_head(hidden)

        # Draft token k of a block is the token after position anchor + k. A
        # block is supervised up to its first label past the end or outside the
        # response (DeepSpec's eval mask).
        label_positions = anchors[..., None] + torch.arange(
            1, self.block_size + 1, device=device
        )  # (batch, blocks, block_size)
        safe_positions = label_positions.clamp(max=seq_len - 1).flatten(1)
        labels = input_ids.gather(1, safe_positions).view_as(label_positions)
        supervised = (
            (label_positions < seq_len)
            & response.gather(1, safe_positions).view_as(label_positions)
            & keep[..., None]
        )
        supervised = supervised.long().cumprod(dim=-1).bool()
        token_losses = nn.functional.cross_entropy(
            logits.flatten(0, 2).float(), labels.flatten(), reduction="none"
        ).view_as(label_positions)
        accepted = drafts = None
        if greedy or return_drafts:
            with torch.no_grad():
                tokens = logits.argmax(dim=-1)
                if greedy:
                    matches = (tokens == labels) & supervised
                    accepted = matches.long().cumprod(dim=-1).sum(dim=-1)
            if return_drafts:
                drafts = self._drafts(tokens, logits, hidden)
        return token_losses, supervised * self.loss_weights, accepted, drafts

    def _drafts(
        self, tokens: torch.LongTensor, logits: torch.Tensor, hidden: torch.Tensor
    ) -> Drafts:
        """What the next refinement pass reads of a pass with argmax draft
        tokens ``tokens`` (..., block_size), ``logits``, and output states
        ``hidden`` (..., block_size, ·): the tokens and, by ``pattern``, their
        probabilities (``replace_mask``) or the states (``learn_proj``)."""
        confidence = states = None
        if self.pattern == "replace_mask":
            with torch.no_grad():
                confidence = torch.softmax(logits, dim=-1, dtype=torch.float32)
                confidence = confidence.amax(dim=-1)
        elif self.pattern == "learn_proj":
            states = hidden.detach()
        return Drafts(tokens, confidence, states)

    def _block_embeddings(
        self, block_ids: torch.LongTensor, prev_drafts: Drafts | None = None
    ) -> torch.Tensor:
        """Input embeddings of blocks ``block_ids`` (..., block_size), whose
        position 0 holds the anchor and the rest [MASK]s.

        In a refinement pass, the previous pass's ``prev_drafts`` fill the rest:
        draft token k goes into position k + 1, except where ``pattern`` is
        ``replace_mask`` and its probability is below ``remask_threshold`` (it
        stays [MASK]). With ``learn_proj``, ``drafter.refine_proj`` of the
        output state that drafted token k is added to its embedding.
        """
        if prev_drafts is None:
            return self.target.model.embed_tokens(block_ids)
        tokens = prev_drafts.tokens[..., :-1]
        if self.pattern == "replace_mask":
            unsure = prev_drafts.confidence[..., :-1] < self.remask_threshold
            tokens = tokens.masked_fill(unsure, self.mask_token_id)
        embeddings = self.target.model.embed_tokens(
            torch.cat([block_ids[..., :1], tokens], dim=-1)
        )
        if self.pattern == "learn_proj":
            states = self.drafter.refine_proj(prev_drafts.states[..., :-1, :])
            embeddings = torch.cat(
                [embeddings[..., :1, :], embeddings[..., 1:, :] + states], dim=-2
            )
        return embeddings

    @staticmethod
    def _greedy_rounds(
        accepted: torch.LongTensor, response: torch.BoolTensor
    ) -> torch.LongTensor:
        """Tokens gained by each round of greedy decoding along every response,
        given the greedy acceptance ``accepted`` of the block at each position.

        For responses that are the target's own greedy output (as the greedy
        self-distilled data), these are the rounds of real greedy decoding: the
        first block starts at the first response token (the target's prefill
        token); a round gains its accepted draft tokens plus one target token,
        which starts the next block; decoding ends at the last response token.
        """
        has_response = response.any(dim=1).tolist()
        firsts = response.int().argmax(dim=1).tolist()
        lasts = (response.shape[1] - 1 - response.flip(1).int().argmax(dim=1)).tolist()
        rounds = []
        for row, ok, position, last in zip(
            accepted.tolist(), has_response, firsts, lasts
        ):
            while ok and position < last:
                rounds.append(row[position] + 1)
                position += rounds[-1]
        return torch.tensor(rounds, dtype=torch.long, device=accepted.device)

    def _normalize(self, total: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """The weighted mean ``total / weight``. In distributed training, the
        weight is summed over ranks and the mean scaled by the world size, which
        DDP's gradient averaging cancels (DeepSpec's `compute_dspark_loss`)."""
        if self.training and dist.is_available() and dist.is_initialized():
            world_size = dist.get_world_size()
            if world_size > 1:
                weight = weight.detach().clone()
                dist.all_reduce(weight)
                return total / (weight + 1e-6) * world_size
        return total / (weight + 1e-6)

    def _sample_anchors(
        self, response: torch.BoolTensor, every_anchor: bool = False
    ) -> tuple[torch.LongTensor, torch.BoolTensor]:
        """Anchor positions of shape (batch, blocks), ascending, and which of
        them are real; dummy anchors (position 0) pad rows with fewer anchors.

        Candidates are response tokens followed by a response token. Training
        takes them as ``anchor_sampling`` says; random sampling is DeepSpec's
        `sample_anchor_positions`, keeping only as many blocks as the batch
        needs. ``every_anchor`` takes every candidate.
        """
        batch, seq_len = response.shape
        device = response.device
        if seq_len < 2:
            no_anchor = torch.zeros((batch, 1), dtype=torch.long, device=device)
            return no_anchor, no_anchor.bool()
        candidate = response[:, :-1] & response[:, 1:]
        positions = torch.arange(seq_len - 1, device=device)
        if not every_anchor and self.anchor_sampling == "fixed":
            candidate = candidate & (positions % self.block_size == 0)
        counts = candidate.sum(dim=1)
        num_blocks = int(counts.max())
        if not every_anchor and self.anchor_sampling == "random":
            num_blocks = min(num_blocks, self.num_anchors)
            scores = torch.rand(candidate.shape, device=device)
        else:
            scores = torch.zeros(candidate.shape, device=device)
        num_blocks = max(num_blocks, 1)
        order = scores.masked_fill(~candidate, 2.0).argsort(dim=1)[:, :num_blocks]
        anchors = (
            torch.where(candidate, positions, seq_len + 1)
            .gather(1, order)
            .sort(dim=1)
            .values
        )
        keep = torch.arange(num_blocks, device=device) < counts[:, None]
        return anchors.masked_fill(~keep, 0), keep

    def _block_attention_mask(
        self, anchors: torch.LongTensor, keep: torch.BoolTensor, seq_len: int
    ) -> torch.BoolTensor:
        """Training mask of shape (batch, 1, blocks * slots, seq_len + blocks *
        slots); keys are the target features, then the blocks' slots.

        As DeepSpec's `create_dspark_attention_mask`, a block sees the features
        of the tokens before its anchor and, of itself, what its layout allows
        (`unit_layout`; all of a DFlash block); a dummy block sees only itself
        (an all-masked row would make SDPA return NaN).
        """
        batch, num_blocks = anchors.shape
        num_slots = self.slot_offsets.numel()
        query_anchors = anchors.repeat_interleave(num_slots, dim=1)
        query_keep = keep.repeat_interleave(num_slots, dim=1)
        context = (
            torch.arange(seq_len, device=anchors.device) < query_anchors[..., None]
        )
        context = context & query_keep[..., None]
        query = torch.arange(num_blocks * num_slots, device=anchors.device)
        block, slot = query // num_slots, query % num_slots
        own_block = (block[:, None] == block[None, :]) & self.slot_visible[
            slot[:, None], slot[None, :]
        ]
        return torch.cat([context, own_block.expand(batch, -1, -1)], dim=-1)[:, None]

    def _draft(
        self,
        block,
        context,
        position_ids,
        draft_cache,
        start,
        temperature,
        refine_steps=1,
    ):
        """Draft tokens after `block[:, 0]`, and their logits (DeepSpec's DFlash
        proposal: every block position samples independently). Each of the
        ``refine_steps - 1`` later passes re-drafts the block from the previous
        pass's drafts (`_block_embeddings`, by ``pattern``); the last pass's
        tokens are sampled and returned."""
        drafts = None
        for step in range(refine_steps):
            hidden = self.drafter(
                self._block_embeddings(block, drafts),
                context,
                position_ids[:, draft_cache.get_seq_length() : start + block.shape[1]],
                past_key_values=draft_cache,
            )
            draft_cache.crop(start)
            logits = self.target.lm_head(hidden)
            if step + 1 < refine_steps:
                drafts = self._drafts(logits.argmax(dim=-1), logits, hidden)
                context = context[:, :0]  # now cached up to `start`
        return sample_tokens(logits, temperature), logits

    def _draft_units(
        self,
        block,
        context,
        position_ids,
        draft_cache,
        start,
        temperature,
        unit_block_size,
    ):
        """Draft tokens after `block[:, 0]`, and their logits, in drafter calls
        of ``unit_block_size`` tokens each (unit blocks; see the module
        docstring). A call drafts from its tokens (the anchor, or the previous
        call's draft tokens), [MASK]s, the target features, and, through
        ``draft_cache``, the tokens of the earlier calls; every block position
        samples once, as in DeepSpec's DFlash proposal."""
        tokens, logits = [], []
        inputs = block[:, :1]  # tokens of this call, not yet in the cache
        for first in range(0, block.shape[1], unit_block_size):
            size = min(unit_block_size, block.shape[1] - first)
            # Tokens at positions start + first - len(inputs) + 1 .. start +
            # first, then [MASK]s up to start + first + size - 1.
            unit = torch.cat([inputs, block[:, first + 1 : first + size]], dim=1)
            hidden = self.drafter(
                self.target.model.embed_tokens(unit),
                context,
                position_ids[:, draft_cache.get_seq_length() : start + first + size],
                past_key_values=draft_cache,
            )
            draft_cache.crop(start + first + 1)  # keep the tokens, not the [MASK]s
            unit_logits = self.target.lm_head(hidden[:, -size:])
            inputs = sample_tokens(unit_logits, temperature)
            tokens.append(inputs)
            logits.append(unit_logits)
            context = context[:, :0]  # now cached
        draft_cache.crop(start)
        return torch.cat(tokens, dim=1), torch.cat(logits, dim=1)

    @torch.inference_mode()
    def generate(
        self,
        inputs: torch.LongTensor,
        generation_config: GenerationConfig | None = None,
        max_new_tokens: int | None = None,
        block_size: int | None = None,
        refine_steps: int | None = None,
        unit_block_size: int | None = None,
    ) -> SpeculativeOutput:
        """Block speculative decoding of one prompt of shape (1, length), as the
        DSpark/DFlash baselines (`block_speculative_generate`).

        With ``generation_config.do_sample`` this samples exactly from the
        target at ``generation_config.temperature``; otherwise it matches
        greedy decoding with the target. Stops at the first EOS of
        ``generation_config`` (or of the target) or after ``max_new_tokens``.

        Args:
            block_size: Positions per drafted block, which drafts that many
                tokens (default: the training block size).
            refine_steps: Drafter passes per block (default: the training
                ``refine_steps``).
            unit_block_size: Draft tokens per drafter call (default: the
                training ``unit_block_size``); None or at least ``block_size``:
                one call per block.
        """
        if block_size is None:
            block_size = self.block_size
        if refine_steps is None:
            refine_steps = self.refine_steps
        if unit_block_size is None:
            unit_block_size = self.unit_block_size
        if refine_steps < 1 or (unit_block_size is not None and unit_block_size < 1):
            raise ValueError("refine_steps and unit_block_size must be positive.")
        draft = functools.partial(self._draft, refine_steps=refine_steps)
        if unit_block_size is not None and unit_block_size < block_size:
            if refine_steps > 1:
                raise ValueError("unit_block_size does not combine with refine_steps.")
            draft = functools.partial(
                self._draft_units, unit_block_size=unit_block_size
            )
        return block_speculative_generate(
            self.target,
            inputs,
            generation_config,
            max_new_tokens,
            block_size=block_size,
            mask_token_id=self.mask_token_id,
            context_features=self._context_features,
            draft=draft,
            name="SEED",
        )
