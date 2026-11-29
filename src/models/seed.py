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

Only the drafter is trained; checkpoints (`state_dict`) hold only the drafter.
"""

import copy

import torch
import torch.distributed as dist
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
)
from src.models.speculative import (
    SpeculativeOutput,
    block_speculative_generate,
    sample_tokens,
)

ANCHOR_SAMPLING = ("random", "fixed")


class Drafter(nn.Module):
    """DeepSpec's DFlash backbone (without embeddings and LM head). Parameter
    names match DeepSpec's checkpoints."""

    def __init__(self, config: Qwen3Config, num_context_layers: int):
        """
        Args:
            config: The target's config with ``num_hidden_layers`` drafter layers.
            num_context_layers: Number of target layers whose states are read.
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
    ):
        """
        Args:
            pretrained_model_name_or_path: Target (verifier) model id or path
                (a Qwen3 model).
            block_size: Positions per block: the anchor (at inference, the last
                verified token) and ``block_size - 1`` [MASK]s.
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
        """
        super().__init__()
        if block_size < 1 or num_anchors < 1:
            raise ValueError("block_size and num_anchors must be positive.")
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

        draft_config = copy.deepcopy(config)
        draft_config.num_hidden_layers = num_draft_layers
        self.drafter = Drafter(draft_config, len(target_layer_ids))
        decay = torch.ones(block_size)
        if loss_decay_gamma is not None:
            decay = torch.exp(-torch.arange(block_size) / loss_decay_gamma)
        self.register_buffer("loss_weights", decay, persistent=False)
        self.register_state_dict_post_hook(_drop_target_weights)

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
        """DeepSpec's DFlash loss on right-padded sequences.

        ``context_mask`` marks prompt tokens; responses are the other non-padding
        tokens. Training uses the sampled anchors (`_sample_anchors`).
        Evaluation uses every anchor, ``num_anchors`` blocks at a time, so its
        loss is deterministic, and also returns ``accepted_tokens``: the tokens
        each round of greedy decoding gains along the responses
        (`_greedy_rounds`).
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
            losses, weights, _ = self._block_losses(
                input_ids, response, context, anchors, keep
            )
            return LMOutput(
                loss=self._normalize((losses * weights).sum(), weights.sum())
            )

        anchors, keep = self._sample_anchors(response, every_anchor=True)
        total = weight = 0.0
        # Greedy acceptance of the block at each position (dummy anchors write to
        # the last position, which is never an anchor).
        accepted = torch.zeros_like(input_ids)
        for start in range(0, anchors.shape[1], self.num_anchors):
            chunk_anchors = anchors[:, start : start + self.num_anchors]
            chunk_keep = keep[:, start : start + self.num_anchors]
            losses, weights, chunk_accepted = self._block_losses(
                input_ids, response, context, chunk_anchors, chunk_keep, greedy=True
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.LongTensor | None]:
        """Per draft token of the blocks at ``anchors`` (batch, blocks): the
        cross-entropy and the loss weight (0 where unsupervised), both of shape
        (batch, blocks, block_size). With ``greedy``, also each block's greedy
        acceptance: its leading argmax draft tokens that equal the response."""
        batch, seq_len = input_ids.shape
        device = input_ids.device
        draft_positions = anchors[..., None] + torch.arange(
            self.block_size, device=device
        )  # (batch, blocks, block_size)
        block_ids = torch.full_like(draft_positions, self.mask_token_id)
        block_ids[..., 0] = torch.where(
            keep, input_ids.gather(1, anchors), self.mask_token_id
        )
        position_ids = torch.cat(
            [
                torch.arange(seq_len, device=device).expand(batch, -1),
                draft_positions.flatten(1),
            ],
            dim=1,
        )
        hidden = self.drafter(
            self.target.model.embed_tokens(block_ids.flatten(1)),
            context,
            position_ids,
            attention_mask=self._block_attention_mask(anchors, keep, seq_len),
        )
        logits = self.target.lm_head(hidden)

        # Draft token k of a block is the token after position anchor + k. A
        # block is supervised up to its first label past the end or outside the
        # response (DeepSpec's eval mask).
        label_positions = draft_positions + 1
        safe_positions = label_positions.clamp(max=seq_len - 1).flatten(1)
        labels = input_ids.gather(1, safe_positions).view_as(label_positions)
        supervised = (
            (label_positions < seq_len)
            & response.gather(1, safe_positions).view_as(label_positions)
            & keep[..., None]
        )
        supervised = supervised.long().cumprod(dim=-1).bool()
        token_losses = nn.functional.cross_entropy(
            logits.flatten(0, 1).float(), labels.flatten(), reduction="none"
        ).view_as(label_positions)
        accepted = None
        if greedy:
            with torch.no_grad():
                matches = logits.argmax(dim=-1).view_as(labels) == labels
                accepted = (matches & supervised).long().cumprod(dim=-1).sum(dim=-1)
        return token_losses, supervised * self.loss_weights, accepted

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
        """Training mask of shape (batch, 1, blocks * block_size, seq_len +
        blocks * block_size); keys are the target features, then the blocks.

        As DeepSpec's `create_dspark_attention_mask`, a block sees the features
        of the tokens before its anchor and all of itself; a dummy block sees
        only itself (an all-masked row would make SDPA return NaN).
        """
        batch, num_blocks = anchors.shape
        query_anchors = anchors.repeat_interleave(self.block_size, dim=1)
        query_keep = keep.repeat_interleave(self.block_size, dim=1)
        context = (
            torch.arange(seq_len, device=anchors.device) < query_anchors[..., None]
        )
        context = context & query_keep[..., None]
        block = (
            torch.arange(num_blocks * self.block_size, device=anchors.device)
            // self.block_size
        )
        own_block = (block[:, None] == block[None, :]).expand(batch, -1, -1)
        return torch.cat([context, own_block], dim=-1)[:, None]

    def _draft(self, block, context, position_ids, draft_cache, start, temperature):
        """Draft tokens after `block[:, 0]`, and their logits (DeepSpec's DFlash
        proposal: every block position samples independently)."""
        hidden = self.drafter(
            self.target.model.embed_tokens(block),
            context,
            position_ids[:, draft_cache.get_seq_length() : start + block.shape[1]],
            past_key_values=draft_cache,
        )
        draft_cache.crop(start)
        logits = self.target.lm_head(hidden)
        return sample_tokens(logits, temperature), logits

    @torch.inference_mode()
    def generate(
        self,
        inputs: torch.LongTensor,
        generation_config: GenerationConfig | None = None,
        max_new_tokens: int | None = None,
        block_size: int | None = None,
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
        """
        return block_speculative_generate(
            self.target,
            inputs,
            generation_config,
            max_new_tokens,
            block_size=self.block_size if block_size is None else block_size,
            mask_token_id=self.mask_token_id,
            context_features=self._context_features,
            draft=self._draft,
            name="SEED",
        )
