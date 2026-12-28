"""SEED-LoRA-Jacobi with self-refinement, trained by Jacobi forcing as in JetSpec++.

The drafter (arXiv:2610.19792, Section 4.3) drafts a block by Jacobi iterations: every
pass reads one token per position and predicts all next tokens at once with causal
attention, and the next pass reads the tokens predicted by this one. The first pass
has no draft to read, so it reads noise tokens from the text so far.

During these iterations a block typically has a correct beginning and a wrong rest.
Training builds such blocks directly, instead of running the drafter several times:

    clean prefix length m = 0:   A  r1 r2 r3 ...
                        m = 1:   A  B  r2 r3 ...
                        m = 2:   A  B  C  r3 ...

A is the anchor (the block's first token, the last verified one at inference), B, C, ...
are the true tokens after it, and every r_i is a copy of the token at an independent,
uniformly random position of the sequence up to and including the anchor. Every block
draws its own m: 0 with probability ``fully_noised_prob`` (the input of the first pass),
else uniform on 1, ..., block_size - 1. There is one drafter pass per training step,
whatever ``num_steps`` is.

The loss is the forward KL divergence KL(p ‖ q) at temperature 1, averaged over all
trained positions, where q is the drafter's next-token distribution and p the target's
after the true tokens up to that position (from the target forward pass that runs
anyway for the KV cache). JetSpec++ gives all positions the same weight, which is
``loss_decay_gamma=None`` here.

As in `SEEDPredHid`, the drafter reads predicted hidden states instead of token
embeddings. Position k's state comes from its own input token y_k, the anchor's state,
and the learned vector p_k of its offset (`HiddenStatePredictor.block_states`):

    z_0 = P(e(A), H[token before A], p_0),    z_k = P(e(y_k), z_0, p_k),    k > 0,
    P(e, h, p) = W2 SiLU(W1 [RMSNorm(e) ‖ RMSNorm(h)] + p),

so a block's input depends only on its current tokens, clean, noise, or drafted. This
needs a predictor trained with CHOICE=jacobi of
bash_scripts/train_hidden_state_predictor.sh.

Differences from JetSpec++ that remain: a position predicts the token after its input
token, as in the rest of this repository, so a block of 16 positions drafts 16 tokens
(there, a position predicts its own token again and 16 positions draft 15); the blocks
tile the sequence (there, up to 512 random anchors per sequence); and the parts of
JetSpec++ outside the drafter's training (context refresh, anchor replacement,
drafting during verification) are not implemented.
"""

import torch
from torch import nn
from transformers.cache_utils import DynamicCache

from src.models.seed_jacobi_pred_hid import SEEDJacobiPredHid


class SEEDJacobiForcing(SEEDJacobiPredHid):
    def __init__(self, fully_noised_prob: float = 0.25, **kwargs):
        """
        Args:
            fully_noised_prob: Probability that a training block has no clean token
                after its anchor. JetSpec++ uses 0.25.
            **kwargs: Arguments of `SEEDJacobiPredHid`. ``num_steps`` is the number of
                drafter passes per block in evaluation and decoding (JetSpec++'s J is
                ``num_steps - 1``); training does not depend on it.
        """
        if not 0 <= fully_noised_prob <= 1:
            raise ValueError("fully_noised_prob must be in [0, 1].")
        super().__init__(**kwargs)
        if self.block_size < 2:
            raise ValueError("Jacobi forcing needs block_size >= 2.")
        self.fully_noised_prob = fully_noised_prob

    def _check_predictor_mode(self, config: dict | None) -> None:
        if self.predictor.reads_tokens is None:
            raise ValueError(
                "The predictor does not read the tokens of a block, which Jacobi "
                "forcing needs; train one with CHOICE=jacobi "
                "(bash_scripts/train_hidden_state_predictor.sh). CHOICE=jacobi runs "
                "from before December 28, 2026 are CHOICE=diffusion predictors."
            )
        self._check_num_offsets()

    # ---- Drafter input tokens

    def _generator(
        self, input_ids: torch.LongTensor, start: int
    ) -> torch.Generator | None:
        """Source of the random blocks: the global one in training. In evaluation, one
        seeded by the batch, so that all evaluations of a run use the same blocks and
        do not change the random numbers that training draws."""
        if self.training:
            return None
        generator = torch.Generator(device=input_ids.device)
        return generator.manual_seed(int(input_ids.sum()) + start)

    def _mixed_input_ids(
        self,
        input_ids: torch.LongTensor,
        start: int,
        clean_lengths: torch.LongTensor,
        generator: torch.Generator | None,
    ) -> torch.LongTensor:
        """Tokens at positions ``start``, ``start + 1``, ..., in blocks from ``start``
        on: true up to offset m of a block, noise after it.

        Args:
            clean_lengths: m of every block, shape (batch, num_blocks).
        """
        batch_size, seq_len = input_ids.shape
        positions = torch.arange(start, seq_len, device=input_ids.device)
        offsets = (positions - start) % self.block_size
        anchors = positions - offsets
        uniform = torch.rand(
            batch_size, len(positions), device=input_ids.device, generator=generator
        )
        # `minimum`: the product can round up to anchors + 1, a token of the block.
        sources = torch.minimum((uniform * (anchors + 1)).long(), anchors)
        clean = (
            offsets
            <= clean_lengths.repeat_interleave(self.block_size, dim=1)[
                :, : len(positions)
            ]
        )
        return torch.where(clean, input_ids[:, start:], input_ids.gather(1, sources))

    def _drafter_input_ids(
        self, input_ids: torch.LongTensor, start: int
    ) -> torch.LongTensor:
        """Input tokens of the first pass over every block: only the anchor is true."""
        num_blocks = -(-(input_ids.shape[1] - start) // self.block_size)
        return self._mixed_input_ids(
            input_ids,
            start,
            input_ids.new_zeros(input_ids.shape[0], num_blocks),
            self._generator(input_ids, start),
        )

    def _start_block(
        self, block: torch.LongTensor, verified_ids: torch.LongTensor
    ) -> None:
        """The last verified token, then noise tokens (see `SEEDDiffusion`). They are
        drawn independently of the acceptance tests, so the output distribution stays
        exactly the target's."""
        super()._start_block(block, verified_ids)
        sources = torch.randint(
            verified_ids.shape[1], (block.shape[1] - 1,), device=block.device
        )
        block[:, 1:] = verified_ids[:, sources]

    # ---- Predicted states of the input tokens

    def _draft_states(
        self, token_embeds: torch.Tensor, context: torch.Tensor
    ) -> torch.Tensor:
        """Predicted states of a block's n input tokens (the module docstring's z_k).

        Args:
            token_embeds: Shape (..., n, d).
            context: Shape (..., d).

        Returns:
            Shape (..., n, d).
        """
        length = token_embeds.shape[-2]
        if length > self.predictor.num_offsets:
            raise ValueError(
                f"The predictor was trained for blocks of {self.predictor.num_offsets} "
                f"positions; it cannot fill one of {length}."
            )
        dtype = self.predictor.w1.weight.dtype
        states = self.predictor.block_states(token_embeds.to(dtype), context.to(dtype))
        return states.to(token_embeds.dtype)

    def _revised_states(
        self, states: torch.Tensor, drafts: torch.LongTensor, block_size: int
    ) -> torch.Tensor:
        """`_draft_states` of the blocks [anchor, their drafts], given the ``states`` of
        the pass that made ``drafts``, whose anchor states z_0 are still valid. See
        `SEEDDiffusionPredHid._revised_states` for the arguments."""
        embeds = self.target.model.embed_tokens(drafts[:, :-1])
        dtype = self.predictor.w1.weight.dtype
        positions = torch.arange(states.shape[1], device=states.device)
        offsets = positions % block_size
        anchor_states = states[:, positions - offsets]
        revised = self.predictor(
            embeds.to(dtype), anchor_states[:, 1:].to(dtype), offsets=offsets[1:]
        ).to(states.dtype)
        return torch.where(
            (offsets == 0)[:, None],
            states,
            torch.cat([states[:, :1], revised], dim=1),
        )

    # ---- Loss

    def _loss_step_logits(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.LongTensor,
        past_key_values: DynamicCache,
    ) -> list[torch.Tensor]:
        """One pass over blocks with random clean prefixes."""
        generator = self._generator(input_ids, 0)
        shape = (input_ids.shape[0], -(-input_ids.shape[1] // self.block_size))
        device = input_ids.device
        clean_lengths = torch.randint(
            1, self.block_size, shape, device=device, generator=generator
        )
        fully_noised = (
            torch.rand(shape, device=device, generator=generator)
            < self.fully_noised_prob
        )
        drafter_ids = self._mixed_input_ids(
            input_ids, 0, clean_lengths.masked_fill(fully_noised, 0), generator
        )
        states = self._block_inputs_embeds(drafter_ids, 0)
        return [
            self._block_logits(input_ids, attention_mask, past_key_values, 0, states)
        ]

    def _loss(
        self,
        step_logits: list[torch.Tensor],
        input_ids: torch.LongTensor,
        mask: torch.LongTensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """Forward KL divergence from the target's next-token distributions."""
        (logits,) = step_logits
        trained = mask.bool()
        with torch.no_grad():
            target_logits = self.target.lm_head(hidden_states[:, :-1][trained])
            target_probs = target_logits.float().softmax(dim=-1)
            entropy = torch.special.entr(target_probs).sum(dim=-1)
        # KL(p || q) = cross-entropy(p, q) - entropy(p)
        divergences = (
            nn.functional.cross_entropy(
                logits[:, :-1][trained].float(), target_probs, reduction="none"
            )
            - entropy
        )
        weights = self._loss_weights(mask.shape[1], mask.device)
        if weights is None:
            return divergences.mean()
        weights = weights.expand_as(mask)[trained]
        return (weights * divergences).sum() / weights.sum()
