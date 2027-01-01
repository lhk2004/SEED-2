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

The predictor reads the anchor and the encoder state immediately before it,
then conditions the suffix on the predicted anchor. The optional narrow
Transformer also exchanges information causally within this block. Revisions
reuse the anchor and recompute the whole suffix from the new token embeddings.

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

from src.models.jacobi import jacobi_inputs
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
        self._revision_anchor = None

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

    def _drafter_input_ids(
        self, input_ids: torch.LongTensor, start: int
    ) -> torch.LongTensor:
        """The first pass has no clean inputs after the anchor."""
        tokens, _ = jacobi_inputs(
            input_ids,
            self.block_size,
            self.fully_noised_prob,
            training=self.training,
            start=start,
            first_pass=True,
        )
        return tokens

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
        length, d = token_embeds.shape[-2:]
        dtype = self.predictor.w1.weight.dtype
        blocks = token_embeds.reshape(-1, length, d).to(dtype)
        anchor = self.predictor.jacobi_anchor(
            blocks[:, :1], context.reshape(-1, d).to(dtype)
        )
        # _block_step_logits and _draft_block start each round here.
        self._revision_anchor = anchor
        states = self.predictor.jacobi_states(anchor, blocks[:, 1:])
        return states.view_as(token_embeds).to(token_embeds.dtype)

    def _revised_states(
        self, states: torch.Tensor, drafts: torch.LongTensor, block_size: int
    ) -> torch.Tensor:
        """Use each block's first K-1 outputs as its K-1 new suffix inputs.

        Padding is only on the right of the final partial block. Causal attention
        inside the predictor must never see a token from a neighboring block.
        """
        batch, length = drafts.shape
        if self._revision_anchor is None:
            raise RuntimeError("Start a draft before revising it.")
        padded = nn.functional.pad(drafts, (0, -length % block_size))
        suffix = padded.reshape(-1, block_size)[:, :-1]
        embeds = self.target.model.embed_tokens(suffix)
        revised = self.predictor.jacobi_states(
            self._revision_anchor, embeds.to(self.predictor.w1.weight.dtype)
        )
        return revised.view(batch, -1, states.shape[-1])[:, :length].to(states.dtype)

    # ---- Loss

    def _loss_step_logits(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.LongTensor,
        past_key_values: DynamicCache,
    ) -> list[torch.Tensor]:
        """One pass over blocks with random clean prefixes."""
        drafter_ids, _ = jacobi_inputs(
            input_ids, self.block_size, self.fully_noised_prob, training=self.training
        )
        states = self._block_inputs_embeds(drafter_ids, 0)
        # Forcing has no revisions. Do not retain a graph across minibatches.
        self._revision_anchor = None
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
