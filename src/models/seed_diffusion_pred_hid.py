"""SEED-LoRA-Diffusion whose drafter reads predicted hidden states.

`SEEDDiffusion` feeds its drafter a block of raw token embeddings: the last
verified token (the anchor), then ``block_size - 1`` [MASK]s. The drafter's layers
were copied from the target's top ``N = num_draft_layers`` layers (of ``L``), which
read the output of target layer ``L - N`` (the "encoder output" H) instead. Here a
pretrained `HiddenStatePredictor` estimates H for every position of the block, all
at once, and the drafter reads these estimates in place of the embeddings:

    z_k = W2 SiLU(W1 [RMSNorm(e(anchor)) ‖ RMSNorm(H[token before the anchor])] + p_k),
    k = 0, ..., block_size - 1.

The tokens at k > 0 are what the block is about to draft, so the predictor cannot
read them: one that reads each position's own token (CHOICE=chain or jacobi of
bash_scripts/train_hidden_state_predictor.sh) would get e([MASK]), which it never
saw in training. The predictor must therefore be trained with CHOICE=diffusion, where
z_k depends on the anchor and on the offset k (through the learned p_k). The [MASK]
embedding is not used at all.

Self-refinement (``num_steps`` > 1): the drafter runs ``num_steps`` times on a block
before the target verifies it, and each run after the first revises the draft of the
run before. Once the block has a draft d_1, d_2, ... (d_k is the output at offset
k - 1), offset k > 0 has an input token, d_k, and the predictor turns it into a state
like any other token: from its embedding and the state of the token before it,

    z_k <- W2 SiLU(W1 [RMSNorm(e(d_k)) ‖ RMSNorm(z_{k-1})] + p_0),    k > 0,

for all k at once, with the z_{k-1} of the previous run (z_0 does not change). This is
the predictor's formula for k = 0, the state of a token that directly follows its
context, so it needs no new parameters and takes the same predictors. Their own
training only showed them true contexts H there, not predicted ones, so with
``num_steps`` > 1 the predictor should be trained along (``train_predictor``). The
drafter then reads the new states as it did the first ones.

These updates are Jacobi iterations on the equations z_k = P(e(d_k), z_{k-1}),
d_{k+1} = argmax of the drafter's output at offset k. With causal attention
(`SEEDJacobiPredHid`), the first s drafts are therefore final after s runs, and equal
those of the same drafter used one token at a time.

Training makes the same runs on every training block. A run reads the argmax tokens of
the run before, never the true ones, and always predicts the true next tokens; the
loss is the mean over the runs. The tokens pass no gradient from one run to the
previous one, the states do (into the predictor, if it is trained).

Everything else is inherited: loading (and optionally training) the predictor and
keeping H next to the KV cache from `SEEDPredHid`; the block attention mask, the
loss decay, and drafting whole blocks (`generate`) from `SEEDDiffusion`.
"""

import torch
from transformers.cache_utils import DynamicCache

from src.models.seed import SpeculativeOutput, cache_length
from src.models.seed_diffusion import SEEDDiffusion, crop_cache
from src.models.seed_pred_hid import SEEDPredHid


class SEEDDiffusionPredHid(SEEDPredHid, SEEDDiffusion):
    def __init__(self, num_steps: int = 1, **kwargs):
        """
        Args:
            num_steps: Times the drafter runs on a block before the target verifies
                it: 1 drafts it once, 2 also revises that draft once, ...
            **kwargs: Arguments of `SEEDPredHid` (``predictor_checkpoint``,
                ``train_predictor``) and of `SEEDDiffusion`.
        """
        if num_steps < 1:
            raise ValueError("num_steps must be at least 1.")
        super().__init__(**kwargs)
        self.num_steps = num_steps

    def _check_predictor_mode(self, config: dict | None) -> None:
        num_offsets = self.predictor.num_offsets
        if num_offsets == 0 or self.predictor.reads_tokens is not None:
            raise ValueError(
                "The predictor reads each input token's embedding, but this drafter "
                "needs a block's states before its tokens are drafted; train the "
                "predictor with CHOICE=diffusion "
                "(bash_scripts/train_hidden_state_predictor.sh)."
            )
        self._check_num_offsets()

    def _check_num_offsets(self) -> None:
        num_offsets = self.predictor.num_offsets
        if num_offsets < self.block_size:
            raise ValueError(
                f"The predictor was trained for blocks of {num_offsets} positions, "
                f"fewer than block_size={self.block_size}."
            )

    def _draft_states(
        self, token_embeds: torch.Tensor, context: torch.Tensor
    ) -> torch.Tensor:
        """Predicted states of a block's n positions, computed at once from its
        first token (the anchor) and the encoder output before it; the other
        ``token_embeds`` (placeholders) only give n.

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
        states = self.predictor(
            token_embeds[..., :1, :].to(dtype),
            context[..., None, :].to(dtype),
            offsets=torch.arange(length, device=token_embeds.device),
        )
        return states.to(token_embeds.dtype)

    def _revised_states(
        self, states: torch.Tensor, drafts: torch.LongTensor, block_size: int
    ) -> torch.Tensor:
        """Drafter input states for revising a draft (see the module docstring).

        Args:
            states: Input states of the run that made the draft, shape (batch, n, d),
                in blocks of ``block_size`` positions from the first one on.
            drafts: Its output tokens, shape (batch, n). The one at position j - 1
                is the input token of position j, unless j starts a block.

        Returns:
            Shape (batch, n, d).
        """
        embeds = self.target.model.embed_tokens(drafts[:, :-1])
        dtype = self.predictor.w1.weight.dtype
        revised = self.predictor(
            embeds.to(dtype),
            states[:, :-1].to(dtype),
            offsets=torch.zeros(1, dtype=torch.long, device=drafts.device),
        ).to(states.dtype)
        positions = torch.arange(states.shape[1], device=states.device)
        return torch.where(
            (positions % block_size == 0)[:, None],
            states,
            torch.cat([states[:, :1], revised], dim=1),
        )

    def _block_step_logits(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.LongTensor,
        past_key_values: DynamicCache,
        start: int = 0,
    ) -> list[torch.Tensor]:
        states = self._block_inputs_embeds(
            self._drafter_input_ids(input_ids, start), start
        )
        step_logits = []
        for step in range(self.num_steps):
            if step > 0:
                drafts = step_logits[-1].argmax(dim=-1)
                states = self._revised_states(states, drafts, self.block_size)
            step_logits.append(
                self._block_logits(
                    input_ids, attention_mask, past_key_values, start, states
                )
            )
        return step_logits

    def _draft_block(
        self,
        block: torch.LongTensor,
        past_key_values: DynamicCache,
        num_steps: int | None = None,
    ) -> torch.Tensor:
        """Logits of the last of ``num_steps`` drafts of ``block``."""
        if num_steps is None:
            num_steps = self.num_steps
        length = cache_length(past_key_values)
        states = self._draft_inputs_embeds(block, past_key_values)
        logits = self._draft_logits(block, past_key_values, states)
        crop_cache(past_key_values, length)
        for _ in range(num_steps - 1):
            drafts = logits.argmax(dim=-1)
            states = self._revised_states(states, drafts, block.shape[1])
            logits = self._draft_logits(block, past_key_values, states)
            crop_cache(past_key_values, length)
        return logits

    def generate(
        self, *args, num_steps: int | None = None, **kwargs
    ) -> SpeculativeOutput:
        """`SEEDDiffusion.generate` with ``num_steps`` (default: as in training)
        drafter forward passes per round. All but the last draft greedily, as in
        training, also with ``do_sample``; the target verifies the last draft, whose
        tokens are sampled from the probabilities that the acceptance test uses, so
        the output distribution is still exactly the target's."""
        if num_steps is not None and num_steps < 1:
            raise ValueError("num_steps must be at least 1.")
        return super().generate(*args, num_steps=num_steps, **kwargs)
