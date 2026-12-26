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
read them: one that reads each position's own token (CHOICE=chain of
bash_scripts/train_hidden_state_predictor.sh) would get e([MASK]), which it never
saw in training. The predictor must therefore be trained with CHOICE=diffusion (or
jacobi, the same predictor), where z_k depends on the anchor and on the offset k
(through the learned p_k). The [MASK] embedding is not used at all.

Everything else is inherited: loading (and optionally training) the predictor and
keeping H next to the KV cache from `SEEDPredHid`; the block attention mask, the
loss decay, and one-pass drafting (`generate`) from `SEEDDiffusion`.
"""

import torch

from src.models.seed_diffusion import SEEDDiffusion
from src.models.seed_pred_hid import SEEDPredHid


class SEEDDiffusionPredHid(SEEDPredHid, SEEDDiffusion):
    """Takes the arguments of `SEEDPredHid` (``predictor_checkpoint``,
    ``train_predictor``) and of `SEEDDiffusion`."""

    def _check_predictor_mode(self, config: dict | None) -> None:
        num_offsets = self.predictor.num_offsets
        if num_offsets == 0:
            raise ValueError(
                "The predictor reads each input token's embedding, but a one-pass "
                "drafter needs a block's states before its tokens are drafted; train "
                "the predictor with CHOICE=diffusion or jacobi "
                "(bash_scripts/train_hidden_state_predictor.sh)."
            )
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
