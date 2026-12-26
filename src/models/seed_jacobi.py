"""SEED-LoRA-Jacobi: a SEED drafter that proposes a whole block in one causal pass.

Decoding a block autoregressively means solving x_{i+1} = argmax p(. | x_{<=i}) for
all of its positions. Jacobi decoding solves these equations in parallel: put a
guess at every position, update all positions at once in one causal forward pass,
repeat. Here the LoRA drafter is trained to make its first pass count, and that pass
is the draft (there is no second one):

- A block of ``block_size`` positions holds the last verified token (the anchor),
  followed by ``block_size - 1`` [MASK] tokens as the (empty) initial guess, as in
  JetSpec (arXiv:2606.18394). Noise tokens as the guess (Jacobi Forcing, JetSpec++)
  prepare a drafter for reading its own draft in further passes, which are not used.
- A drafter position attends to the target's KV cache of all earlier tokens and to
  the drafter states of its block up to itself, as in ordinary decoding.
- Each position predicts the token after it, so a block drafts ``block_size`` tokens.

This is `SEEDDiffusion` with causal instead of bidirectional attention within the
block; everything else is inherited. The attention pattern, the positions, and the
next-token objective are then the ones the drafter's frozen layers were pretrained
with; only the input tokens after the anchor are not.
"""

from src.models.seed_diffusion import SEEDDiffusion


class SEEDJacobi(SEEDDiffusion):
    """Takes the arguments of `SEEDDiffusion`."""

    causal_blocks = True
