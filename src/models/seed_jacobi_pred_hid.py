"""SEED-LoRA-Jacobi whose drafter reads predicted hidden states.

`SEEDJacobi` starts its single causal pass from a guess in token space: the anchor,
then [MASK]s, fed as raw embeddings to layers that expect the output H of the
target's lower layers (the "encoder output"). Here a pretrained
`HiddenStatePredictor` supplies the guess in the space of H instead: from the anchor
and H at the token before it, it estimates H at every position of the block, all at
once (the formula is in `src/models/seed_diffusion_pred_hid.py`). The [MASK]
embedding is not used.

With exact states (z_k = H of the true token at offset k), causal attention would
make the drafter's frozen layers compute exactly what they compute in the target,
i.e. its next-token predictions, without any LoRA update. The LoRA weights only have
to make up for the errors of the predicted states.

`SEEDDiffusionPredHid` differs only in the attention within a block, which is
bidirectional there. Both take predictors trained with CHOICE=diffusion or jacobi.
"""

from src.models.seed_diffusion_pred_hid import SEEDDiffusionPredHid


class SEEDJacobiPredHid(SEEDDiffusionPredHid):
    """Takes the arguments of `SEEDDiffusionPredHid`."""

    causal_blocks = True
