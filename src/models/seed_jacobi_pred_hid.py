"""SEED-LoRA-Jacobi whose drafter reads predicted hidden states.

`SEEDJacobi` starts its causal pass from a guess in token space: the anchor,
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

With ``num_steps`` > 1 the drafter then revises its own draft, reading the drafted
tokens as predicted states (`src/models/seed_diffusion_pred_hid.py`). This is Jacobi
decoding of the drafter: a position reads the previous draft only up to its own input
token, and each run makes at least one more draft token final, from the first on.
`SEEDJacobiForcing` (src/models/seed_jacobi_forcing.py) is trained for these iterations
in another way, on blocks with a random clean prefix, and is what
bash_scripts/train_seed_tulu3_lora_jacobi_pred_hid_self_refine.sh trains now.

`SEEDDiffusionPredHid` differs only in the attention within a block, which is
bidirectional there. Both take predictors trained with CHOICE=diffusion.
"""

from src.models.seed_diffusion_pred_hid import SEEDDiffusionPredHid


class SEEDJacobiPredHid(SEEDDiffusionPredHid):
    """Takes the arguments of `SEEDDiffusionPredHid`."""

    causal_blocks = True
