"""SEED whose drafter reads predicted hidden states instead of token embeddings.

The drafter is a LoRA copy of the target's last ``N = num_draft_layers`` decoder
layers (of ``L``). Those layers read the output of target layer ``L - N``
(the "encoder output" H); plain SEED feeds the drafter raw token embeddings
instead. Here a pretrained `HiddenStatePredictor`
``P(e, h) = W2 SiLU(W1 [RMSNorm(e) ‖ RMSNorm(h)])``
(bash_scripts/train_hidden_state_predictor.sh) turns each drafter input token into an estimate of H, chained along a draft:

    z_0 = P(e(anchor), H[last token whose target states are known]),
    z_k = P(e(k-th input token after the anchor), z_{k-1}),   k = 1, 2, ...

and the drafter reads z_0, z_1, ... in place of the embeddings. At inference
(`SEED.generate`) the anchor is the last verified token, and every draft step
calls the predictor once. Training (`_block_inputs_embeds`) builds the same
chain inside every block of ``block_size`` drafter positions: the anchor is
the block's first token, and H is the encoder output of the token before it,
taken from the target forward pass that already runs for the KV cache.

The predictor is either frozen, so that only the LoRA weights train, or
(``train_predictor``) trained together with them: the drafter's next-token loss
then backpropagates through the chain into W1 and W2. The target, including the
encoder outputs that start each chain, is frozen in both cases.
"""

import torch
from torch import nn
from transformers.cache_utils import DynamicCache

from src.models.common import LMOutput
from src.models.hidden_state_predictor import (
    hidden_state_predictor_config,
    load_hidden_state_predictor,
)
from src.models.seed import SEED, cache_length


class SEEDPredHid(SEED):
    def __init__(
        self, predictor_checkpoint: str, train_predictor: bool = False, **kwargs
    ):
        """
        Args:
            predictor_checkpoint: Trained hidden-state predictor: a checkpoint of
                bash_scripts/train_hidden_state_predictor.sh
                (``<run_dir>/checkpoints/best-rank0.pt``) or a file written by
                `export_hidden_state_predictor`. It must have been trained for
                the same target model and ``num_draft_layers``.
            train_predictor: Train the predictor together with the LoRA weights,
                starting from ``predictor_checkpoint``; False keeps it frozen.
            **kwargs: `SEED` arguments.
        """
        super().__init__(**kwargs)
        num_layers = self.target.config.num_hidden_layers
        num_draft_layers = len(self.drafter.layers)
        if num_draft_layers >= num_layers:
            raise ValueError(
                "SEEDPredHid needs num_draft_layers < the target's number of layers."
            )
        config = hidden_state_predictor_config(predictor_checkpoint)
        if config is None:
            print(
                f"WARNING: no config found for {predictor_checkpoint}; cannot check "
                "that it was trained for this target and num_draft_layers."
            )
        else:
            if config["num_draft_layers"] != num_draft_layers:
                raise ValueError(
                    f"The predictor was trained for num_draft_layers="
                    f"{config['num_draft_layers']}, but the drafter has "
                    f"{num_draft_layers} layers."
                )
            name = kwargs["pretrained_model_name_or_path"]
            if config["pretrained_model_name_or_path"] != name:
                raise ValueError(
                    f"The predictor was trained for target "
                    f"{config['pretrained_model_name_or_path']}, not {name}."
                )
            if not config.get("chain", False):
                print(
                    "WARNING: the hidden-state predictor was not trained in chain "
                    "mode; its chained predictions diverge after a few draft steps."
                )
        self.predictor = load_hidden_state_predictor(predictor_checkpoint)
        if self.predictor.hidden_size != self.target.config.hidden_size:
            raise ValueError("Predictor and target hidden sizes differ.")
        self.predictor.requires_grad_(train_predictor)

        # Encoder outputs H (output of target layer L - N, i.e. the input of the
        # first layer the drafter copies) of the last target forward pass.
        self._encoder_states = None
        self.target.model.layers[num_layers - num_draft_layers - 1].register_forward_hook(
            self._save_encoder_states
        )
        # In `generate`, the cache keeps H of the verified tokens as an extra
        # layer after the target's own (`_target_forward`), so the cropping
        # and reindexing of all layers keeps it aligned with the KV cache.
        self._encoder_cache_layer = num_layers
        # (position, z) of the last drafter input state computed at inference.
        self._draft_chain = None

    def _save_encoder_states(self, module, args, output) -> None:
        self._encoder_states = output[0] if isinstance(output, tuple) else output

    def _predict(self, token_embeds: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """``P(e, h)`` in the predictor's dtype, returned in the embeddings' dtype."""
        dtype = self.predictor.w1.weight.dtype
        return self.predictor(token_embeds.to(dtype), context.to(dtype)).to(
            token_embeds.dtype
        )

    def _chain(self, token_embeds: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Predicted states of consecutive tokens: ``z_0 = P(e_0, context)``,
        ``z_k = P(e_k, z_{k-1})``.

        Args:
            token_embeds: Shape (..., n, d).
            context: Shape (..., d).

        Returns:
            Shape (..., n, d).
        """
        states = []
        for k in range(token_embeds.shape[-2]):
            context = self._predict(token_embeds[..., k, :], context)
            states.append(context)
        return torch.stack(states, dim=-2)

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.LongTensor | None = None,
        context_mask: torch.LongTensor | None = None,
    ) -> LMOutput:
        """`SEED.forward`, on the inputs without their trailing padding (the
        examples are right-padded to ``max_seq_length``). The loss and accepted
        tokens are the same, just faster to compute; the logits cover the
        unpadded length only."""
        if attention_mask is not None:
            positions = torch.arange(
                1, attention_mask.shape[1] + 1, device=attention_mask.device
            )
            length = max(int((attention_mask.bool() * positions).amax()), 1)
            input_ids = input_ids[:, :length]
            attention_mask = attention_mask[:, :length]
            if context_mask is not None:
                context_mask = context_mask[:, :length]
        try:
            return super().forward(input_ids, attention_mask, context_mask)
        finally:
            self._encoder_states = None

    def _block_inputs_embeds(self, input_ids: torch.LongTensor, start: int) -> torch.Tensor:
        """Drafter input states at positions ``start``, ``start + 1``, ... in
        `_block_logits`: a predictor chain in each block. The block starting at
        position s begins from the encoder output at s - 1 (zeros for s = 0)."""
        embeds = super()._block_inputs_embeds(input_ids, start)
        batch_size, length, hidden_size = embeds.shape
        num_blocks = -(-length // self.block_size)
        embeds = nn.functional.pad(
            embeds, (0, 0, 0, num_blocks * self.block_size - length)
        ).view(batch_size, num_blocks, self.block_size, hidden_size)
        block_starts = start + self.block_size * torch.arange(
            num_blocks, device=input_ids.device
        )
        context = self._encoder_states[:, (block_starts - 1).clamp_min(0)]
        context = torch.where(block_starts[None, :, None] > 0, context, 0.0)
        states = self._chain(embeds, context)
        return states.view(batch_size, -1, hidden_size)[:, :length]

    def _target_forward(
        self,
        input_ids: torch.LongTensor,
        past_key_values: DynamicCache,
        position_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`SEED._target_forward`, also appending the new tokens' encoder outputs
        to the cache's extra layer (as keys and values of shape
        (batch, 1, new tokens, d))."""
        hidden_states = super()._target_forward(
            input_ids, past_key_values, position_ids, attention_mask
        )
        states = self._encoder_states[:, None]
        self._encoder_states = None
        past_key_values.update(states, states, self._encoder_cache_layer)
        return hidden_states

    def _draft_inputs_embeds(
        self, input_ids: torch.LongTensor, past_key_values: DynamicCache
    ) -> torch.Tensor:
        """Drafter input states of tokens following the cache, in
        `_draft_logits`. The first draft step of a round (no drafter entries in
        the cache yet) starts the chain from the encoder output of the last
        verified token in the cache; later steps continue it."""
        embeds = self.target.model.embed_tokens(input_ids)
        position = cache_length(past_key_values)  # of input_ids[:, 0]
        layer = self._encoder_cache_layer
        verified = (
            past_key_values.key_cache[layer]
            if len(past_key_values.key_cache) > layer
            else None
        )
        num_verified = 0 if verified is None else verified.shape[-2]
        if position == num_verified:
            if num_verified == 0:
                context = embeds.new_zeros(embeds.shape[0], embeds.shape[-1])
            else:
                context = verified[:, 0, -1]
        else:
            chain_position, context = self._draft_chain
            if chain_position != position - 1:
                raise RuntimeError("Drafter inputs must follow the previous draft step.")
        states = self._chain(embeds, context)
        self._draft_chain = (position + input_ids.shape[1] - 1, states[:, -1])
        return states
