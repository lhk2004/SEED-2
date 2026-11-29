"""Speculative decoding output, statistics, and DeepSpec's block decoding loop.

`block_speculative_generate` is the decoding loop of DeepSpec's evaluation
(https://github.com/deepseek-ai/DeepSpec, deepspec/eval/dspark/), shared by SEED
and the DSpark/DFlash baselines. Per-round statistics: accepted lengths exclude
the target's bonus token; a draft length is the number of verified draft tokens.
"""

import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn
from transformers import GenerationConfig
from transformers.cache_utils import DynamicCache


@dataclass
class SpeculativeOutput:
    """Result of `SEED.generate` and of the EAGLE-3 / DFlash / DSpark baselines."""

    sequences: torch.LongTensor  # prompt followed by the generated tokens
    num_drafted: int  # draft tokens proposed
    num_accepted: int  # draft tokens accepted
    accepted_lengths: list[int]  # accepted tokens per verification round
    draft_lengths: list[int]  # drafted tokens per verification round
    position_attempts: list[int]  # per draft position: rounds that drafted it
    position_accepts: list[int]  # per draft position: rounds that accepted it
    drafting_time: float  # seconds spent drafting
    total_time: float  # seconds for the whole call


def sample_tokens(logits: torch.Tensor, temperature: float) -> torch.LongTensor:
    """Greedy for temperature 0, otherwise a sample at that temperature."""
    if temperature == 0:
        return logits.argmax(dim=-1)
    probs = (logits.float() / temperature).softmax(dim=-1)
    return torch.multinomial(probs.view(-1, probs.shape[-1]), 1).view(probs.shape[:-1])


def residual_sample(target_probs: torch.Tensor, draft_probs: torch.Tensor):
    """Sample from max(p - q, 0), or from p where that has no mass (DeepSpec)."""
    residual = (target_probs - draft_probs).clamp_min(0.0)
    mass = residual.sum(dim=-1, keepdim=True)
    residual = torch.where(mass <= 1e-8, target_probs, residual)
    return torch.multinomial(residual, 1)[:, 0]


def stop_token_ids(
    generation_config: GenerationConfig, target: nn.Module, device: torch.device
) -> torch.LongTensor:
    eos = generation_config.eos_token_id
    if eos is None:
        eos = target.generation_config.eos_token_id
    return torch.tensor(
        [eos] if isinstance(eos, int) else list(eos), dtype=torch.long, device=device
    )


def accepted_until_stop(tokens: torch.LongTensor, stop_ids: torch.LongTensor) -> int:
    """Accepted draft tokens up to and including the first EOS (later ones are
    discarded, so they do not count)."""
    stops = torch.isin(tokens, stop_ids).nonzero()
    return int(stops[0, 0]) + 1 if len(stops) else len(tokens)


def truncate_generation(
    sequences: torch.LongTensor,
    prompt_len: int,
    max_new_tokens: int,
    stop_ids: torch.LongTensor,
) -> torch.LongTensor:
    """Keep at most `max_new_tokens` generated tokens, up to the first EOS."""
    generated = sequences[0, prompt_len : prompt_len + max_new_tokens]
    stops = torch.isin(generated, stop_ids).nonzero()
    if len(stops):
        generated = generated[: stops[0, 0] + 1]
    return torch.cat([sequences[0, :prompt_len], generated])[None]


class Rounds:
    """Per-round draft statistics and timing of one `generate` call."""

    def __init__(self, device: torch.device):
        self.use_cuda_events = device.type == "cuda"
        self.draft_lengths: list[int] = []
        self.accepted_lengths: list[int] = []
        self.draft_spans = []
        self.start = self._mark()

    def _mark(self):
        if not self.use_cuda_events:
            return time.perf_counter()
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def _elapsed(self, start, end) -> float:
        if self.use_cuda_events:
            return start.elapsed_time(end) / 1000.0
        return end - start

    @contextmanager
    def drafting(self):
        start = self._mark()
        yield
        self.draft_spans.append((start, self._mark()))

    def add(self, draft_length: int, accepted: int) -> None:
        self.draft_lengths.append(draft_length)
        self.accepted_lengths.append(accepted)

    def output(self, sequences: torch.LongTensor) -> SpeculativeOutput:
        end = self._mark()
        if self.use_cuda_events:
            torch.cuda.synchronize()
        positions = range(max(self.draft_lengths, default=0))
        return SpeculativeOutput(
            sequences=sequences,
            num_drafted=sum(self.draft_lengths),
            num_accepted=sum(self.accepted_lengths),
            accepted_lengths=self.accepted_lengths,
            draft_lengths=self.draft_lengths,
            position_attempts=[
                sum(n > pos for n in self.draft_lengths) for pos in positions
            ],
            position_accepts=[
                sum(n > pos for n in self.accepted_lengths) for pos in positions
            ],
            drafting_time=sum(self._elapsed(s, e) for s, e in self.draft_spans),
            total_time=self._elapsed(self.start, end),
        )


# draft(block, context, position_ids, draft_cache, start, temperature) returns the
# draft tokens after `block[:, 0]` and their logits; see `block_speculative_generate`.
DraftFn = Callable[
    [torch.LongTensor, torch.Tensor, torch.LongTensor, DynamicCache, int, float],
    tuple[torch.LongTensor, torch.Tensor],
]


def block_speculative_generate(
    target: nn.Module,
    inputs: torch.LongTensor,
    generation_config: GenerationConfig | None,
    max_new_tokens: int | None,
    *,
    block_size: int,
    mask_token_id: int,
    context_features: Callable[[tuple[torch.Tensor, ...]], torch.Tensor],
    draft: DraftFn,
    name: str,
) -> SpeculativeOutput:
    """DeepSpec block speculative decoding of one prompt of shape (1, length).

    Each round, `draft` fills a block ``[last verified token, mask x
    (block_size - 1)]`` (at the block's positions; ``context`` holds the target
    features, from `context_features`, of the tokens not yet in ``draft_cache``,
    whose entries past ``start`` it must drop) and proposes up to ``block_size``
    tokens. The target verifies them by speculative (rejection) sampling with the
    drafter's probabilities; greedy decoding accepts draft tokens while they
    equal the target's argmax. Stops at the first EOS or after
    ``max_new_tokens``.
    """
    generation_config = generation_config or GenerationConfig()
    max_new_tokens = max_new_tokens or generation_config.max_new_tokens
    temperature = 0.0
    if generation_config.do_sample:
        temperature = generation_config.temperature
        if not temperature > 0:
            raise ValueError("Sampling requires a temperature > 0.")
        if generation_config.top_k or (generation_config.top_p or 1.0) < 1.0:
            raise ValueError(f"{name} sampling supports no top-k/top-p.")
    if block_size < 1:
        raise ValueError("block_size must be positive.")
    device, prompt_len = inputs.device, inputs.shape[1]
    stop_ids = stop_token_ids(generation_config, target, device)
    max_length = prompt_len + max_new_tokens
    output_ids = torch.full(
        (1, max_length + block_size + 1),
        mask_token_id,
        dtype=torch.long,
        device=device,
    )
    position_ids = torch.arange(output_ids.shape[1], device=device)[None]
    target_cache, draft_cache = DynamicCache(), DynamicCache()

    rounds = Rounds(device)
    output = target(
        inputs,
        position_ids=position_ids[:, :prompt_len],
        past_key_values=target_cache,
        use_cache=True,
        logits_to_keep=1,
        output_hidden_states=True,
    )
    output_ids[:, :prompt_len] = inputs
    output_ids[:, prompt_len] = sample_tokens(output.logits[:, -1], temperature)
    context = context_features(output.hidden_states)
    # Position `start` holds the last verified token, which heads each block.
    start = prompt_len
    done = bool(torch.isin(output_ids[0, start], stop_ids))
    while not done and start < max_length:
        block = output_ids[:, start : start + block_size].clone()
        block[:, 1:] = mask_token_id
        with rounds.drafting():
            tokens, logits = draft(
                block, context, position_ids, draft_cache, start, temperature
            )
        num_drafted = tokens.shape[1]
        output = target(
            torch.cat([block[:, :1], tokens], dim=1),
            position_ids=position_ids[:, start : start + num_drafted + 1],
            past_key_values=target_cache,
            use_cache=True,
            output_hidden_states=True,
        )
        if temperature == 0:
            posterior = output.logits.argmax(dim=-1)
            matches = tokens == posterior[:, :num_drafted]
            accepted = int(matches.cumprod(dim=1).sum())
            next_token = posterior[:, accepted]
        else:
            target_probs = (output.logits.float() / temperature).softmax(dim=-1)
            draft_probs = (logits.float() / temperature).softmax(dim=-1)
            p = target_probs[:, :num_drafted].gather(-1, tokens[..., None])[..., 0]
            q = draft_probs.gather(-1, tokens[..., None])[..., 0].clamp_min(1e-8)
            accept = torch.rand_like(p) < (p / q).clamp(max=1.0)
            accepted = int(accept.long().cumprod(dim=1).sum())
            if accepted < num_drafted:
                next_token = residual_sample(
                    target_probs[:, accepted], draft_probs[:, accepted]
                )
            else:
                next_token = torch.multinomial(target_probs[:, -1], 1)[:, 0]
        output_ids[:, start + 1 : start + accepted + 1] = tokens[:, :accepted]
        output_ids[:, start + accepted + 1] = next_token
        rounds.add(num_drafted, accepted_until_stop(tokens[0, :accepted], stop_ids))
        start += accepted + 1
        target_cache.crop(start)
        context = context_features(output.hidden_states)[:, : accepted + 1]
        done = bool(torch.isin(output_ids[0, prompt_len : start + 1], stop_ids).any())
    return rounds.output(
        truncate_generation(
            output_ids[:, : start + 1], prompt_len, max_new_tokens, stop_ids
        )
    )
