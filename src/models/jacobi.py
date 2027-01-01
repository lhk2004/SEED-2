"""Block-local predictor branch and Jacobi forcing shared by both training stages."""

import torch
from torch import nn
from torch.nn import functional as F


class JacobiTransformer(nn.Module):
    """One narrow, pre-norm causal Transformer with a zero-initialized residual.

    Each leading index denotes a separate block. The first call processes just
    the anchor. Its QKV row is reused on every parallel suffix call, so causal
    SDPA operates on square blocks and we can discard the anchor query's result.
    """

    def __init__(self, hidden_size: int, width: int, heads: int, ffn_size: int):
        super().__init__()
        if width <= 0 or heads <= 0 or width % heads or ffn_size <= 0:
            raise ValueError("Need positive dimensions and width divisible by heads.")
        self.heads = heads
        # The number of heads cannot be recovered from linear weight shapes.
        self.register_buffer("head_count", torch.tensor(heads))
        self.project_in = nn.Linear(hidden_size, width, bias=False)
        self.attn_norm = nn.RMSNorm(width, eps=1e-6)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.attn_out = nn.Linear(width, width, bias=False)
        self.ffn_norm = nn.RMSNorm(width, eps=1e-6)
        self.gate_up = nn.Linear(width, 2 * ffn_size, bias=False)
        self.down = nn.Linear(ffn_size, width, bias=False)
        self.project_out = nn.Linear(width, hidden_size, bias=False)
        nn.init.zeros_(self.project_out.weight)

    def forward(
        self, normalized: torch.Tensor, anchor_qkv: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map (..., n, d) normalized SiLU features to a residual of the same shape."""
        x = self.project_in(normalized)
        n, width = x.shape[-2:]
        x = x.reshape(-1, n, width)
        qkv = self.qkv(self.attn_norm(x))
        if anchor_qkv is not None:
            qkv = torch.cat([anchor_qkv, qkv], dim=1)
        if qkv.shape[1] == 1:
            # The anchor attends to itself with weight 1 in every head.
            attended = qkv[..., 2 * width :]
        else:
            q, k, v = (
                qkv.view(x.shape[0], -1, 3, self.heads, width // self.heads)
                .permute(2, 0, 3, 1, 4)
                .unbind(0)
            )
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            attended = attn[:, :, -n:].transpose(1, 2).reshape_as(x)
        x = x + self.attn_out(attended)
        gate, up = self.gate_up(self.ffn_norm(x)).chunk(2, dim=-1)
        x = x + self.down(F.silu(gate) * up)
        return self.project_out(x).reshape_as(normalized), qkv[:, :1]


def jacobi_generator(
    input_ids: torch.LongTensor, start: int, training: bool
) -> torch.Generator | None:
    """Use the global RNG for training and reproducible corruption for evaluation."""
    if training:
        return None
    return torch.Generator(device=input_ids.device).manual_seed(
        int(input_ids.sum()) + start
    )


def jacobi_inputs(
    input_ids: torch.LongTensor,
    block_size: int,
    fully_noised_prob: float,
    *,
    training: bool,
    start: int = 0,
    first_pass: bool = False,
) -> tuple[torch.LongTensor, torch.BoolTensor]:
    """Sample a clean prefix through offset m, then draw from [0, anchor].

    Return tokens and the clean mask from start onward. The mask records the
    sampling decision, even when a noise draw happens to equal a true token.
    It is used only for auxiliary supervision, never as a predictor input.
    """
    if block_size < 2 or not 0 <= fully_noised_prob <= 1:
        raise ValueError(
            "Jacobi forcing needs block_size >= 2 and probability in [0,1]."
        )
    generator = jacobi_generator(input_ids, start, training)
    device = input_ids.device
    batch, length = input_ids.shape
    positions = torch.arange(start, length, device=device)
    offsets = (positions - start) % block_size
    anchors = positions - offsets
    if first_pass:
        clean = (offsets == 0).expand(batch, -1)
    else:
        shape = (batch, -(-(length - start) // block_size))
        m = torch.randint(1, block_size, shape, device=device, generator=generator)
        noised = (
            torch.rand(shape, device=device, generator=generator) < fully_noised_prob
        )
        m.masked_fill_(noised, 0)
        clean = offsets <= m[:, (positions - start) // block_size]
    uniform = torch.rand(batch, len(positions), device=device, generator=generator)
    sources = torch.minimum((uniform * (anchors + 1)).long(), anchors)
    tokens = torch.where(clean, input_ids[:, start:], input_ids.gather(1, sources))
    return tokens, clean
