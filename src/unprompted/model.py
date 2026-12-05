"""A small decoder-only Transformer, initialized from random weights.

Pre-norm blocks with RMSNorm, rotary position embeddings, a SwiGLU feed-forward
layer, tied input/output embeddings, and a key/value cache for generation.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .tokenizer import BOS, PAD, VOCAB_SIZE

Cache = list[tuple[torch.Tensor, torch.Tensor]]


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def rotary_table(head_dim: int, length: int, base: float = 10000.0):
    inverse = base ** (-torch.arange(0, head_dim, 2).float() / head_dim)
    angles = torch.outer(torch.arange(length).float(), inverse)
    return angles.cos(), angles.sin()


def apply_rotary(x, cos, sin):
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float) -> None:
        super().__init__()
        self.n_head = n_head
        self.dropout = dropout
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd, bias=False)

    def forward(self, x, cos, sin, past=None):
        batch, length, channels = x.shape
        q, k, v = (
            t.view(batch, length, self.n_head, -1).transpose(1, 2)
            for t in self.qkv(x).chunk(3, dim=-1)
        )
        q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
        mask = None
        causal = length > 1
        if past is not None:
            past_length = past[0].size(2)
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)
            causal = False
            if length > 1:
                total = past_length + length
                mask = torch.ones(length, total, dtype=torch.bool, device=x.device)
                mask = mask.tril(past_length)
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=mask,
            is_causal=causal,
            dropout_p=self.dropout if self.training else 0.0,
        )  # fmt: skip
        out = out.transpose(1, 2).reshape(batch, length, channels)
        return self.proj(out), (k, v)


class FeedForward(nn.Module):
    """SwiGLU. The hidden width keeps the cost close to a classic 4x MLP."""

    def __init__(self, n_embd: int, dropout: float) -> None:
        super().__init__()
        hidden = 8 * math.ceil(n_embd * 8 / 3 / 8)
        self.gate = nn.Linear(n_embd, hidden, bias=False)
        self.up = nn.Linear(n_embd, hidden, bias=False)
        self.down = nn.Linear(hidden, n_embd, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.down(F.silu(self.gate(x)) * self.up(x)))


class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(n_embd)
        self.attention = CausalSelfAttention(n_embd, n_head, dropout)
        self.feed_norm = RMSNorm(n_embd)
        self.feed_forward = FeedForward(n_embd, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, cos, sin, past=None):
        attended, present = self.attention(self.attention_norm(x), cos, sin, past)
        x = x + self.dropout(attended)
        return x + self.feed_forward(self.feed_norm(x)), present


class UnpromptedGPT(nn.Module):
    def __init__(
        self,
        block_size: int = 256,
        n_layer: int = 2,
        n_head: int = 4,
        n_embd: int = 128,
        dropout: float = 0.0,
        vocab_size: int = VOCAB_SIZE,
    ) -> None:
        super().__init__()
        if n_embd % n_head or (n_embd // n_head) % 2:
            raise ValueError("n_embd / n_head must be a whole, even number")
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.blocks = nn.ModuleList(Block(n_embd, n_head, dropout) for _ in range(n_layer))
        self.final_norm = RMSNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        cos, sin = rotary_table(n_embd // n_head, block_size)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
        # Scale residual outputs down so depth does not inflate the signal.
        for block in self.blocks:
            for linear in (block.attention.proj, block.feed_forward.down):
                nn.init.normal_(linear.weight, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))
        self.lm_head.weight = self.token_embedding.weight  # weight tying

    def forward(self, idx, targets=None, cache: Cache | None = None):
        """Return (logits, loss, cache). Targets equal to PAD do not count."""
        past_length = cache[0][0].size(2) if cache else 0
        end = past_length + idx.size(1)
        if end > self.block_size:
            raise ValueError(f"Sequence length {end} exceeds block_size {self.block_size}")
        cos, sin = self.cos[past_length:end], self.sin[past_length:end]
        x = self.token_embedding(idx)
        present: Cache = []
        for i, block in enumerate(self.blocks):
            x, kv = block(x, cos, sin, cache[i] if cache else None)
            present.append(kv)
        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=PAD)
        return logits, loss, present

    @torch.no_grad()
    def generate(
        self,
        prompt: list[int],
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 1.0,
        generator: torch.Generator | None = None,
        stop_id: int | None = None,
    ):
        """Yield new token IDs one at a time (single sequence).

        When the context window fills, the cache is rebuilt from the most recent
        three quarters of it, which is far cheaper than recomputing every step.
        """
        if not prompt:
            raise ValueError("prompt needs at least one token (usually BOS)")
        if temperature < 0 or top_k < 0 or not 0 < top_p <= 1:
            raise ValueError("need temperature >= 0, top_k >= 0 and 0 < top_p <= 1")
        was_training = self.training
        self.eval()
        device = self.token_embedding.weight.device
        history = list(prompt)
        cache: Cache | None = None
        pending = history[-self.block_size :]
        try:
            for _ in range(max_new_tokens):
                used = cache[0][0].size(2) if cache else 0
                if used + len(pending) > self.block_size:
                    cache = None
                    pending = history[-max(1, self.block_size * 3 // 4) :]
                idx = torch.tensor([pending], dtype=torch.long, device=device)
                logits, _, cache = self(idx, cache=cache)
                token = sample(logits[0, -1], temperature, top_k, top_p, generator)
                if token == stop_id:
                    return
                history.append(token)
                pending = [token]
                yield token
        finally:
            self.train(was_training)


def sample(logits, temperature, top_k, top_p, generator=None) -> int:
    logits = logits.float().clone().cpu()
    # BOS and PAD are bookkeeping, never valid output.
    logits[BOS] = logits[PAD] = float("-inf")
    if temperature == 0:
        return int(logits.argmax())
    logits /= temperature
    if top_k:
        smallest_kept = torch.topk(logits, min(top_k, logits.numel())).values[-1]
        logits[logits < smallest_kept] = float("-inf")
    probs = F.softmax(logits, dim=-1)
    if top_p < 1:
        ordered, order = probs.sort(descending=True)
        # Keep the smallest set of top tokens whose total reaches top_p.
        ordered[ordered.cumsum(0) - ordered >= top_p] = 0
        probs = torch.zeros_like(probs).scatter_(0, order, ordered)
    return int(torch.multinomial(probs, 1, generator=generator))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(cfg) -> UnpromptedGPT:
    return UnpromptedGPT(
        block_size=cfg.block_size,
        n_layer=cfg.n_layer,
        n_head=cfg.n_head,
        n_embd=cfg.n_embd,
        dropout=cfg.dropout,
    )
