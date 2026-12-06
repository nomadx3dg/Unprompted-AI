"""A small decoder-only Transformer, initialized from random weights.

RMSNorm, rotary positions, SwiGLU, tied embeddings and a key/value cache, plus two
choices that suit very small byte models:

* grouped-query attention: query heads share half as many key/value heads, so the
  model and its cache are smaller;
* byte smearing: each embedding is mixed with the previous one before the first
  block, with a learned strength per channel.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .tokenizer import BOS, PAD, VOCAB_SIZE


class RMSNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)


def apply_rotary(x, cos, sin):
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float) -> None:
        super().__init__()
        self.n_head = n_head
        self.n_kv_head = n_head // 2 if n_head % 2 == 0 else n_head
        self.head_dim = n_embd // n_head
        self.dropout = dropout
        kv_width = self.n_kv_head * self.head_dim
        self.widths = (n_embd, kv_width, kv_width)
        self.qkv = nn.Linear(n_embd, sum(self.widths), bias=False)
        self.proj = nn.Linear(n_embd, n_embd, bias=False)

    def forward(self, x, cos, sin, past=None):
        batch, length, channels = x.shape
        q, k, v = (
            t.view(batch, length, -1, self.head_dim).transpose(1, 2)
            for t in self.qkv(x).split(self.widths, dim=-1)
        )
        q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
        if past is not None:
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)
        share = self.n_head // self.n_kv_head
        out = F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(share, dim=1),
            v.repeat_interleave(share, dim=1),
            # With a cache there is one new token, which may see everything.
            is_causal=past is None,
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.proj(out.transpose(1, 2).reshape(batch, length, channels)), (k, v)


class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float) -> None:
        super().__init__()
        # SwiGLU width that costs about the same as a classic 4x feed-forward layer.
        hidden = 8 * math.ceil(n_embd / 3)
        self.attention_norm = RMSNorm(n_embd)
        self.attention = Attention(n_embd, n_head, dropout)
        self.feed_norm = RMSNorm(n_embd)
        self.gate = nn.Linear(n_embd, hidden, bias=False)
        self.up = nn.Linear(n_embd, hidden, bias=False)
        self.down = nn.Linear(hidden, n_embd, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, cos, sin, past=None):
        attended, present = self.attention(self.attention_norm(x), cos, sin, past)
        x = x + self.dropout(attended)
        y = self.feed_norm(x)
        return x + self.dropout(self.down(F.silu(self.gate(y)) * self.up(y))), present


class UnpromptedGPT(nn.Module):
    def __init__(
        self,
        block_size: int = 256,
        n_layer: int = 2,
        n_head: int = 4,
        n_embd: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if n_embd % n_head or (n_embd // n_head) % 2:
            raise ValueError("n_embd / n_head must be a whole, even number")
        self.block_size = block_size
        self.token_embedding = nn.Embedding(VOCAB_SIZE, n_embd)
        self.smear = nn.Parameter(torch.zeros(n_embd))
        self.blocks = nn.ModuleList(Block(n_embd, n_head, dropout) for _ in range(n_layer))
        self.final_norm = RMSNorm(n_embd)

        # Rotary position table.
        head_dim = n_embd // n_head
        inverse = 10000.0 ** (-torch.arange(0, head_dim, 2).float() / head_dim)
        angles = torch.outer(torch.arange(block_size).float(), inverse)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
        # Scale residual outputs down so depth does not inflate the signal.
        for block in self.blocks:
            for linear in (block.attention.proj, block.down):
                nn.init.normal_(linear.weight, std=0.02 / math.sqrt(2 * n_layer))

    def forward(self, idx, targets=None, cache=None):
        """Return (logits, loss, cache). Targets equal to PAD do not count.

        With a cache, pass exactly one new token per sequence.
        """
        past_length = cache[1][0][0].size(2) if cache else 0
        end = past_length + idx.size(1)
        if end > self.block_size:
            raise ValueError(f"Sequence length {end} exceeds block_size {self.block_size}")
        if cache and idx.size(1) != 1:
            raise ValueError("Cached decoding takes one token at a time")
        embedded = self.token_embedding(idx)
        previous = cache[0] if cache else torch.zeros_like(embedded[:, :1])
        x = embedded + self.smear * torch.cat((previous, embedded[:, :-1]), dim=1)
        cos, sin = self.cos[past_length:end], self.sin[past_length:end]
        keys = []
        for i, block in enumerate(self.blocks):
            x, present = block(x, cos, sin, cache[1][i] if cache else None)
            keys.append(present)
        logits = F.linear(self.final_norm(x), self.token_embedding.weight)  # tied output
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=PAD)
        return logits, loss, (embedded[:, -1:], keys)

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
        device = self.smear.device
        history = list(prompt)
        cache = None
        used = 0
        try:
            for _ in range(max_new_tokens):
                if cache is None or used == self.block_size:
                    keep = self.block_size if cache is None else self.block_size * 3 // 4
                    pending = history[-max(1, keep) :]
                    cache, used = None, 0
                else:
                    pending = history[-1:]
                idx = torch.tensor([pending], dtype=torch.long, device=device)
                logits, _, cache = self(idx, cache=cache)
                used += len(pending)
                token = sample(logits[0, -1], temperature, top_k, top_p, generator)
                if token == stop_id:
                    return
                history.append(token)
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
    return UnpromptedGPT(cfg.block_size, cfg.n_layer, cfg.n_head, cfg.n_embd, cfg.dropout)
