"""Held-out loss per domain, and a syntax check for generated Python."""

from __future__ import annotations

import ast
import math
import warnings

import torch

from .data import Domain, eval_batches
from .tokenizer import BOS, EOS, PAD, decode, encode


@torch.no_grad()
def domain_losses(model, domains: list[Domain], cfg, max_batches: int, split: str = "val"):
    """Mean next-byte loss (nats) per domain, weighted by the tokens scored."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    results = {}
    for domain in domains:
        total, count = 0.0, 0
        stream = getattr(domain, split)
        for x, y in eval_batches(stream, cfg.batch_size, cfg.block_size, max_batches):
            _, loss, _ = model(x.to(device), y.to(device))
            scored = int((y != PAD).sum())
            total += loss.item() * scored
            count += scored
        if count:
            results[domain.name] = total / count
    model.train(was_training)
    return results


def mean_loss(losses: dict[str, float]) -> float:
    """Every domain counts equally, whatever its size."""
    return sum(losses.values()) / len(losses)


def bits_per_byte(loss: float) -> float:
    return loss / math.log(2)


def first_definition(text: str) -> str:
    """Keep the first function: stop at the next unindented line after its body."""
    lines = text.split("\n")
    kept = lines[:1]
    for line in lines[1:]:
        if line and not line[0].isspace() and line[0] != ")":
            break
        kept.append(line)
    return "\n".join(kept)


def is_valid_python(source: str) -> bool:
    """Parse only. Generated code is never executed."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False
    return True


def python_syntax_rate(model, samples: int, max_new_tokens: int = 200, seed: int = 0) -> float:
    """Share of sampled functions that parse. A low bar, but an honest one."""
    if samples < 1:
        raise ValueError("samples must be at least 1")
    generator = torch.Generator().manual_seed(seed)
    prompt = "def "
    valid = 0
    for _ in range(samples):
        ids = model.generate(
            [BOS, *encode(prompt)], max_new_tokens,
            temperature=0.8, top_k=40, generator=generator, stop_id=EOS,
        )  # fmt: skip
        valid += is_valid_python(first_definition(prompt + decode(ids)))
    return valid / samples
