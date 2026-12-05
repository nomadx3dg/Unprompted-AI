"""Local corpora: loading, train/validation splitting and batch sampling.

Each folder directly under ``data_dir`` is a *domain* (english, indonesian,
python, or anything you add). Every file becomes one BOS ... EOS document.
Domains are split into train and validation separately, so each one is measured,
and sampled by weight, so the largest folder does not drown out the others.
"""

from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

from .tokenizer import BOS, EOS, PAD

EXTENSIONS = {".txt", ".md", ".py"}
# With at least this many files, a domain holds out whole files for validation.
MIN_FILES_FOR_FILE_SPLIT = 10


@dataclass
class Domain:
    name: str
    train: torch.Tensor  # int16 token IDs
    val: torch.Tensor
    files: int
    split: str  # "files" or "tail"
    digest: str  # identifies the file contents behind both streams


def _read_documents(paths: list[Path], seen: set[bytes]) -> list[tuple[bytes, bytes]]:
    """Return (digest, utf8_bytes) per usable file, skipping duplicates."""
    documents = []
    for path in paths:
        try:
            # utf-8-sig drops a byte-order mark; text mode normalizes line endings.
            text = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            print(f"warning: skipping {path}: not valid UTF-8", file=sys.stderr)
            continue
        if not text.strip():
            continue
        raw = text.encode("utf-8")
        digest = hashlib.sha256(raw).digest()
        if digest in seen:
            print(f"warning: skipping {path}: duplicate content", file=sys.stderr)
            continue
        seen.add(digest)
        documents.append((digest, raw))
    return documents


def _to_stream(documents: list[bytes]) -> torch.Tensor:
    """Concatenate documents as BOS bytes EOS, two bytes of memory per token."""
    stream = torch.empty(sum(len(d) + 2 for d in documents), dtype=torch.int16)
    at = 0
    for raw in documents:
        end = at + len(raw) + 1
        stream[at] = BOS
        stream[at + 1 : end] = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        stream[end] = EOS
        at = end + 1
    return stream


def _split(documents: list[tuple[bytes, bytes]], val_fraction: float):
    """Split one domain, preferring whole held-out files over cutting text."""
    if len(documents) >= MIN_FILES_FOR_FILE_SPLIT:
        target = val_fraction * sum(len(raw) for _, raw in documents)
        held: set[bytes] = set()
        held_size = 0
        # Hash order is arbitrary but stable, so renaming files changes nothing.
        for digest, raw in sorted(documents):
            if held_size >= target:
                break
            if held_size + len(raw) <= 2 * target:
                held.add(digest)
                held_size += len(raw)
        if held_size >= target / 2:
            train = _to_stream([raw for d, raw in documents if d not in held])
            val = _to_stream([raw for d, raw in documents if d in held])
            return train, val, "files"
    stream = _to_stream([raw for _, raw in documents])
    n_val = max(2, int(len(stream) * val_fraction))
    return stream[:-n_val].clone(), stream[-n_val:].clone(), "tail"


def load_domains(data_dir: str | Path, val_fraction: float = 0.1) -> list[Domain]:
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Data directory not found: {root}")
    grouped: dict[str, list[Path]] = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        hidden = any(part.startswith(".") for part in relative.parts)
        if hidden or not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        name = relative.parts[0] if len(relative.parts) > 1 else "general"
        grouped.setdefault(name, []).append(path)

    domains: list[Domain] = []
    seen: set[bytes] = set()
    for name, paths in sorted(grouped.items()):
        documents = _read_documents(paths, seen)
        if not documents:
            continue
        train, val, how = _split(documents, val_fraction)
        if len(train) < 2:
            print(f"warning: skipping domain {name}: too little text", file=sys.stderr)
            continue
        digest = hashlib.sha256(b"".join(d for d, _ in documents)).hexdigest()
        domains.append(Domain(name, train, val, len(documents), how, digest))
    if not domains:
        raise FileNotFoundError(
            f"No usable .txt, .md, or .py files under {root}. "
            "Put UTF-8 files in folders such as english/, indonesian/ or python/."
        )
    return domains


def fingerprint(domains: list[Domain]) -> str:
    """Identify the exact train/validation data, to warn when a resume changes it."""
    parts = [f"{d.name}:{d.digest}:{len(d.train)}:{len(d.val)}" for d in domains]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def _window(stream: torch.Tensor, start: int, block_size: int):
    """One (input, target) pair, padded when the stream is shorter than a block."""
    chunk = stream[start : start + block_size + 1].long()
    x = torch.full((block_size,), PAD, dtype=torch.long)
    y = torch.full((block_size,), PAD, dtype=torch.long)
    n = len(chunk) - 1
    x[:n] = chunk[:-1]
    y[:n] = chunk[1:]
    return x, y


def sampling_weights(domains: list[Domain], weights: dict[str, float]) -> torch.Tensor:
    unknown = set(weights) - {d.name for d in domains}
    if unknown:
        print(f"warning: domain_weights names without data: {sorted(unknown)}", file=sys.stderr)
    result = torch.tensor([float(weights.get(d.name, 1.0)) for d in domains])
    if result.sum() <= 0:
        raise ValueError("domain_weights leaves nothing to sample from")
    return result


def sample_batch(
    domains: list[Domain],
    weights: torch.Tensor,
    batch_size: int,
    block_size: int,
    generator: torch.Generator,
):
    """Random training windows: pick a domain by weight, then a position in it."""
    picks = torch.multinomial(weights, batch_size, replacement=True, generator=generator)
    xs, ys = [], []
    for pick in picks.tolist():
        stream = domains[pick].train
        high = max(1, len(stream) - block_size)
        start = int(torch.randint(high, (1,), generator=generator))
        x, y = _window(stream, start, block_size)
        xs.append(x)
        ys.append(y)
    return torch.stack(xs), torch.stack(ys)


def eval_batches(stream: torch.Tensor, batch_size: int, block_size: int, max_batches: int):
    """Fixed, evenly spread, non-overlapping windows, so scores are comparable."""
    if len(stream) < 2:
        return
    starts = list(range(0, len(stream) - 1, block_size))
    limit = batch_size * max_batches
    if len(starts) > limit:
        starts = [starts[i * len(starts) // limit] for i in range(limit)]
    for i in range(0, len(starts), batch_size):
        pairs = [_window(stream, s, block_size) for s in starts[i : i + batch_size]]
        yield torch.stack([p[0] for p in pairs]), torch.stack([p[1] for p in pairs])
