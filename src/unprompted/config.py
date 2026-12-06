"""Experiment settings, loaded from JSON and validated before any work starts."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

# Settings that define the shape of the network. A resumed run must keep them.
MODEL_FIELDS = ("n_layer", "n_head", "n_embd", "block_size")


@dataclass
class Config:
    # data
    data_dir: str = "data/raw"
    val_fraction: float = 0.1
    # Relative sampling weight per domain folder. Unlisted domains weigh 1.0.
    domain_weights: dict[str, float] = field(default_factory=dict)

    # model
    block_size: int = 256
    n_layer: int = 2
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.0

    # training
    seed: int = 1337
    device: str = "cpu"
    threads: int = 0  # 0 keeps PyTorch's default
    batch_size: int = 4
    grad_accum: int = 1
    max_steps: int = 8000
    learning_rate: float = 3e-3
    min_learning_rate: float = 3e-4
    warmup_steps: int = 240
    weight_decay: float = 0.1
    grad_clip: float = 1.0

    # bookkeeping
    output_dir: str = "output/phone-small"
    log_interval: int = 80
    eval_interval: int = 800
    eval_batches: int = 10
    save_interval: int = 200

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if f.type == "int" and type(value) is not int:
                raise ValueError(f"{f.name} must be a whole number, got {value!r}")
            if f.type == "float" and type(value) not in (int, float):
                raise ValueError(f"{f.name} must be a number, got {value!r}")
            if f.type == "str" and not isinstance(value, str):
                raise ValueError(f"{f.name} must be text, got {value!r}")

        positive = (
            "block_size", "n_layer", "n_head", "n_embd", "batch_size", "grad_accum",
            "max_steps", "log_interval", "eval_interval", "eval_batches", "save_interval",
        )  # fmt: skip
        for name in positive:
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        if self.n_embd % self.n_head:
            raise ValueError("n_embd must be divisible by n_head")
        if (self.n_embd // self.n_head) % 2:
            raise ValueError("n_embd / n_head must be even (rotary positions use pairs)")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if not 0.0 < self.val_fraction <= 0.5:
            raise ValueError("val_fraction must be in (0, 0.5]")
        if self.learning_rate <= 0 or not 0 <= self.min_learning_rate <= self.learning_rate:
            raise ValueError("need learning_rate > 0 and 0 <= min_learning_rate <= learning_rate")
        if self.warmup_steps < 0 or self.threads < 0 or self.weight_decay < 0:
            raise ValueError("warmup_steps, threads and weight_decay cannot be negative")
        if self.grad_clip <= 0:
            raise ValueError("grad_clip must be > 0")
        if not isinstance(self.domain_weights, dict) or any(
            type(w) not in (int, float) or w < 0 for w in self.domain_weights.values()
        ):
            raise ValueError("domain_weights must map domain names to numbers >= 0")

    @classmethod
    def from_dict(cls, values: dict) -> Config:
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**values)

    @classmethod
    def from_json(cls, path: str | Path) -> Config:
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            raise ValueError(f"{path} must contain a JSON object")
        return cls.from_dict(values)

    def to_dict(self) -> dict:
        return asdict(self)
