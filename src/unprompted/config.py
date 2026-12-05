from dataclasses import dataclass
import json
from pathlib import Path

@dataclass
class Config:
    seed: int = 1337
    data_dir: str = "data/raw"
    output_dir: str = "output"
    checkpoint: str = "output/unprompted.pt"
    block_size: int = 128
    batch_size: int = 2
    max_steps: int = 500
    eval_interval: int = 50
    eval_batches: int = 10
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    n_layer: int = 2
    n_head: int = 2
    n_embd: int = 64
    dropout: float = 0.0
    train_split: float = 0.9
    device: str = "cpu"
    log_interval: int = 10

    @classmethod
    def from_json(cls, path: str | Path):
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        known = cls.__dataclass_fields__.keys()
        unknown = set(values) - set(known)
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**values)
