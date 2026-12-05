"""Checkpoints are written atomically and loaded without running pickled code."""

from __future__ import annotations

import os
import pickle
from pathlib import Path

import torch

from .config import Config
from .model import UnpromptedGPT, build_model

FORMAT = 2


def save_checkpoint(path: str | Path, payload: dict) -> None:
    """Write to a temporary file, then rename: a killed process leaves no half file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as handle:
        torch.save({"format": FORMAT, **payload}, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def load_checkpoint(path: str | Path) -> dict:
    if not Path(path).is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        # weights_only refuses arbitrary Python objects, so loading cannot run code.
        data = torch.load(path, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, RuntimeError, EOFError) as error:
        raise ValueError(f"{path} is damaged or not a safe Unprompted checkpoint") from error
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValueError(f"{path} is not a format {FORMAT} checkpoint; retrain with this version")
    return data


def load_model(path: str | Path) -> tuple[UnpromptedGPT, Config, dict]:
    data = load_checkpoint(path)
    cfg = Config.from_dict(data["config"])
    model = build_model(cfg)
    model.load_state_dict(data["model"])
    model.eval()
    return model, cfg, data
