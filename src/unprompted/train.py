"""CPU-first training loop that survives being interrupted."""

from __future__ import annotations

import json
import math
import random
import signal
import sys
import threading
import time
from pathlib import Path

import torch

from .checkpoint import load_checkpoint, save_checkpoint
from .config import MODEL_FIELDS, Config
from .data import fingerprint, load_domains, sample_batch, sampling_weights
from .evaluate import domain_losses, mean_loss
from .model import build_model, count_parameters


def learning_rate_at(step: int, cfg: Config) -> float:
    """Linear warmup, then cosine decay to min_learning_rate. Steps start at 1."""
    if step <= cfg.warmup_steps:
        return cfg.learning_rate * step / cfg.warmup_steps
    span = max(1, cfg.max_steps - cfg.warmup_steps)
    progress = min(1.0, (step - cfg.warmup_steps) / span)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return cfg.min_learning_rate + cosine * (cfg.learning_rate - cfg.min_learning_rate)


def build_optimizer(model, cfg: Config):
    # Decay weight matrices only; normalization scales are left alone.
    parameters = [p for p in model.parameters() if p.requires_grad]
    groups = [
        {"params": [p for p in parameters if p.dim() >= 2], "weight_decay": cfg.weight_decay},
        {"params": [p for p in parameters if p.dim() < 2], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=cfg.learning_rate, betas=(0.9, 0.95))


class StopRequest:
    """First Ctrl-C finishes the current step and saves. The second one quits."""

    def __init__(self) -> None:
        self.requested = False
        self._previous: dict = {}

    def __enter__(self):
        if threading.current_thread() is threading.main_thread():
            for number in (signal.SIGINT, signal.SIGTERM):
                self._previous[number] = signal.signal(number, self._handle)
        return self

    def __exit__(self, *_):
        for number, handler in self._previous.items():
            signal.signal(number, handler)

    def _handle(self, *_):
        if self.requested:
            raise KeyboardInterrupt
        self.requested = True
        print("\nStopping after this step; press Ctrl-C again to quit now.", file=sys.stderr)


def train(cfg: Config, resume: bool = False, overwrite: bool = False) -> dict:
    out = Path(cfg.output_dir)
    last_path, best_path = out / "last.pt", out / "best.pt"
    metrics_path = out / "metrics.jsonl"
    if resume and overwrite:
        raise ValueError("Choose either resume or overwrite, not both")
    if not resume and not overwrite and last_path.exists():
        raise FileExistsError(
            f"{last_path} already exists. Use --resume to continue it, "
            "--overwrite to discard it, or set a different output_dir."
        )
    if cfg.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; set device to 'cpu'")
    device = torch.device(cfg.device)
    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    domains = load_domains(cfg.data_dir, cfg.val_fraction)
    weights = sampling_weights(domains, cfg.domain_weights)
    data_id = fingerprint(domains)
    sampler = torch.Generator().manual_seed(cfg.seed)
    model = build_model(cfg).to(device)
    optimizer = build_optimizer(model, cfg)
    step, best = 0, float("inf")

    if resume:
        saved = load_checkpoint(last_path)
        changed = [k for k in MODEL_FIELDS if saved["config"][k] != getattr(cfg, k)]
        if changed:
            raise ValueError(f"Cannot resume: model settings changed: {', '.join(changed)}")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        # The config wins over the saved value; the first group is the decayed one.
        optimizer.param_groups[0]["weight_decay"] = cfg.weight_decay
        sampler.set_state(saved["sampler_state"])
        torch.set_rng_state(saved["torch_rng_state"])
        step, best = saved["step"], saved["best_val_loss"]
        if saved["data_fingerprint"] != data_id:
            print(
                "warning: training data changed since the checkpoint; validation scores "
                "are not comparable, so 'best' tracking restarts.",
                file=sys.stderr,
            )
            best = float("inf")
        if step >= cfg.max_steps:
            print(f"Already at step {step}; raise max_steps to train further.")
            return {"step": step, "best_val_loss": best}
    else:
        out.mkdir(parents=True, exist_ok=True)
        for stale in (last_path, best_path, metrics_path):
            stale.unlink(missing_ok=True)

    def state() -> dict:
        return {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": cfg.to_dict(),
            "step": step,
            "best_val_loss": best,
            "sampler_state": sampler.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "data_fingerprint": data_id,
        }

    print(f"Device: {device} | parameters: {count_parameters(model):,} | starting at step {step}")
    for d in domains:
        print(
            f"  {d.name}: {d.files} files, {len(d.train):,} train / "
            f"{len(d.val):,} val tokens ({d.split} split)"
        )

    model.train()
    out.mkdir(parents=True, exist_ok=True)
    window_loss, window_steps, window_start = 0.0, 0, time.monotonic()
    val_loss = None
    with StopRequest() as stop, open(metrics_path, "a", encoding="utf-8") as log:
        while step < cfg.max_steps and not stop.requested:
            lr = learning_rate_at(step + 1, cfg)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(cfg.grad_accum):
                x, y = sample_batch(domains, weights, cfg.batch_size, cfg.block_size, sampler)
                _, loss, _ = model(x.to(device), y.to(device))
                (loss / cfg.grad_accum).backward()
                step_loss += loss.item() / cfg.grad_accum
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            if not math.isfinite(step_loss) or not torch.isfinite(norm):
                raise FloatingPointError(
                    f"Loss or gradient became non-finite at step {step + 1}; "
                    "the last checkpoint is intact. Try a lower learning_rate."
                )
            optimizer.step()
            step += 1
            window_loss += step_loss
            window_steps += 1

            if step % cfg.log_interval == 0 or step == cfg.max_steps:
                elapsed = max(time.monotonic() - window_start, 1e-9)
                rate = window_steps * cfg.grad_accum * cfg.batch_size * cfg.block_size / elapsed
                eta = (cfg.max_steps - step) * elapsed / window_steps / 60
                print(
                    f"step {step}/{cfg.max_steps} | loss {window_loss / window_steps:.4f} "
                    f"| lr {lr:.2e} | {rate:,.0f} tok/s | ~{eta:.1f} min left"
                )
                window_loss, window_steps, window_start = 0.0, 0, time.monotonic()

            if step % cfg.eval_interval == 0 or step == cfg.max_steps:
                losses = domain_losses(model, domains, cfg, cfg.eval_batches)
                if losses:
                    val_loss = mean_loss(losses)
                    detail = " | ".join(f"{k} {v:.4f}" for k, v in losses.items())
                    print(f"validation {val_loss:.4f} ({detail})")
                    log.write(json.dumps({"step": step, "val_loss": val_loss, **losses}) + "\n")
                    log.flush()
                    if val_loss < best:
                        best = val_loss
                        save_checkpoint(best_path, state())
                save_checkpoint(last_path, state())
                window_start = time.monotonic()  # do not count evaluation as training time
                window_loss, window_steps = 0.0, 0
            elif step % cfg.save_interval == 0:
                save_checkpoint(last_path, state())

        save_checkpoint(last_path, state())
    print(f"{'Stopped' if stop.requested else 'Finished'} at step {step}. Saved {last_path}")
    return {"step": step, "best_val_loss": best, "val_loss": val_loss}
