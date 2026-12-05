"""Command line entry point: unprompted {info,train,generate,eval}."""

from __future__ import annotations

import argparse
import os
import sys

from . import __version__
from .config import Config

DEFAULT_CONFIG = "configs/phone-small.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="unprompted", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    info = commands.add_parser("info", help="show model size and data, without training")
    info.add_argument("--config", default=DEFAULT_CONFIG)

    train = commands.add_parser("train", help="train from scratch or resume")
    train.add_argument("--config", default=DEFAULT_CONFIG)
    mode = train.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="continue from last.pt")
    mode.add_argument("--overwrite", action="store_true", help="discard the previous run")

    generate = commands.add_parser("generate", help="continue a prompt")
    generate.add_argument("--checkpoint", required=True)
    generate.add_argument("--prompt", default="")
    generate.add_argument("--interactive", action="store_true", help="read prompts in a loop")
    generate.add_argument("--tokens", type=int, default=200, help="maximum new bytes")
    generate.add_argument("--temperature", type=float, default=0.8, help="0 is greedy")
    generate.add_argument("--top-k", type=int, default=40, help="0 turns it off")
    generate.add_argument("--top-p", type=float, default=0.95)
    generate.add_argument("--seed", type=int)

    evaluate = commands.add_parser("eval", help="score a checkpoint on held-out data")
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--data-dir", help="defaults to the checkpoint's data_dir")
    evaluate.add_argument("--batches", type=int, default=50, help="maximum batches per domain")
    evaluate.add_argument(
        "--python-samples", type=int, default=0, help="also syntax-check this many samples"
    )
    return parser


def run_info(args) -> None:
    from .data import load_domains
    from .model import build_model, count_parameters

    cfg = Config.from_json(args.config)
    parameters = count_parameters(build_model(cfg))
    print(f"parameters: {parameters:,} (~{parameters * 4 / 2**20:.1f} MB as FP32 weights)")
    print(f"context: {cfg.block_size} bytes")
    print(f"tokens per step: {cfg.batch_size * cfg.grad_accum * cfg.block_size:,}")
    for d in load_domains(cfg.data_dir, cfg.val_fraction):
        print(f"{d.name}: {d.files} files, {len(d.train):,} train / {len(d.val):,} val tokens")


def run_generate(args) -> None:
    import torch

    from .checkpoint import load_model
    from .tokenizer import BOS, EOS, StreamDecoder, encode

    if args.tokens < 1:
        raise ValueError("--tokens must be at least 1")
    model, _, _ = load_model(args.checkpoint)
    generator = torch.Generator()
    if args.seed is None:
        generator.seed()
    else:
        generator.manual_seed(args.seed)

    def respond(prompt: str) -> None:
        decoder = StreamDecoder()
        print(prompt, end="", flush=True)
        for token in model.generate(
            [BOS, *encode(prompt)], args.tokens, args.temperature,
            args.top_k, args.top_p, generator, stop_id=EOS,
        ):  # fmt: skip
            print(decoder.feed(token), end="", flush=True)
        print(decoder.flush())

    if not args.interactive:
        respond(args.prompt)
        return
    print("Empty line or Ctrl-D quits. Each prompt is independent.")
    while True:
        try:
            prompt = input("> ")
        except EOFError:
            return
        if not prompt:
            return
        respond(prompt)


def run_eval(args) -> None:
    from .checkpoint import load_model
    from .data import load_domains
    from .evaluate import bits_per_byte, domain_losses, mean_loss, python_syntax_rate

    if args.batches < 1 or args.python_samples < 0:
        raise ValueError("--batches must be >= 1 and --python-samples >= 0")
    model, cfg, data = load_model(args.checkpoint)
    domains = load_domains(args.data_dir or cfg.data_dir, cfg.val_fraction)
    losses = domain_losses(model, domains, cfg, args.batches)
    if not losses:
        raise ValueError("No validation text to score")
    print(f"checkpoint step: {data['step']}")
    for name, loss in [*losses.items(), ("mean", mean_loss(losses))]:
        print(f"{name:12s} loss {loss:.4f} | {bits_per_byte(loss):.3f} bits/byte")
    if args.python_samples:
        rate = python_syntax_rate(model, args.python_samples)
        print(f"python samples that parse: {rate:.0%} of {args.python_samples}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "info":
            run_info(args)
        elif args.command == "train":
            from .train import train

            train(Config.from_json(args.config), args.resume, args.overwrite)
        elif args.command == "generate":
            run_generate(args)
        else:
            run_eval(args)
    except BrokenPipeError:
        # The reader went away (for example `| head`). Silence the exit-time flush too.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 1
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        print("error: PyTorch is not installed; see README.md", file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError, FloatingPointError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
