# Unprompted

**Unprompted** is an experimental, from-scratch, decoder-only Transformer language model designed for learning and small-scale CPU training. The initial goal is to experiment with English, Bahasa Indonesia, and Python code on constrained hardware, including Android phones.

> **Status:** starter template / research prototype. This is not a pretrained assistant. It begins with randomly initialized weights and needs substantial, properly licensed training data before it can develop useful language or coding ability.

## Principles

- No pretrained model weights.
- Small, inspectable architecture first.
- UTF-8 byte-level tokenizer: no vocabulary training required.
- Local datasets; only use data you have permission to use.
- Evaluate with held-out data and code tests, not training loss alone.

## Starter configuration

`configs/phone-small.json` uses a tiny CPU-first configuration:

| Setting | Default |
|---|---:|
| Transformer blocks | 2 |
| Attention heads | 2 |
| Embedding width | 64 |
| Context length | 128 bytes |
| Vocabulary | 259 IDs |
| Batch size | 2 |
| Device | CPU |
| Precision | FP32 |

Vocabulary IDs 0–255 represent bytes; 256 is BOS, 257 EOS, and 258 PAD. UTF-8 characters may use multiple bytes, so context length is measured in bytes, not words. This model is a pipeline test, not a capable assistant.

## Layout

```text
Unprompted-AI/
├── configs/phone-small.json
├── data/raw/{english,indonesian,python}/
├── docs/{android,data}.md
├── output/                 # checkpoints; git-ignored
├── src/unprompted/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── generate.py
│   ├── model.py
│   ├── tokenizer.py
│   └── train.py
├── tests/
├── .gitignore
└── pyproject.toml
```

## Setup

Python 3.10+ is recommended. On a normal Linux/macOS/Windows Python environment:

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -e ".[train,dev]"
```

On Android/Termux, read [docs/android.md](docs/android.md) before installing PyTorch. PyTorch availability is the main uncertainty on this device; do not assume `pip install torch` works on every Android build.

## Add data

Put UTF-8 `.txt`, `.md`, or `.py` files in:

- `data/raw/english/`
- `data/raw/indonesian/`
- `data/raw/python/`

The loader reads these files recursively. Dataset files are ignored by Git by default. See [docs/data.md](docs/data.md) for data hygiene and licensing notes.

## Test and train

```bash
python -c "import torch; print(torch.__version__)"
python -m pytest
python -m unprompted.train --config configs/phone-small.json
```

The default config is intentionally small. Start with a handful of short text files and a small `max_steps`; monitor RAM, temperature, and runtime.

Generate from a saved checkpoint:

```bash
python -m unprompted.generate \
  --checkpoint output/unprompted.pt \
  --prompt "Halo, nama saya"
```

## Limitations

- A few megabytes of text are enough to test the pipeline, not enough to create a capable multilingual coding model.
- Byte tokens are simple and universal but less sequence-efficient than BPE or another subword tokenizer.
- CPU training can be slow. Increase model size only after measuring memory and speed.
- Android PyTorch installation depends on the device, Python build, and available wheels.
- Model-generated code is untrusted. Never execute it automatically.
- This repository makes no performance or benchmark claims.

## License

The repository's existing GNU Affero General Public License v3.0 is retained. See `LICENSE`.
