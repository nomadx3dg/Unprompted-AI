<p align="center">
  <img src="docs/assets/banner.svg" alt="Unprompted: a language model from scratch" width="100%">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> &nbsp;|&nbsp;
  <a href="#training">Training</a> &nbsp;|&nbsp;
  <a href="#configurations">Configurations</a> &nbsp;|&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;|&nbsp;
  <a href="docs/data.md">Data guide</a> &nbsp;|&nbsp;
  <a href="docs/android.md">Android guide</a>
</p>

---

## Overview

Unprompted is a compact, byte-level language model trained from random weights on
locally held text. It targets English, Bahasa Indonesia and Python on modest
hardware, including Android phones.

**Project status:** experimental. No pretrained weights are included, and a model of
this size is not suited to use as an assistant or to writing working programs.

---

## Quick start

**Requirements:** Python 3.10 or newer and PyTorch 2.1 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
python -m pip install -e ".[train,dev]"

unprompted train --config configs/smoke.json
unprompted generate --checkpoint output/smoke/last.pt --prompt "Halo"
```

The smoke run only checks that everything works; its output is gibberish.
On a phone, read the [Android guide](docs/android.md) first.

---

## Training

Put `.txt`, `.md` or `.py` files in `data/raw/english/`, `data/raw/indonesian/` and
`data/raw/python/` ([data guide](docs/data.md)), then:

```bash
unprompted info  --config configs/phone-small.json
unprompted train --config configs/phone-small.json
```

Ctrl-C saves and stops. Add `--resume` to continue. To train past `max_steps`,
raise it and resume.

---

## Inference and evaluation

```bash
unprompted generate --checkpoint output/phone-small/best.pt --prompt "def "
unprompted generate --checkpoint output/phone-small/best.pt --interactive
unprompted eval     --checkpoint output/phone-small/best.pt --python-samples 50
```

`eval` reports loss per language (lower is better; random is about 5.5) and how many
generated functions parse. Generated code is never executed.

---

## Configurations

| Config             | Layers / heads / width | Context   | Parameters |
|:-------------------|:-----------------------|:----------|:-----------|
| `smoke.json`       | 1 / 2 / 32             | 64 bytes  | 20 K       |
| `phone-small.json` | 2 / 4 / 128            | 256 bytes | 0.40 M     |
| `phone-base.json`  | 4 / 6 / 192            | 256 bytes | 1.7 M      |

On a 2-thread x86 machine (not a phone), `phone-small` takes about 12 minutes for a
full run and `phone-base` about 11 hours.

All settings and their defaults are in
[`config.py`](src/unprompted/config.py).

---

## Architecture

```text
bytes -> embedding -> [ attention (rotary) -> SwiGLU ] x n_layer -> next byte
```

Pre-norm Transformer with RMSNorm, tied embeddings and a key/value cache. Grouped-query
attention keeps it light, and byte smearing mixes each byte with the one before it
(see the [changelog](CHANGELOG.md) for measurements). Trained
with AdamW, warmup and cosine decay. Checkpoints are saved atomically and loaded
without running pickled code.

---

## Limitations

- A few megabytes of text will not produce a capable multilingual or coding model.
- Android support has not yet been tested on a device.
- Generated code should be treated as untrusted.

---

## Development

```bash
ruff check . && ruff format --check .
pytest
```

Checkpoints from earlier versions cannot be loaded; see the [changelog](CHANGELOG.md).

---

## License

Released under the [GNU Affero General Public License v3.0](LICENSE).
