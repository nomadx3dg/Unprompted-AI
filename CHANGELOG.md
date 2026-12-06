# Changelog

## 0.3.0

A lighter model that learns more per parameter. Checkpoints from 0.2 cannot be
loaded, so train again.

- Grouped-query attention: query heads share half as many key/value heads, giving
  about 8% fewer parameters and a smaller generation cache.
- Byte smearing: each embedding is mixed with the previous one.
- `phone-small` and the defaults now take four times as many, four times smaller
  optimizer steps over the same amount of text.
- Simpler model code.

On a 2.3 MB English and Python benchmark, the same text budget and three seeds, mean
validation loss fell from 1.470 to 1.392 nats per byte, and training took about 12%
longer. Indonesian and `phone-base` were not benchmarked.

## 0.2.0

A rewrite. Checkpoints from 0.1 are not compatible.

### Fixed

- Validation data was the tail of one combined stream, so with equal-sized folders
  it was entirely Python and no English or Indonesian was ever scored.
- Training crashed when a split held exactly `block_size + 1` tokens.
- Leading indentation at the start of each file was stripped.
- Prompts began with BOS, a token the model had never seen in training.
- Generation did not stop at end of document, and `--top-k 0` crashed.
- Checkpoints were loaded with `weights_only=False`, which can run code from a
  malicious file.
- A process killed while saving could leave a broken checkpoint.
- The README said datasets and checkpoints were ignored by Git, but there was no
  `.gitignore`.

### Changed

- One command, `unprompted {info,train,generate,eval}`, replaces
  `python -m unprompted.train` and `python -m unprompted.generate`.
- Model: rotary positions, RMSNorm, SwiGLU, key/value cache.
- Each run writes to its own `output_dir` as `last.pt` and `best.pt`
  (the `checkpoint` and `train_split` settings are gone; see `val_fraction`).

### Added

- Resume, safe stop, overwrite protection, learning-rate schedule, gradient
  accumulation, domain weights, metrics log.
- Per-domain evaluation and a parse-only check of generated Python.
- Smoke and larger configs, sample text, more tests, linting and CI.
