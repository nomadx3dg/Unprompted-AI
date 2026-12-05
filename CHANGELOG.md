# Changelog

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
