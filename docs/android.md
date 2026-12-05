# Android / Termux notes

Target device for the initial experiment: Android phone with 6 GB RAM and MediaTek Helio G81-Ultra.

## Important compatibility warning

The model code uses PyTorch for tensors, automatic differentiation, and optimization. Installing Python in Termux does not guarantee that a compatible PyTorch wheel exists for your Android/CPU/Python combination. Official PyTorch installation support is primarily aimed at supported desktop/server platforms; Android deployment runtimes are not automatically equivalent to a full training environment.

Before proceeding:

1. Install Termux from its official F-Droid or GitHub distribution, not an unrelated repack.
2. Update packages: `pkg update && pkg upgrade`.
3. Install Python and basic build tools: `pkg install python git clang cmake`.
4. Check your Python version and architecture: `python --version` and `uname -m`.
5. Check current PyTorch installation guidance and wheel compatibility for that exact environment.
6. If no compatible PyTorch build is available, do not force-install random unofficial binaries. Develop and test on a computer or supported cloud environment, or implement a separate educational NumPy-only toy trainer (which will be much slower and is not included in this PyTorch training path).

## Phone safety / stability

- Close memory-heavy apps before experiments.
- Start with the supplied tiny configuration and a very small corpus.
- Keep the phone plugged in only if it remains cool; avoid direct sunlight and soft surfaces.
- Stop if the phone becomes unusually hot, throttles heavily, or Android kills the process.
- Keep checkpoints small and save regularly.
- Do not expect GPU acceleration from the Helio G81-Ultra without verified backend support.
- Android may terminate long-running background processes. Keep Termux in the foreground and disable battery optimization only if you understand the battery impact.

## Suggested first smoke test

Use a few short UTF-8 files, temporarily set `max_steps` to 5 and `eval_interval` to 5, and confirm that one checkpoint is written. This only verifies the pipeline; it does not meaningfully train a language model.
