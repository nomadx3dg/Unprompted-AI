# Android / Termux

Intended device: an Android phone with 6 GB RAM and a MediaTek Helio G81-Ultra.

**Not yet tested on a phone.** The steps below are a starting point.

## PyTorch is the open question

The official PyTorch downloads are not built for Termux. Termux's own repositories
have offered a `python-torch` package; check whether yours does:

```bash
pkg update && pkg upgrade
pkg install python git
pkg search python-torch
```

Install Termux from F-Droid or its GitHub releases. If a package is listed:

```bash
pkg install python-torch python-numpy
git clone https://github.com/nomadx3dg/Unprompted-AI.git
cd Unprompted-AI
# Reuse the system PyTorch inside the virtual environment
python -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -e .          # no [train] extra, so pip leaves PyTorch alone
unprompted train --config configs/smoke.json
```

If the editable install fails, run without installing:

```bash
PYTHONPATH=src python -m unprompted train --config configs/smoke.json
```

If no compatible PyTorch exists for your phone, train on a computer and do not
install unofficial binaries from unknown sources.

## Memory

On an x86 test machine, merely importing PyTorch used about 600 MB (that was a
larger desktop build) and `phone-small` training peaked near 1 GB. A phone build
will differ. If Android kills the process, close other apps, then lower
`batch_size` and raise `grad_accum` by the same factor.

## Long runs

- Run `termux-wake-lock` so Android is less likely to suspend the process.
- If it is killed anyway, run the same command with `--resume`. At most
  `save_interval` steps are lost.
- `threads` sets the CPU threads used. Try 2 and 4 and keep whichever prints more
  tokens/s; using every core of a phone is often slower and hotter.
- Keep the phone cool and off soft surfaces. Stop if it becomes unusually hot.
- Do not expect GPU acceleration.

## Training elsewhere

A checkpoint is a single file. You can train on a computer, copy `last.pt` to the
phone and run `unprompted generate` there.
