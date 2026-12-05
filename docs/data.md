# Data

## Layout

Each folder directly under `data/raw/` is a **domain**. `english`, `indonesian` and
`python` are provided; you may add others. Files are read recursively (`.txt`,
`.md`, `.py`). Files placed directly in `data/raw/` form a domain called `general`.

The loader:

- wraps every file in BOS and EOS markers;
- keeps indentation, removes a byte-order mark and normalizes line endings;
- skips hidden files, empty files, exact duplicates and files that are not UTF-8
  (with a warning for the last two).

Everything under `data/raw/` is ignored by Git.

## Validation split

Each domain is split on its own, `val_fraction` (default 10%) for validation.

- **10 or more files:** whole files are held out, chosen by content hash.
- **Fewer files** (or file sizes too uneven): the end of the domain's text is held out.

Many separate files give a more honest score than one large file. Adding files can
change which ones are held out, so compare scores only between runs on the same
data. Resuming on changed data prints a warning and restarts `best` tracking.

Only exact duplicates are detected. Remove near-duplicates yourself, or they can
appear on both sides of the split.

## Balance

`domain_weights` sets how often each domain is sampled, for example
`{"english": 1, "indonesian": 2, "python": 1}`. A weight of 0 leaves a domain out of
training (it is still scored). A very small domain with a high weight is repeated
often and will be memorized.

## Checklist

- Use text you wrote, public-domain text, or text whose license permits this use.
- Record sources and licenses if you plan to publish a dataset or a model.
- Remove passwords, API keys, private messages and personal data. A small model can
  reproduce its training text word for word.
- Exclude generated code you have not reviewed.
