# Dataset guidance

Unprompted's initial training objective is next-byte prediction over a mixed corpus.

## Folders

- `data/raw/english/`: English prose and documentation.
- `data/raw/indonesian/`: Bahasa Indonesia prose and documentation.
- `data/raw/python/`: Python source, tutorials, and carefully selected examples.

The loader recursively reads UTF-8 `.txt`, `.md`, and `.py` files. Each file is separated with an EOS token. Files are concatenated into one stream before the train/validation split, so avoid placing unrelated sensitive material in the corpus.

## Quality checklist

- Use material you wrote, public-domain material, or content whose license permits this use.
- Keep source and license information in a separate manifest if you later publish the dataset.
- Remove passwords, API keys, private messages, personal data, and secrets.
- Deduplicate near-identical files.
- Exclude generated code you have not reviewed.
- Keep validation material separate in future versions to prevent leakage.
- Preserve Python indentation and line endings.
- Balance the three domains intentionally; folder names do not automatically balance sampling.

The starter currently concatenates files into one token stream and samples uniformly by token position. This means the largest corpus contributes most training examples. A future improvement is per-domain sampling with explicit configurable weights.
