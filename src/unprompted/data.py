"""Load local UTF-8 corpora and produce next-byte prediction batches."""
from pathlib import Path
import torch
from .tokenizer import ByteTokenizer

EXTENSIONS = {".txt", ".md", ".py"}

def load_corpus(data_dir: str | Path, tokenizer=None) -> list[int]:
    tokenizer = tokenizer or ByteTokenizer()
    root = Path(data_dir)
    paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)
    chunks = []
    for path in paths:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        if text:
            chunks.extend(tokenizer.encode(text, add_eos=True))
    if not chunks:
        raise FileNotFoundError(
            f"No non-empty .txt, .md, or .py files found under {root}. "
            "Add UTF-8 training files to data/raw/english, indonesian, or python."
        )
    return chunks

def split_tokens(tokens: list[int], train_split: float = 0.9):
    if not 0.5 <= train_split < 1.0:
        raise ValueError("train_split must be >= 0.5 and < 1.0")
    split = int(len(tokens) * train_split)
    if split < 2 or len(tokens) - split < 2:
        raise ValueError("Corpus is too small for train/validation split; add more text.")
    return torch.tensor(tokens[:split], dtype=torch.long), torch.tensor(tokens[split:], dtype=torch.long)

def get_batch(data: torch.Tensor, batch_size: int, block_size: int, device="cpu"):
    if data.numel() <= block_size:
        raise ValueError(f"Need more than {block_size} tokens; found {data.numel()}.")
    starts = torch.randint(0, data.numel() - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in starts])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)
