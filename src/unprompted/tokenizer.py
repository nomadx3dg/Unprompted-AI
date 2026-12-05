"""A reversible UTF-8 byte tokenizer with three reserved special IDs."""

from __future__ import annotations

import codecs
from collections.abc import Iterable

BOS = 256  # start of a document
EOS = 257  # end of a document
PAD = 258  # filler, ignored by the loss
VOCAB_SIZE = 259


def encode(text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
    ids = list(text.encode("utf-8"))
    if add_bos:
        ids.insert(0, BOS)
    if add_eos:
        ids.append(EOS)
    return ids


def decode(ids: Iterable[int]) -> str:
    """Turn IDs back into text. Special IDs are dropped, broken UTF-8 becomes U+FFFD."""
    return bytes(i for i in ids if 0 <= i <= 255).decode("utf-8", errors="replace")


class StreamDecoder:
    """Decode one ID at a time without splitting multi-byte characters."""

    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def feed(self, token_id: int) -> str:
        if not 0 <= token_id <= 255:
            return ""
        return self._decoder.decode(bytes([token_id]))

    def flush(self) -> str:
        return self._decoder.decode(b"", final=True)
