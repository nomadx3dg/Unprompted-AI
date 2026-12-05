"""A reversible UTF-8 byte tokenizer with three reserved special IDs."""

class ByteTokenizer:
    BOS = 256
    EOS = 257
    PAD = 258
    VOCAB_SIZE = 259

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = list(text.encode("utf-8"))
        if add_bos:
            ids.insert(0, self.BOS)
        if add_eos:
            ids.append(self.EOS)
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        raw = bytearray()
        for token_id in ids:
            if 0 <= token_id <= 255:
                raw.append(token_id)
            elif not skip_special:
                raw.extend(f"<{token_id}>".encode())
        return raw.decode("utf-8", errors="replace")
