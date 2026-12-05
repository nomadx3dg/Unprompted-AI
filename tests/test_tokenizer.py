from unprompted import tokenizer as tok

TEXT = "Halo, dunia! Héllo 🌏\ndef tambah(a, b):\n    return a + b\n"


def test_round_trip():
    assert tok.decode(tok.encode(TEXT)) == TEXT


def test_special_tokens_are_dropped():
    ids = tok.encode("hi", add_bos=True, add_eos=True)
    assert (ids[0], ids[-1]) == (tok.BOS, tok.EOS)
    assert tok.decode(ids) == "hi"


def test_stream_decoder_keeps_multibyte_characters_whole():
    decoder = tok.StreamDecoder()
    pieces = [decoder.feed(i) for i in tok.encode(TEXT)] + [decoder.flush()]
    assert "".join(pieces) == TEXT
    assert "�" not in "".join(pieces)
