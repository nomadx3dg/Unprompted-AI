from unprompted.tokenizer import ByteTokenizer

def test_round_trip_multilingual_and_python():
    tokenizer = ByteTokenizer()
    text = "Halo, dunia! Hello! def tambah(a, b):\n    return a + b\n"
    assert tokenizer.decode(tokenizer.encode(text)) == text

def test_special_tokens():
    tokenizer = ByteTokenizer()
    ids = tokenizer.encode("hi", add_bos=True, add_eos=True)
    assert ids[0] == tokenizer.BOS
    assert ids[-1] == tokenizer.EOS
    assert tokenizer.decode(ids) == "hi"
