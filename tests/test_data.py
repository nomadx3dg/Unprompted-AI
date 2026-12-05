import torch

from unprompted import data
from unprompted.tokenizer import BOS, EOS, PAD, decode


def load(root):
    return {d.name: d for d in data.load_domains(root, 0.1)}


def test_every_domain_has_its_own_validation_text(corpus):
    domains = load(corpus)
    assert set(domains) == {"english", "indonesian", "python"}
    assert "cat" in decode(domains["english"].val.tolist())
    assert "kucing" in decode(domains["indonesian"].val.tolist())
    assert "def" in decode(domains["python"].val.tolist())


def test_documents_keep_indentation_and_markers(tmp_path):
    (tmp_path / "a.py").write_bytes(b"\xef\xbb\xbf    return 1\r\n" * 1)
    domain = load(tmp_path)["general"]
    ids = domain.train.tolist() + domain.val.tolist()
    assert (ids[0], ids[-1]) == (BOS, EOS)
    assert decode(ids) == "    return 1\n"


def test_many_files_are_split_by_whole_file(tmp_path):
    folder = tmp_path / "english"
    folder.mkdir()
    for i in range(20):
        (folder / f"{i}.txt").write_text(f"<file {i}>" + "x" * 50)
    domain = load(tmp_path)["english"]
    assert domain.split == "files"
    train = decode(domain.train.tolist())
    val = decode(domain.val.tolist())
    assert all((f"<file {i}>" in train) != (f"<file {i}>" in val) for i in range(20))


def test_bad_and_duplicate_files_are_skipped(tmp_path, capsys):
    (tmp_path / "a.txt").write_text("same text here")
    (tmp_path / "b.txt").write_text("same text here")
    (tmp_path / "c.txt").write_bytes(b"\xff\xfe\xfa")
    (tmp_path / ".hidden.txt").write_text("secret")
    assert load(tmp_path)["general"].files == 1
    warnings = capsys.readouterr().err
    assert "duplicate" in warnings and "UTF-8" in warnings


def test_fingerprint_follows_content(corpus):
    before = data.fingerprint(data.load_domains(corpus))
    assert before == data.fingerprint(data.load_domains(corpus))
    path = corpus / "english" / "a.txt"
    path.write_text(path.read_text().replace("cat", "dog"))
    assert before != data.fingerprint(data.load_domains(corpus))


def test_targets_are_inputs_shifted_by_one(corpus):
    domains = data.load_domains(corpus)
    x, y = data.sample_batch(domains, torch.ones(3), 16, 32, torch.Generator().manual_seed(0))
    assert x.shape == y.shape == (16, 32)
    assert torch.equal(x[:, 1:], y[:, :-1])


def test_streams_at_and_below_block_size_work():
    for length in (2, 9, 10):
        domain = data.Domain("t", torch.arange(length, dtype=torch.int16), None, 1, "tail", "")
        x, y = data.sample_batch([domain], torch.ones(1), 4, 8, torch.Generator())
        assert int((y[0] != PAD).sum()) == min(8, length - 1)


def test_zero_weight_domain_is_never_sampled(corpus):
    domains = data.load_domains(corpus)
    weights = data.sampling_weights(domains, {"english": 0, "indonesian": 0})
    x, _ = data.sample_batch(domains, weights, 32, 32, torch.Generator().manual_seed(0))
    assert all("k" not in decode(row.tolist()) for row in x)


def test_eval_windows_are_fixed_and_cover_a_short_stream_once():
    stream = torch.arange(100, dtype=torch.int16)
    batches = list(data.eval_batches(stream, 4, 16, 10))
    targets = torch.cat([y.flatten() for _, y in batches])
    assert targets[targets != PAD].tolist() == list(range(1, 100))
    assert len(list(data.eval_batches(stream, 4, 16, 1))) == 1
