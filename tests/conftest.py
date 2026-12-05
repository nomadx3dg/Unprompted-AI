import pytest

torch = pytest.importorskip("torch")


@pytest.fixture
def corpus(tmp_path):
    root = tmp_path / "data"
    for name, text in {
        "english": "the cat sat on the mat. " * 60,
        "indonesian": "kucing duduk di atas tikar. " * 60,
        "python": "def f(x):\n    return x + 1\n\n" * 60,
    }.items():
        (root / name).mkdir(parents=True)
        (root / name / "a.txt").write_text(text, encoding="utf-8")
    return root


@pytest.fixture
def config(corpus, tmp_path):
    from unprompted.config import Config

    return Config(
        data_dir=str(corpus), output_dir=str(tmp_path / "run"), block_size=32, n_layer=1,
        n_head=2, n_embd=16, batch_size=2, grad_accum=2, max_steps=8, warmup_steps=2,
        log_interval=4, eval_interval=4, eval_batches=2, save_interval=2, dropout=0.1,
    )  # fmt: skip
