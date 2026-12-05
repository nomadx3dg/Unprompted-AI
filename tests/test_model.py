import pytest
import torch

from unprompted.model import UnpromptedGPT, sample
from unprompted.tokenizer import BOS, PAD, VOCAB_SIZE


@pytest.fixture
def model():
    torch.manual_seed(0)
    return UnpromptedGPT(block_size=16, n_layer=2, n_head=2, n_embd=16).eval()


def random_ids(length):
    return torch.randint(0, 256, (2, length), generator=torch.Generator().manual_seed(1))


def test_shapes_and_loss(model):
    x = random_ids(12)
    logits, loss, cache = model(x, x)
    assert logits.shape == (2, 12, VOCAB_SIZE)
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert cache[0][0].shape == (2, 2, 12, 8)


def test_padding_targets_do_not_count(model):
    x = random_ids(8)
    padded = x.clone()
    padded[:, 4:] = PAD
    _, loss, _ = model(x, padded)
    _, expected, _ = model(x[:, :4], x[:, :4])
    assert torch.allclose(loss, expected, atol=1e-5)


def test_no_peeking_at_the_future(model):
    x = random_ids(12)
    changed = x.clone()
    changed[:, 8:] = (changed[:, 8:] + 1) % 256
    assert torch.allclose(model(x)[0][:, :8], model(changed)[0][:, :8], atol=1e-5)


@pytest.mark.parametrize("chunks", [[1] * 16, [5, 1, 1, 9], [7, 4, 5]])
def test_cached_decoding_matches_full_forward(model, chunks):
    x = random_ids(16)
    full = model(x)[0]
    cache, outputs, at = None, [], 0
    for size in chunks:
        logits, _, cache = model(x[:, at : at + size], cache=cache)
        outputs.append(logits)
        at += size
    assert torch.allclose(torch.cat(outputs, dim=1), full, atol=1e-4)


def test_cannot_exceed_context(model):
    with pytest.raises(ValueError):
        model(random_ids(17))


def test_generation_runs_past_the_context_window(model):
    tokens = list(model.generate([BOS], 50, generator=torch.Generator().manual_seed(0)))
    assert len(tokens) == 50
    assert not {BOS, PAD} & set(tokens)


def test_generation_is_repeatable_and_restores_training_mode(model):
    model.train()
    runs = [
        list(model.generate([BOS, 65], 20, generator=torch.Generator().manual_seed(5)))
        for _ in range(2)
    ]
    assert runs[0] == runs[1]
    assert model.training


def test_sampling_controls():
    logits = torch.zeros(VOCAB_SIZE)
    logits[7] = 10.0
    for options in ((0, 0, 1.0), (1.0, 1, 1.0), (1.0, 0, 0.5)):
        assert sample(logits, *options) == 7
    with pytest.raises(ValueError):
        list(UnpromptedGPT(block_size=8, n_embd=16).generate([BOS], 1, temperature=-1))
