import pytest
torch = pytest.importorskip("torch")
from unprompted.model import UnpromptedGPT, count_parameters

def test_forward_and_loss():
    model = UnpromptedGPT(block_size=16, n_layer=1, n_head=2, n_embd=16)
    x = torch.randint(0, 259, (2, 12))
    y = torch.randint(0, 259, (2, 12))
    logits, loss = model(x, y)
    assert logits.shape == (2, 12, 259)
    assert loss.ndim == 0
    assert count_parameters(model) > 0

def test_cannot_exceed_context():
    model = UnpromptedGPT(block_size=8, n_layer=1, n_head=2, n_embd=16)
    with pytest.raises(ValueError):
        model(torch.zeros((1, 9), dtype=torch.long))
