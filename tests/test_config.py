from pathlib import Path

import pytest

from unprompted.config import Config

CONFIGS = sorted((Path(__file__).parent.parent / "configs").glob("*.json"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_shipped_configs_are_valid(path):
    Config.from_json(path)


@pytest.mark.parametrize(
    "bad",
    [
        {"n_embd": 30, "n_head": 4},
        {"n_embd": 12, "n_head": 4},
        {"batch_size": 0},
        {"batch_size": "4"},
        {"val_fraction": 0},
        {"domain_weights": {"python": -1}},
        {"min_learning_rate": 1.0},
        {"nonsense": 1},
    ],
)
def test_bad_settings_are_rejected(bad):
    with pytest.raises(ValueError):
        Config.from_dict(bad)
