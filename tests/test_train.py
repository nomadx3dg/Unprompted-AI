import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from unprompted import train as training
from unprompted.checkpoint import load_checkpoint, load_model
from unprompted.cli import main


def test_training_writes_checkpoints_and_metrics(config):
    result = training.train(config)
    out = Path(config.output_dir)
    assert result["step"] == config.max_steps
    assert (out / "best.pt").is_file() and (out / "last.pt").is_file()
    assert not list(out.glob("*.tmp"))
    records = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in records] == [4, 8]


def test_loss_goes_down(config):
    cfg = replace(config, max_steps=60, eval_interval=60, learning_rate=1e-2, dropout=0.0)
    assert training.train(cfg)["val_loss"] < 4.0  # random guessing is about 5.56


def test_interrupted_then_resumed_equals_uninterrupted(config, tmp_path, monkeypatch):
    training.train(config)
    expected = load_checkpoint(Path(config.output_dir) / "last.pt")["model"]

    split = replace(config, output_dir=str(tmp_path / "split"))
    real = training.learning_rate_at
    stop = training.StopRequest()

    def stop_at_step_three(step, cfg):
        if step == 3:
            stop.requested = True
        return real(step, cfg)

    with monkeypatch.context() as patch:
        patch.setattr(training, "StopRequest", lambda: stop)
        patch.setattr(training, "learning_rate_at", stop_at_step_three)
        assert training.train(split)["step"] == 3
    assert training.train(split, resume=True)["step"] == config.max_steps

    actual = load_checkpoint(Path(split.output_dir) / "last.pt")["model"]
    for name, weights in expected.items():
        assert torch.equal(weights, actual[name]), name


def test_existing_run_is_protected(config):
    training.train(config)
    with pytest.raises(FileExistsError):
        training.train(config)
    training.train(config, overwrite=True)
    with pytest.raises(ValueError, match="n_embd"):
        training.train(replace(config, n_embd=32), resume=True)


def test_learning_rate_schedule(config):
    rates = [training.learning_rate_at(s, config) for s in range(1, config.max_steps + 1)]
    assert max(rates) == rates[config.warmup_steps - 1] == config.learning_rate
    assert rates[-1] == pytest.approx(config.min_learning_rate)


def test_unsafe_checkpoint_is_refused(tmp_path):
    class Payload:
        def __reduce__(self):
            return (print, ("this must never run",))

    path = tmp_path / "evil.pt"
    torch.save({"format": 3, "model": Payload()}, path)
    with pytest.raises(ValueError):
        load_model(path)


def test_older_checkpoint_gets_a_clear_message(tmp_path):
    path = tmp_path / "old.pt"
    torch.save({"format": 2}, path)
    with pytest.raises(ValueError, match="retrain"):
        load_model(path)


def test_command_line_end_to_end(config, tmp_path, capsys):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config.to_dict()))
    checkpoint = str(Path(config.output_dir) / "last.pt")
    assert main(["info", "--config", str(path)]) == 0
    assert main(["train", "--config", str(path)]) == 0
    assert main(["eval", "--checkpoint", checkpoint, "--python-samples", "2"]) == 0
    assert main(["generate", "--checkpoint", checkpoint, "--prompt", "Halo", "--tokens", "5"]) == 0
    output = capsys.readouterr().out
    assert "bits/byte" in output and "Halo" in output
    assert main(["generate", "--checkpoint", "missing.pt"]) == 1
