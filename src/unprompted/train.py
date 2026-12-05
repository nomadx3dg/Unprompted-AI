"""CPU-first next-token training loop."""
import argparse
import random
from pathlib import Path
import torch
from .config import Config
from .data import get_batch, load_corpus, split_tokens
from .model import UnpromptedGPT, count_parameters

@torch.no_grad()
def estimate_loss(model, train_data, val_data, cfg):
    model.eval()
    results = {}
    for name, data in (("train", train_data), ("val", val_data)):
        losses = []
        for _ in range(cfg.eval_batches):
            x, y = get_batch(data, cfg.batch_size, cfg.block_size, cfg.device)
            _, loss = model(x, y)
            losses.append(loss.item())
        results[name] = sum(losses) / len(losses)
    model.train()
    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phone-small.json")
    args = parser.parse_args()
    cfg = Config.from_json(args.config)
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device(cfg.device)
    if device.type != "cpu" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested {device}, but CUDA is unavailable. Use device='cpu'.")
    tokens = load_corpus(cfg.data_dir)
    train_data, val_data = split_tokens(tokens, cfg.train_split)
    model = UnpromptedGPT(block_size=cfg.block_size, n_layer=cfg.n_layer,
                          n_head=cfg.n_head, n_embd=cfg.n_embd, dropout=cfg.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate,
                                  weight_decay=cfg.weight_decay)
    print(f"Device: {device}; tokens: {len(tokens)}; parameters: {count_parameters(model):,}")
    print("Training from random initialization; no pretrained weights are loaded.")
    model.train()
    for step in range(1, cfg.max_steps + 1):
        x, y = get_batch(train_data, cfg.batch_size, cfg.block_size, device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        if step % cfg.log_interval == 0:
            print(f"step {step}/{cfg.max_steps} | train batch loss {loss.item():.4f}")
        if step % cfg.eval_interval == 0 or step == cfg.max_steps:
            metrics = estimate_loss(model, train_data, val_data, cfg)
            print(f"evaluation | train {metrics['train']:.4f} | val {metrics['val']:.4f}")
            out = Path(cfg.checkpoint)
            out.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model_state": model.state_dict(),
                "config": cfg.__dict__,
                "step": step,
                "val_loss": metrics["val"],
            }, out)
            print(f"Saved checkpoint: {out}")
    print("Training complete.")

if __name__ == "__main__":
    main()
