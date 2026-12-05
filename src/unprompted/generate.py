"""Generate text from a local Unprompted checkpoint."""
import argparse
import torch
from .model import UnpromptedGPT
from .tokenizer import ByteTokenizer

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()
    device = torch.device("cpu")
    # Checkpoints are local files; load only files you trust.
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = checkpoint["config"]
    model = UnpromptedGPT(block_size=cfg["block_size"], n_layer=cfg["n_layer"],
                          n_head=cfg["n_head"], n_embd=cfg["n_embd"],
                          dropout=cfg["dropout"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    tokenizer = ByteTokenizer()
    prompt_ids = tokenizer.encode(args.prompt, add_bos=True)
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    output = model.generate(idx, args.tokens, args.temperature, args.top_k)[0].tolist()
    print(tokenizer.decode(output))

if __name__ == "__main__":
    main()
