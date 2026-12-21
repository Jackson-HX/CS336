"""Small single-device study run. The official trainer and config are unchanged."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cs336_basics.data import get_batch
from cs336_basics.model import BasicsTransformerLM
from cs336_basics.optimizer import get_cosine_lr
from cs336_basics.train_config import ModelConfig

ROOT = Path(__file__).resolve().parents[1] / "data" / "pilot"


def run(folder, steps, device):
    cfg = ModelConfig(context_length=256, d_model=256, d_ff=768, num_heads=4, num_layers=4)
    train, valid = [np.memmap(folder / f"{name}.bin", dtype=np.uint16, mode="r")
                    for name in ("train", "valid")]
    batch = 2
    if min(len(train), len(valid)) <= cfg.context_length or steps < 1:
        raise ValueError("Need >256 tokens per split and at least one step")
    torch.manual_seed(336)
    model = BasicsTransformerLM(**asdict(cfg)).to(device)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters on {device}; "
          f"{steps * batch * cfg.context_length:,} sampled training tokens")
    opt = torch.optim.AdamW(model.parameters(), betas=(0.9, 0.95), weight_decay=0.1)
    bf16 = device == "cuda" and torch.cuda.is_bf16_supported()

    def loss_on(x, y):
        with torch.autocast("cuda", dtype=torch.bfloat16) if bf16 else nullcontext():
            logits = model(x)
            return F.cross_entropy(logits.flatten(0, 1), y.flatten())

    # Same fixed validation windows for every run. Preserve the training RNG.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        batches = [get_batch(valid, batch, cfg.context_length, device) for _ in range(8)]
    history = []
    for i in range(steps):
        opt.param_groups[0]["lr"] = get_cosine_lr(i+1, 6e-4, 6e-5, max(1, steps//20), max(2, steps))
        opt.zero_grad(set_to_none=True)
        loss = loss_on(*get_batch(train, batch, cfg.context_length, device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if (i+1) % 50 == 0 or i+1 == steps:
            model.eval()
            with torch.no_grad():
                val = torch.stack([loss_on(x, y) for x, y in batches]).mean().item()
            model.train()
            metrics = dict(step=i+1, train_loss=loss.item(), validation_loss=val)
            print(metrics, flush=True)
            history.append(metrics)

    if device == "cuda":
        print(f"Peak allocated: {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
    if steps > 1:
        output = folder / f"run-{steps}"
        output.mkdir(exist_ok=True)
        (output / "loss.json").write_text(json.dumps(history, indent=2))
        (output / "model_config.json").write_text(json.dumps(asdict(cfg), indent=2))
        torch.save(model.state_dict(), output / "model.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["baseline", "student"], default="baseline")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    run(ROOT / args.split, args.steps, args.device)
