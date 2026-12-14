"""Étape 4 : entraînement (prédiction du token suivant, Cross-Entropy)."""
import argparse
import csv
import math
import time
from dataclasses import asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from model import GPT, GPTConfig

ROOT = Path(__file__).parent
DATA, OUT = ROOT / "data", ROOT / "out"


def get_batch(split, block_size, batch_size, device):
    """Moitié de texte encyclopédique, moitié d'exemples symptômes -> maladie."""
    xs, ys = [], []
    for data, count in zip(split, (batch_size // 2, batch_size - batch_size // 2)):
        for i in torch.randint(len(data) - block_size - 1, (count,)).tolist():
            chunk = torch.from_numpy(data[i:i + block_size + 1].astype(np.int64))
            xs.append(chunk[:-1])
            ys.append(chunk[1:])
    return torch.stack(xs).to(device), torch.stack(ys).to(device)


@torch.no_grad()
def estimate_loss(model, split, batch_size, device, batches=20):
    """Perte séparée sur le texte et sur les exemples."""
    model.eval()
    result = []
    for data in split:
        total = 0.0
        for _ in range(batches):
            x, y = get_batch((data, data), model.cfg.block_size, batch_size, device)
            total += model(x, y)[1].item()
        result.append(total / batches)
    model.train()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iters", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--eval-every", type=int, default=200)
    args = parser.parse_args()

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(exist_ok=True)
    train = [np.load(DATA / f"{n}_train.npy") for n in ("text", "qa")]
    val = [np.load(DATA / f"{n}_val.npy") for n in ("text", "qa")]

    from tokenizers import Tokenizer
    cfg = GPTConfig(vocab_size=Tokenizer.from_file(str(DATA / "tokenizer.json")).get_vocab_size())
    model = GPT(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{n_params:,} paramètres, device={device}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)

    def lr_at(step):
        warmup = min(100, args.iters // 10 + 1)
        if step < warmup:
            return args.lr * (step + 1) / warmup
        progress = (step - warmup) / max(1, args.iters - warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))

    history, start = [], time.time()
    model.train()
    for step in range(args.iters + 1):
        if step % args.eval_every == 0 or step == args.iters:
            tr = estimate_loss(model, train, args.batch_size, device)
            va = estimate_loss(model, val, args.batch_size, device)
            history.append((step, *tr, *va))
            print(f"iter {step:5d} | train texte {tr[0]:.3f} qa {tr[1]:.3f} | "
                  f"val texte {va[0]:.3f} qa {va[1]:.3f} | {time.time() - start:.0f}s", flush=True)
            torch.save({"config": asdict(cfg), "model": model.state_dict(), "iters": step,
                        "params": n_params, "seconds": time.time() - start}, OUT / "model.pt")
        if step == args.iters:
            break
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step)
        x, y = get_batch(train, cfg.block_size, args.batch_size, device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    with open(OUT / "loss.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["iter", "train_text", "train_qa", "val_text", "val_qa"])
        writer.writerows(history)
    columns = list(zip(*history))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, title, i, j in ((axes[0], "Texte Wikipédia", 1, 3), (axes[1], "Symptômes → maladie", 2, 4)):
        ax.plot(columns[0], columns[i], label="entraînement")
        ax.plot(columns[0], columns[j], label="validation")
        ax.set(title=title, xlabel="itération", ylabel="Cross-Entropy")
        ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "loss.png", dpi=130)


if __name__ == "__main__":
    main()
