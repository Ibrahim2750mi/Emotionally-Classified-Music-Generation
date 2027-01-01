"""Train the emotion classifier.

Usage: python train.py --data processed --out emotion_cnn.pt
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from model import EmotionCNN

NAMES = ["valence", "arousal"]


def predict_all(model, x, mean, std, device, batch=64):
    model.eval()
    with torch.no_grad():
        return torch.cat([
            model((x[i:i + batch].to(device).float() - mean) / std).cpu()
            for i in range(0, len(x), batch)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    specs = torch.from_numpy(np.load(args.data / "spectrograms.npy"))
    meta = pd.read_csv(args.data / "labels.csv")
    targets = torch.tensor(meta[NAMES].to_numpy(), dtype=torch.float32)
    idx = {s: torch.from_numpy(np.flatnonzero(meta.split == s))
           for s in ["train", "val", "test"]}
    x = {s: specs[i] for s, i in idx.items()}
    y = {s: targets[i] for s, i in idx.items()}

    # Normalisation statistics come from the training set only.
    sample = x["train"][::10].float()
    mean, std = sample.mean().item(), sample.std().item()

    model = EmotionCNN().to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    loss_fn = nn.MSELoss()
    best, waited = float("inf"), 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for batch in torch.randperm(len(x["train"])).split(32):
            inputs = (x["train"][batch].to(device).float() - mean) / std
            loss = loss_fn(model(inputs), y["train"][batch].to(device))
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += loss.item() * len(batch)

        val = loss_fn(predict_all(model, x["val"], mean, std, device), y["val"]).item()
        print(f"epoch {epoch:2d}  train {total / len(x['train']):.4f}  val {val:.4f}",
              flush=True)
        if val < best:
            best, waited = val, 0
            torch.save({"model": model.state_dict(), "mean": mean, "std": std}, args.out)
        else:
            waited += 1
            if waited == 6:
                print("Stopping early: validation loss stopped improving.")
                break

    model.load_state_dict(torch.load(args.out, map_location=device)["model"])
    pred = predict_all(model, x["test"], mean, std, device)
    print("\nTest results (labels are in -1..1)")
    for i, name in enumerate(NAMES):
        truth = y["test"][:, i]
        mae = (pred[:, i] - truth).abs().mean().item()
        baseline = (y["train"][:, i].mean() - truth).abs().mean().item()
        r2 = 1 - ((pred[:, i] - truth) ** 2).sum() / ((truth - truth.mean()) ** 2).sum()
        print(f"{name}: MAE {mae:.3f} (predict-the-mean {baseline:.3f})  R2 {r2.item():.3f}")


if __name__ == "__main__":
    main()
