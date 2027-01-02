"""Week 2: train networks that predict valence and arousal from a mel-spectrogram.

Run from the project root:
    python src/train_classifier.py --model small_cnn
    python src/train_classifier.py --model resnet18 --seeds 0 1 2
    python src/train_classifier.py --model small_cnn --rare 1.0      # errors on rare songs count more
    python src/train_classifier.py --model small_cnn --ccc           # train on agreement instead of error

For every model and seed this saves, in models/:
    <model>_seed<seed>.pt      the version with the lowest validation error
    <model>_seed<seed>.json    its scores and the error after every epoch
With --rare or --ccc the name changes (small_cnn_rare1, small_cnn_ccc), so the normal versions are kept.
The test songs are never used here. See evaluate_classifier.py.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import gaussian_kde

import models
from spectrogram_pipeline import PROCESSED, ROOT

MODELS = ROOT / "models"
TARGETS = ["valence", "arousal"]
FLOOR_DB = -60          # quieter than this counts as silence
BATCH = 32
PATIENCE = 7            # stop after this many epochs without improvement
HEAD_EPOCHS = 3         # pretrained models: train only the new last layer first


def load_split(clips, split, device):
    """All spectrograms and labels of one split, in memory. Returns (x, y, song ids)."""
    rows = clips[clips["split"] == split]
    songs = rows["song_id"].unique()            # rows are in song order, clips 0-3 within each song
    x = np.concatenate([np.load(PROCESSED / f"melspecs/{i}.npy") for i in songs])
    assert len(x) == len(rows)
    y = torch.tensor(rows[TARGETS].to_numpy(), dtype=torch.float32, device=device)
    return torch.from_numpy(x).to(device), y, rows["song_id"].to_numpy()


def prepare(x, mean, std):
    """dB values -> numbers around 0, which networks learn from more easily. Adds the channel dimension."""
    return ((x.float().clamp(min=FLOOR_DB) - mean) / std).unsqueeze(1)


def hide_stripes(x):
    """Hide one random band of pitches and one stretch of time in every clip (SpecAugment).

    The model cannot rely on one exact detail of a song, so it memorises less.
    """
    n, _, mels, frames = x.shape
    for size, longest, shape in [(mels, 20, (1, 1, mels, 1)), (frames, 60, (1, 1, 1, frames))]:
        width = torch.randint(0, longest + 1, (n, 1, 1, 1), device=x.device)
        start = (torch.rand(n, 1, 1, 1, device=x.device) * (size - width)).long()
        position = torch.arange(size, device=x.device).view(shape)
        x = x.masked_fill((position >= start) & (position < start + width), 0.0)      # 0 = average loudness
    return x


def rarity_weights(y_train, y, strength):
    """How much the error on each clip counts. Rare valence-arousal combinations count more.

    A smooth map of the training songs says how common each spot is. weight = (1 / how common) ^ strength:
    strength 0 treats all songs the same. No clip counts more than 8 times the typical one.
    """
    common = gaussian_kde(y_train.cpu().numpy().T)
    def weight(labels):
        return torch.tensor(common(labels.cpu().numpy().T) ** -strength, dtype=torch.float32, device=labels.device)
    typical = weight(y_train).median()
    top = 8 * typical
    average = weight(y_train).clamp(max=top).mean()
    return weight(y).clamp(max=top) / average          # training clips count 1 on average


def weighted_mse(prediction, truth, weight):
    return (weight * ((prediction - truth) ** 2).mean(dim=1)).mean()


def ccc_loss(prediction, truth):
    """1 - CCC, averaged over valence and arousal. 0 = perfect agreement.

    CCC drops when predictions are squeezed towards the middle, which plain squared error tolerates.
    """
    p, t = prediction.mean(dim=0), truth.mean(dim=0)
    together = ((prediction - p) * (truth - t)).mean(dim=0)
    spread = prediction.var(dim=0, unbiased=False) + truth.var(dim=0, unbiased=False)
    return (1 - 2 * together / (spread + (p - t) ** 2 + 1e-8)).mean()


@torch.no_grad()
def predict(model, x, mean, std):
    model.eval()
    with torch.autocast(x.device.type, enabled=x.is_cuda):
        return torch.cat([model(prepare(part, mean, std)).float() for part in x.split(128)])


def scores(prediction, truth):
    """RMSE: typical size of the error. R2: 1 = perfect, 0 = no better than always guessing the average."""
    prediction, truth = np.asarray(prediction), np.asarray(truth)
    result = {}
    for i, name in enumerate(TARGETS):
        error = prediction[:, i] - truth[:, i]
        result[name] = {"rmse": float(np.sqrt((error ** 2).mean())),
                        "r2": float(1 - (error ** 2).sum() / ((truth[:, i] - truth[:, i].mean()) ** 2).sum())}
    return result


def train(name, seed, data, device, max_epochs, rare=0.0, ccc=False):
    torch.manual_seed(seed)
    (x_train, y_train, _), (x_val, y_val, _) = data["train"], data["val"]
    mean, std = data["mean"], data["std"]
    w_train, w_val = rarity_weights(y_train, y_train, rare), rarity_weights(y_train, y_val, rare)
    def error(prediction, truth, weight):
        return ccc_loss(prediction, truth) if ccc else weighted_mse(prediction, truth, weight)

    model = models.build(name).to(device)
    pretrained = name != "small_cnn"

    # The new last layer learns fast. Pretrained layers get small steps, so they keep what they know.
    optimiser = torch.optim.AdamW([
        {"params": model.head.parameters(), "lr": 1e-3},
        {"params": model.body.parameters(), "lr": 1e-4 if pretrained else 1e-3},
    ], weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, factor=0.3, patience=2)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    best, best_state, history, started = float("inf"), None, [], time.time()
    for epoch in range(1, max_epochs + 1):
        frozen = pretrained and epoch <= HEAD_EPOCHS
        for p in model.body.parameters():
            p.requires_grad = not frozen
        model.train()
        if frozen:
            model.body.eval()

        total = 0.0
        for batch in torch.randperm(len(x_train), device=device).split(BATCH):
            inputs = hide_stripes(prepare(x_train[batch], mean, std))
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                output = model(inputs)
            loss = error(output.float(), y_train[batch], w_train[batch])
            optimiser.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            total += loss.item() * len(batch)

        val_error = error(predict(model, x_val, mean, std), y_val, w_val).item()
        if not frozen:
            schedule.step(val_error)
        history.append({"epoch": epoch, "train": total / len(x_train), "val": val_error})
        improved = val_error < best
        if improved:
            best, best_epoch = val_error, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"  epoch {epoch:>2}  train {history[-1]['train']:.4f}  val {val_error:.4f}{'  *' if improved else ''}",
              flush=True)
        if epoch - best_epoch >= PATIENCE:
            break

    model.load_state_dict(best_state)
    label = f"{name}_rare{rare:g}" if rare else f"{name}_ccc" if ccc else name
    final = predict(model, x_val, mean, std)
    result = {"model": label, "seed": seed, "rare": rare, "best_epoch": best_epoch,
              "val_mse": torch.nn.functional.mse_loss(final, y_val).item(),     # plain error, comparable between all
              "val": scores(final.cpu(), y_val.cpu()),
              "seconds": round(time.time() - started), "history": history}
    MODELS.mkdir(exist_ok=True)
    torch.save({"model": name, "state": best_state, "mean": mean, "std": std}, MODELS / f"{label}_seed{seed}.pt")
    (MODELS / f"{label}_seed{seed}.json").write_text(json.dumps(result, indent=1))
    return result


def load_data(device, splits=("train", "val")):
    clips = pd.read_csv(PROCESSED / "clips.csv")
    data = {s: load_split(clips, s, device) for s in splits}
    if "train" in data:         # mean and std come from the training songs only
        values = data["train"][0][::7].float().clamp(min=FLOOR_DB)
        data["mean"], data["std"] = values.mean().item(), values.std().item()
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=models.NAMES, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0], help="different random starts")
    parser.add_argument("--rare", type=float, default=0.0, help="0 = all songs equal, 1 = rare songs count much more")
    parser.add_argument("--ccc", action="store_true", help="train on CCC (agreement) instead of squared error")
    parser.add_argument("--max-epochs", type=int, default=50)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    data = load_data(device)
    print(f"{args.model} on {device}, {len(data['train'][0])} training clips")
    for seed in args.seeds:
        print(f"seed {seed}")
        r = train(args.model, seed, data, device, args.max_epochs, args.rare, args.ccc)
        print(f"  best epoch {r['best_epoch']}, val MSE {r['val_mse']:.4f}, "
              f"R2 valence {r['val']['valence']['r2']:.2f}, arousal {r['val']['arousal']['r2']:.2f}, {r['seconds']} s",
              flush=True)
