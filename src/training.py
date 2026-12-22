"""Generic resumable early-stopping trainer shared by tabular and symbolic models.

Every epoch writes an atomic checkpoint holding model, optimiser, scheduler,
best state, history and RNG state. Restarting with the same checkpoint path
continues from the last finished epoch; Ctrl+C leaves the last checkpoint
intact. Batch order depends only on (seed, epoch) so a resumed run reproduces
the uninterrupted one.
"""
from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch import nn


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def epoch_order(n, seed, epoch):
    g = torch.Generator().manual_seed(int(seed) * 1000 + int(epoch))
    return torch.randperm(n, generator=g)


def soft_cross_entropy(logits, target, sample_weight=None):
    """Weighted cross-entropy against probability targets (one-hot = ordinary CE).

    Normalised by the sum of sample weights, matching torch's weighted CE.
    """
    loss = -(target * torch.log_softmax(logits, dim=1)).sum(1)
    if sample_weight is None:
        return loss.mean()
    return (loss * sample_weight).sum() / sample_weight.sum()


def class_weights(y, k=4):
    """Square-root inverse-frequency weights (the Module 2.1/2.2 B0 policy)."""
    counts = np.bincount(np.asarray(y, int), minlength=k).astype(float)
    if (counts == 0).any():
        raise ValueError("A class is missing from the training data")
    return np.sqrt(len(y) / (k * counts))


def _save(path, state):
    from src.common import atomic_replace
    tmp = Path(str(path) + ".tmp")
    torch.save(state, tmp)
    atomic_replace(tmp, path)


def fit(model: nn.Module, *, train_epoch: Callable, validate: Callable, max_epochs: int, patience: int,
        lr: float, weight_decay: float, checkpoint: Path | None, log, seed: int,
        scheduler: str = "plateau", warmup_epochs: int = 0, label="", print_every: int = 1):
    """Train with early stopping on a validation score (higher is better).

    ``train_epoch(model, optimiser, epoch) -> dict`` must include ``loss``.
    ``validate(model) -> dict`` must include ``score`` (and optionally ``loss``).
    Ties in ``score`` are broken by lower validation loss.
    """
    set_seed(seed)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if scheduler == "cosine":
        def factor(epoch):
            if epoch < warmup_epochs:
                return (epoch + 1) / max(1, warmup_epochs)
            progress = (epoch - warmup_epochs) / max(1, max_epochs - warmup_epochs)
            return 0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * min(1.0, progress)))
        sched = torch.optim.lr_scheduler.LambdaLR(optimiser, factor)
    else:
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, mode="max", factor=0.5, patience=3)
    start_epoch, history = 1, []
    best = dict(key=(-np.inf, -np.inf), epoch=0, state=None)
    if checkpoint is not None and Path(checkpoint).is_file():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        optimiser.load_state_dict(saved["optimiser"])
        sched.load_state_dict(saved["scheduler"])
        history, best, start_epoch = saved["history"], saved["best"], saved["epoch"] + 1
        torch.set_rng_state(saved["torch_rng"])
        log(f"{label} resuming at epoch {start_epoch} (best epoch {best['epoch']})")
        if saved.get("finished"):
            model.load_state_dict(best["state"])
            return model, history, best
    t0 = time.perf_counter()
    epoch = start_epoch - 1
    for epoch in range(start_epoch, max_epochs + 1):
        model.train()
        train = train_epoch(model, optimiser, epoch)
        model.eval()
        with torch.no_grad():
            val = validate(model)
        key = (val["score"], -val.get("loss", 0.0))
        improved = key > tuple(best["key"])
        if improved:
            best = dict(key=key, epoch=epoch, state=copy.deepcopy(model.state_dict()))
        if scheduler == "cosine":
            sched.step()
        else:
            sched.step(val["score"])
        record = dict(epoch=epoch, lr=optimiser.param_groups[0]["lr"], seconds=round(time.perf_counter() - t0, 2),
                      **{f"train_{k}": float(v) for k, v in train.items()},
                      **{f"val_{k}": float(v) for k, v in val.items()})
        history.append(record)
        stop = epoch - best["epoch"] >= patience
        if epoch % print_every == 0 or improved or stop or epoch == max_epochs:
            log(f"{label} [Epoch {epoch}/{max_epochs}] Loss={train['loss']:.4f} "
                f"Val_score={val['score']:.4f}" + (f" Val_loss={val['loss']:.4f}" if "loss" in val else "")
                + (" *" if improved else ""))
        if checkpoint is not None:
            _save(checkpoint, dict(model=model.state_dict(), optimiser=optimiser.state_dict(),
                                   scheduler=sched.state_dict(), history=history, best=best, epoch=epoch,
                                   torch_rng=torch.get_rng_state(), finished=stop or epoch == max_epochs))
        if stop:
            break
    model.load_state_dict(best["state"])
    return model, history, best
