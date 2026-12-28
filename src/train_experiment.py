import argparse
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import (
    PRIVATE_ROOT,
    RANDOM_SEED,
    BATCH_SIZE,
    NUM_WORKERS,
    LEARNING_RATE,
    EARLY_STOPPING_PATIENCE,
    LR_FACTOR,
    LR_PATIENCE
)

from src.dataset import get_dataloaders

from src.models.cnn import MusicEmotionCNN
from src.models.cnn_bilstm import MusicEmotionCRNN

from src.augmentation import (
    SpectrogramAugmentation,
    AugmentedDataset
)

from src.sampling import create_weighted_sampler

from src.train import validate, save_checkpoint


def set_seed():

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)


def prepare_loaders(augment, balanced):

    train_loader, val_loader, _ = get_dataloaders()

    dataset = train_loader.dataset

    if augment:

        transform = SpectrogramAugmentation(
            std=dataset.std
        )

        dataset = AugmentedDataset(
            dataset,
            transform
        )

    sampler = None

    if balanced:

        sampler = create_weighted_sampler(
            dataset.data
        )

    generator = torch.Generator()
    generator.manual_seed(RANDOM_SEED)

    train_loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=not balanced,
        sampler=sampler,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        generator=generator
    )

    return train_loader, val_loader


def train_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    use_lstm
):

    model.train()

    total_loss = 0.0

    for x, y in tqdm(
        loader,
        desc="Training",
        leave=False
    ):

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        predictions = model(x)

        loss = criterion(predictions, y)

        if not torch.isfinite(loss):
            raise ValueError("Non-finite training loss")

        loss.backward()

        if use_lstm:

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

        optimizer.step()

        total_loss += loss.item() * x.size(0)

    return total_loss / len(loader.dataset)


def main(args):

    set_seed()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Experiment name
    experiment = args.model

    if args.augment:
        experiment += "_aug"

    if args.balanced:
        experiment += "_balanced"

    print("Experiment:", experiment)
    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # Private output paths
    checkpoint_dir = (
        PRIVATE_ROOT / "checkpoints" / "experiments" / experiment
    )

    results_dir = (
        PRIVATE_ROOT / "results" / "experiments" / experiment
    )

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    best_path = checkpoint_dir / "best_model.pth"
    history_path = results_dir / "history.csv"

    # DataLoaders
    train_loader, val_loader = prepare_loaders(
        args.augment,
        args.balanced
    )

    # Architecture selection
    if args.model == "bilstm":

        model = MusicEmotionCRNN()

    else:

        model = MusicEmotionCNN()

    model = model.to(device)

    parameters = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print(f"Trainable parameters: {parameters:,}")
    print("Augmentation:", args.augment)
    print("Balanced sampling:", args.balanced)

    # Loss function
    criterion = nn.MSELoss()

    # Same optimizer as CNN V1
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=LR_FACTOR,
        patience=LR_PATIENCE
    )

    best_loss = float("inf")
    best_epoch = 0
    patience_counter = 0

    history = []

    for epoch in range(1, args.epochs + 1):

        start_time = time.time()

        print(f"\nEpoch {epoch}/{args.epochs}")

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        current_lr = optimizer.param_groups[0]["lr"]

        train_loss = train_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            use_lstm=args.model == "bilstm"
        )

        val_loss = validate(
            model,
            val_loader,
            criterion,
            device
        )

        if not np.isfinite(val_loss):
            raise ValueError("Non-finite validation loss")

        scheduler.step(val_loss)

        elapsed = time.time() - start_time

        print(f"Train Loss: {train_loss:.6f}")
        print(f"Validation Loss: {val_loss:.6f}")
        print(f"Learning Rate: {current_lr:.7f}")
        print(f"Epoch Time: {elapsed:.2f} seconds")

        if device.type == "cuda":

            memory = torch.cuda.max_memory_allocated() / 1024**2

            print(f"Peak GPU Memory: {memory:.2f} MiB")

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "learning_rate": current_lr,
            "time_seconds": elapsed
        })

        pd.DataFrame(history).to_csv(
            history_path,
            index=False
        )

        # Save best checkpoint
        if val_loss < best_loss:

            best_loss = val_loss
            best_epoch = epoch
            patience_counter = 0

            save_checkpoint(
                model.state_dict(),
                best_path
            )

            print("Best model saved")

        else:

            patience_counter += 1

            print(
                f"Early stopping counter: "
                f"{patience_counter}/{EARLY_STOPPING_PATIENCE}"
            )

        if patience_counter >= EARLY_STOPPING_PATIENCE:

            print("Early stopping triggered")
            break

    print("\nTraining completed")
    print("Experiment:", experiment)
    print("Best epoch:", best_epoch)
    print(f"Best validation loss: {best_loss:.6f}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["cnn", "bilstm"],
        required=True
    )

    parser.add_argument(
        "--augment",
        action="store_true"
    )

    parser.add_argument(
        "--balanced",
        action="store_true"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=30
    )

    args = parser.parse_args()

    main(args)