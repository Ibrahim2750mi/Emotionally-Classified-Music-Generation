import argparse
import time

import pandas as pd
import torch
import torch.nn as nn

from tqdm import tqdm

from .models.cnn import MusicEmotionCNN
from .dataset import get_dataloaders

from .config import (
    EPOCHS,
    LEARNING_RATE,
    EARLY_STOPPING_PATIENCE,
    LR_PATIENCE,
    LR_FACTOR,
    CHECKPOINT_DIR,
    RESULTS_DIR,
    BEST_MODEL_PATH,
    LATEST_MODEL_PATH,
    HISTORY_PATH,
    RANDOM_SEED
)

def train_one_epoch(model, loader, criterion, optimizer, device):

    model.train()

    total_loss = 0.0

    for X, y in tqdm(loader, desc="Training", leave=False):

        X = X.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        predictions = model(X)

        loss = criterion(predictions, y)

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * X.size(0)

    return total_loss / len(loader.dataset)

@torch.no_grad()
def validate(model, loader, criterion, device):

    model.eval()

    total_loss = 0.0

    for X, y in tqdm(loader, desc="Validation", leave=False):

        X = X.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        predictions = model(X)

        loss = criterion(predictions, y)

        total_loss += loss.item() * X.size(0)

    return total_loss / len(loader.dataset)

def save_checkpoint(state, path):

    temporary_path = path.with_suffix(".tmp")

    torch.save(state, temporary_path)

    temporary_path.replace(path)

def train(epochs=EPOCHS, resume=False):

    torch.manual_seed(RANDOM_SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, _ = get_dataloaders()

    model = MusicEmotionCNN().to(device)

    criterion = nn.MSELoss()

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

    best_val_loss = float("inf")

    patience_counter = 0

    start_epoch = 1

    history = []

    if resume:

        checkpoint = torch.load(
            LATEST_MODEL_PATH,
            map_location="cpu",
            weights_only=True
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        scheduler.load_state_dict(
            checkpoint["scheduler_state_dict"]
        )

        start_epoch = checkpoint["epoch"] + 1
        best_val_loss = checkpoint["best_val_loss"]
        patience_counter = checkpoint["patience_counter"]
        history = checkpoint["history"]

        train_loader.generator.set_state(
            checkpoint["loader_rng_state"]
        )

        torch.set_rng_state(checkpoint["torch_rng_state"])

        if device.type == "cuda" and checkpoint["cuda_rng_state"] is not None:
            torch.cuda.set_rng_state(checkpoint["cuda_rng_state"])

        print("Resuming from epoch:", start_epoch)

    for epoch in range(start_epoch, epochs + 1):

        start_time = time.time()

        print(f"\nEpoch {epoch}/{epochs}")

        current_lr = optimizer.param_groups[0]["lr"]

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        val_loss = validate(
            model,
            val_loader,
            criterion,
            device
        )

        scheduler.step(val_loss)

        elapsed = time.time() - start_time

        print(f"Train Loss: {train_loss:.6f}")
        print(f"Validation Loss: {val_loss:.6f}")
        print(f"Learning Rate: {current_lr:.7f}")
        print(f"Epoch Time: {elapsed:.2f} seconds")

        if device.type == "cuda":

            memory = torch.cuda.max_memory_allocated()

            print(
                f"Peak GPU Memory: {memory / 1024**2:.2f} MiB"
            )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "learning_rate": current_lr,
            "time_seconds": elapsed
        })

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            patience_counter = 0

            save_checkpoint(
                model.state_dict(),
                BEST_MODEL_PATH
            )

            print("Best model saved")

        else:

            patience_counter += 1

            print(
                f"Early stopping counter: "
                f"{patience_counter}/{EARLY_STOPPING_PATIENCE}"
            )

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_loss": best_val_loss,
            "patience_counter": patience_counter,
            "history": history,
            "loader_rng_state": train_loader.generator.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": (
                torch.cuda.get_rng_state()
                if device.type == "cuda"
                else None
            )
        }

        save_checkpoint(checkpoint, LATEST_MODEL_PATH)

        pd.DataFrame(history).to_csv(
            HISTORY_PATH,
            index=False
        )

        if patience_counter >= EARLY_STOPPING_PATIENCE:

            print("Early stopping triggered")
            break

    print("\nTraining completed")
    print(f"Best validation loss: {best_val_loss:.6f}")

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS
    )

    parser.add_argument(
        "--resume",
        action="store_true"
    )

    args = parser.parse_args()

    train(
        epochs=args.epochs,
        resume=args.resume
    )