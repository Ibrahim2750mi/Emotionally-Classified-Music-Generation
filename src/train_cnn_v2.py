import time
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.config import (
    PRIVATE_ROOT,
    RANDOM_SEED,
    EPOCHS,
    LEARNING_RATE,
    EARLY_STOPPING_PATIENCE,
    LR_FACTOR,
    LR_PATIENCE
)

from src.dataset import get_dataloaders
from src.models.cnn_v2 import MusicEmotionCNNV2

from src.train import (
    train_one_epoch,
    validate,
    save_checkpoint
)


# Private output directories
CHECKPOINT_DIR = PRIVATE_ROOT / "checkpoints" / "custom_cnn_v2"
RESULTS_DIR = PRIVATE_ROOT / "results" / "custom_cnn_v2"

BEST_MODEL_PATH = CHECKPOINT_DIR / "best_model.pth"
LATEST_MODEL_PATH = CHECKPOINT_DIR / "latest_checkpoint.pth"

HISTORY_PATH = RESULTS_DIR / "history.csv"


def main():

    # Reproducibility
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # DataLoaders
    train_loader, val_loader, _ = get_dataloaders()

    # Model
    model = MusicEmotionCNNV2().to(device)

    parameters = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print(f"Trainable parameters: {parameters:,}")

    # Loss function
    criterion = nn.MSELoss()

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    # Learning rate scheduler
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

    # Training loop
    for epoch in range(1, EPOCHS + 1):

        start_time = time.time()

        print(f"\nEpoch {epoch}/{EPOCHS}")

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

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

        epoch_time = time.time() - start_time

        print(f"Train Loss: {train_loss:.6f}")
        print(f"Validation Loss: {val_loss:.6f}")
        print(f"Learning Rate: {current_lr:.7f}")
        print(f"Epoch Time: {epoch_time:.2f} seconds")

        if device.type == "cuda":

            memory = torch.cuda.max_memory_allocated() / 1024**2

            print(f"Peak GPU Memory: {memory:.2f} MiB")

        # Save training history
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "learning_rate": current_lr,
            "time_seconds": epoch_time
        })

        pd.DataFrame(history).to_csv(
            HISTORY_PATH,
            index=False
        )

        # Save best model
        if val_loss < best_loss:

            best_loss = val_loss
            best_epoch = epoch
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

        # Save latest checkpoint
        save_checkpoint(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_loss": best_loss,
                "best_epoch": best_epoch,
                "patience_counter": patience_counter
            },
            LATEST_MODEL_PATH
        )

        # Early stopping
        if patience_counter >= EARLY_STOPPING_PATIENCE:

            print("Early stopping triggered")
            break

    print("\nTraining completed")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation loss: {best_loss:.6f}")


if __name__ == "__main__":
    main()