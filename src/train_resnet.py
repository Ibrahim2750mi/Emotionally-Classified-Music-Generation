import time

import pandas as pd
import torch
import torch.nn as nn

from .models.resnet import MusicEmotionResNet

from .dataset import get_dataloaders

from .train import (
    train_one_epoch,
    validate,
    save_checkpoint
)

from .config import PRIVATE_ROOT, RANDOM_SEED


CHECKPOINT_DIR = (
    PRIVATE_ROOT / "checkpoints" / "resnet18"
)

RESULTS_DIR = (
    PRIVATE_ROOT / "results" / "resnet18"
)

BEST_MODEL_PATH = CHECKPOINT_DIR / "best_model.pth"

HISTORY_PATH = RESULTS_DIR / "history.csv"


def train_resnet():

    torch.manual_seed(RANDOM_SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, _ = get_dataloaders()

    model = MusicEmotionResNet(
        pretrained=True
    ).to(device)

    criterion = nn.MSELoss()

    best_loss = float("inf")

    history = []

    global_epoch = 0

    stages = [
        ("Frozen", 5),
        ("Fine-tuning", 15)
    ]

    for stage, epochs in stages:

        print(f"\nStarting {stage} stage")

        if stage == "Frozen":

            model.freeze_backbone()

            optimizer = torch.optim.AdamW(
                model.regressor.parameters(),
                lr=0.001,
                weight_decay=0.0001
            )

        else:

            # Start from the best frozen checkpoint
            model.load_state_dict(
                torch.load(
                    BEST_MODEL_PATH,
                    map_location=device,
                    weights_only=True
                )
            )

            model.unfreeze_layer4()

            optimizer = torch.optim.AdamW(
                [
                    {
                        "params": model.backbone.layer4.parameters(),
                        "lr": 0.00001
                    },
                    {
                        "params": model.regressor.parameters(),
                        "lr": 0.0005
                    }
                ],
                weight_decay=0.0001
            )

        trainable_params = sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )

        print("Trainable parameters:", trainable_params)

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=2
        )

        patience_counter = 0

        for epoch in range(1, epochs + 1):

            global_epoch += 1

            start = time.time()

            print(f"\n{stage} — Epoch {epoch}/{epochs}")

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

            elapsed = time.time() - start

            print(f"Train Loss: {train_loss:.6f}")

            print(f"Validation Loss: {val_loss:.6f}")

            print(f"Epoch Time: {elapsed:.2f} seconds")

            if device.type == "cuda":

                memory = torch.cuda.max_memory_allocated()

                print(
                    f"Peak GPU Memory: "
                    f"{memory / 1024**2:.2f} MiB"
                )

            history.append({
                "epoch": global_epoch,
                "stage": stage,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "head_lr": optimizer.param_groups[-1]["lr"],
                "time_seconds": elapsed
            })

            scheduler.step(val_loss)

            if val_loss < best_loss:

                best_loss = val_loss

                patience_counter = 0

                save_checkpoint(
                    model.state_dict(),
                    BEST_MODEL_PATH
                )

                print("Best ResNet model saved")

            else:

                patience_counter += 1

                print(
                    f"Early stopping counter: "
                    f"{patience_counter}/5"
                )

            pd.DataFrame(history).to_csv(
                HISTORY_PATH,
                index=False
            )

            if patience_counter >= 5:

                print("Early stopping triggered")

                break

    print("\nTraining completed")

    print(f"Best validation loss: {best_loss:.6f}")


if __name__ == "__main__":

    train_resnet()