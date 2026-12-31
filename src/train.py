import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from dataset import load_data
from model import EmotionCNN

EPOCHS = 30

def train_one_epoch(model, loader, optimizer, scheduler, loss_fn, device):
    model.train()
    total = 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()        # 1. clear the old gradients
        predictions = model(X)       # 2. guess
        loss = loss_fn(predictions, y)   # 3. measure the error
        loss.backward()              # 4. find how each weight affected the loss
        optimizer.step()             # 5. adjust the weights
        scheduler.step()             # 6. changing learning rate
        total += loss.item() * len(X)
    return total / len(loader.dataset)


def predict_all(model, X, device):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(batch.to(device)).cpu() for batch in X.split(64)])


def main():
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = load_data("notebooks/deam_mels.npz")
    train, val = data["train"], data["val"]
    loader = DataLoader(TensorDataset(train["X"], train["y"]), batch_size=32, shuffle=True)

    model = EmotionCNN().to(device)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=0.003, total_steps=EPOCHS * len(loader))

    Path("models").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    print("Training on", device)
    train_losses, val_losses = [], []
    for epoch in range(1, EPOCHS + 1):
        start = time.time()
        train_losses.append(train_one_epoch(model, loader, optimizer, scheduler, loss_fn, device))
        val_losses.append(loss_fn(predict_all(model, val["X"], device), val["y"]).item())

        saved = ""
        if val_losses[-1] == min(val_losses):
            torch.save({"model": model.state_dict(), "mean": data["mean"], "std": data["std"]}, "models/emotion_cnn.pt")
            saved = "saved"
        print(f"epoch {epoch}  train {train_losses[-1]:.4f}  val {val_losses[-1]:.4f}  {time.time() - start:.0f}s  {saved}")

    plt.plot(range(1, EPOCHS + 1), train_losses, label="training songs")
    plt.plot(range(1, EPOCHS + 1), val_losses, label="validation songs")
    plt.xlabel("epoch")
    plt.ylabel("mean squared error")
    plt.legend()
    plt.savefig("results/training_curve.png")


if __name__ == "__main__":
    main()