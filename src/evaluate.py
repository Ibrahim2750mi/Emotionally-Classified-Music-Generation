import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset import load_data
from model import EmotionCNN
from train import predict_all


def per_song(values, song_id):
    values = np.asarray(values)
    return np.array([values[song_id == i].mean(axis=0) for i in np.unique(song_id)])


def rmse(predicted, actual):
    return np.sqrt(((predicted - actual) ** 2).mean(axis=0))


def r2(predicted, actual):
    error = ((predicted - actual) ** 2).sum(axis=0)
    spread = ((actual - actual.mean(axis=0)) ** 2).sum(axis=0)
    return 1 - error / spread


def loudness_guess(train, test):
    train_loudness = per_song(train["X"].mean(dim=(1, 2, 3)), train["song_id"])
    test_loudness = per_song(test["X"].mean(dim=(1, 2, 3)), test["song_id"])
    train_y = per_song(train["y"], train["song_id"])
    guesses = []
    for k in range(2):   # 0 is valence, 1 is arousal
        line = np.polyfit(train_loudness, train_y[:, k], deg=1)
        guesses.append(np.polyval(line, test_loudness))
    return np.stack(guesses, axis=1)


def main():
    data = load_data("notebooks/deam_mels.npz")
    train, test = data["train"], data["test"]
    actual = per_song(test["y"], test["song_id"])

    # Method 1: always guess the training average
    average = np.tile(train["y"].numpy().mean(axis=0), (len(actual), 1))

    # Method 2: guess from loudness only
    loudness = loudness_guess(train, test)

    # Method 3: the trained CNN
    model = EmotionCNN()
    model.load_state_dict(torch.load("models/emotion_cnn.pt", map_location="cpu")["model"])
    cnn = per_song(predict_all(model, test["X"], "cpu"), test["song_id"])

    print(len(actual), "test songs")
    print("| Method | Valence RMSE | Arousal RMSE | Valence R2 | Arousal R2 |")
    print("| --- | --- | --- | --- | --- |")
    for name, predicted in [("Always the average", average), ("Loudness only", loudness), ("CNN", cnn)]:
        numbers = [*rmse(predicted, actual), *r2(predicted, actual)]
        print(f"| {name} | " + " | ".join(f"{n:.2f}" for n in numbers) + " |")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    for k, name in enumerate(["Valence", "Arousal"]):
        axes[k].scatter(actual[:, k], cnn[:, k], s=12, alpha=0.6)
        axes[k].plot([-1, 1], [-1, 1], color="grey")
        axes[k].set(title=name, xlabel="listeners' rating", ylabel="CNN's guess", xlim=(-1, 1), ylim=(-1, 1))
    fig.savefig("results/predictions.png")


if __name__ == "__main__":
    main()