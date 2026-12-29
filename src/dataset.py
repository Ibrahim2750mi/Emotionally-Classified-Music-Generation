import numpy as np
import torch


def load_data(path):
    file = np.load(path)
    X = torch.from_numpy(file["X"].astype(np.float32))
    y = torch.from_numpy(file["y"])
    split = file["split"]

    train_X = X[split == "train"]
    mean = train_X.mean().item()
    std = train_X.std().item()        

    data = {"mean": mean, "std": std}
    for name in ["train", "val", "test"]:
        rows = split == name
        clips = clips = (X[rows] - mean) / std 
        data[name] = {
            "X": clips.unsqueeze(1),
            "y": y[rows],
            "song_id": file["song_id"][rows],
        }
    return data


if __name__ == "__main__":
    data = load_data("notebooks/deam_mels.npz")
    print("mean", round(data["mean"], 1), "| std", round(data["std"], 1))
    for name in ["train", "val", "test"]:
        X = data[name]["X"]
        print(name, tuple(X.shape), "| mean", round(X.mean().item(), 2), "| std", round(X.std().item(), 2))