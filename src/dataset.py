import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from .config import (
    LABELS_PATH,
    SPECTROGRAM_PATH,
    STATS_PATH,
    BATCH_SIZE,
    NUM_WORKERS,
    RANDOM_SEED
)

def compute_normalization_stats():

    df = pd.read_csv(LABELS_PATH)

    train_df = df[df["split"] == "train"]

    total_sum = 0.0
    total_squared_sum = 0.0
    total_elements = 0

    for filename in tqdm(
        train_df["filename"],
        desc="Computing normalization statistics"
    ):

        spectrogram = np.load(
            SPECTROGRAM_PATH / filename,
            allow_pickle=False
        ).astype(np.float64)

        if not np.isfinite(spectrogram).all():
            raise ValueError(f"Invalid spectrogram: {filename}")

        total_sum += spectrogram.sum()

        total_squared_sum += np.square(spectrogram).sum()

        total_elements += spectrogram.size

    if total_elements == 0:
        raise ValueError("Training dataset is empty")

    mean = total_sum / total_elements

    variance = (
        total_squared_sum / total_elements
        - mean ** 2
    )

    std = np.sqrt(max(variance, 0.0))

    if std == 0:
        raise ValueError("Standard deviation cannot be zero")

    np.savez(
        STATS_PATH,
        mean=mean,
        std=std
    )

    print("Training mean:", mean)
    print("Training standard deviation:", std)

    return mean, std

class MusicEmotionDataset(Dataset):

    def __init__(self, split, mean, std):

        df = pd.read_csv(LABELS_PATH)

        self.data = df[
            df["split"] == split
        ].reset_index(drop=True)

        if self.data.empty:
            raise ValueError(f"No samples found for split: {split}")

        self.mean = float(mean)
        self.std = float(std)

    def __len__(self):

        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        spectrogram = np.load(
            SPECTROGRAM_PATH / row["filename"],
            allow_pickle=False
        )

        spectrogram = (
            spectrogram - self.mean
        ) / self.std

        features = torch.from_numpy(
            spectrogram
        ).float()

        features = features.unsqueeze(0)

        labels = torch.tensor(
            [row["arousal"], row["valence"]],
            dtype=torch.float32
        )

        return features, labels

def get_dataloaders():

    if not STATS_PATH.exists():
        raise FileNotFoundError(
            "Run python -m src.dataset to compute normalization statistics."
        )

    with np.load(STATS_PATH) as stats:

        mean = float(stats["mean"])
        std = float(stats["std"])

    train_dataset = MusicEmotionDataset(
        "train", mean, std
    )

    val_dataset = MusicEmotionDataset(
        "validation", mean, std
    )

    test_dataset = MusicEmotionDataset(
        "test", mean, std
    )

    generator = torch.Generator()
    generator.manual_seed(RANDOM_SEED)

    loader_options = {
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "pin_memory": torch.cuda.is_available()
    }

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=generator,
        **loader_options
    )

    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        **loader_options
    )

    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        **loader_options
    )

    return train_loader, val_loader, test_loader

if __name__ == "__main__":

    compute_normalization_stats()

    train_loader, val_loader, test_loader = get_dataloaders()

    print("\nDataset sizes:")

    print("Training:", len(train_loader.dataset))
    print("Validation:", len(val_loader.dataset))
    print("Testing:", len(test_loader.dataset))

    print("\nNumber of batches:")

    print("Training:", len(train_loader))
    print("Validation:", len(val_loader))
    print("Testing:", len(test_loader))

    X, y = next(iter(train_loader))

    print("\nFirst batch:")

    print("Feature shape:", X.shape)
    print("Label shape:", y.shape)

    print("Feature dtype:", X.dtype)
    print("Label dtype:", y.dtype)

    print("\nFirst sample labels:", y[0])

    print("Batch mean:", X.mean().item())
    print("Batch std:", X.std().item())