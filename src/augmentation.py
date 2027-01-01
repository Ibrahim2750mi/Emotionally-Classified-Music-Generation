import torch

from torch.utils.data import Dataset


class SpectrogramAugmentation:

    def __init__(
        self,
        std,
        gain_db=4.0,
        gain_probability=0.5,
        time_mask_width=20,
        time_mask_probability=0.3,
        frequency_mask_width=6,
        frequency_mask_probability=0.3
    ):

        self.std = float(std)

        self.gain_db = gain_db
        self.gain_probability = gain_probability

        self.time_mask_width = time_mask_width
        self.time_mask_probability = time_mask_probability

        self.frequency_mask_width = frequency_mask_width
        self.frequency_mask_probability = frequency_mask_probability

    def random_gain(self, x):

        gain = (
            2 * torch.rand(1).item() - 1
        ) * self.gain_db

        return x + gain / self.std

    def time_mask(self, x):

        total_frames = x.shape[-1]

        max_width = min(
            self.time_mask_width,
            total_frames
        )

        if max_width == 0:
            return x

        width = torch.randint(
            1, max_width + 1, (1,)
        ).item()

        start = torch.randint(
            0, total_frames - width + 1, (1,)
        ).item()

        x[..., start:start + width] = 0.0

        return x

    def frequency_mask(self, x):

        total_bands = x.shape[-2]

        max_width = min(
            self.frequency_mask_width,
            total_bands
        )

        if max_width == 0:
            return x

        width = torch.randint(
            1, max_width + 1, (1,)
        ).item()

        start = torch.randint(
            0, total_bands - width + 1, (1,)
        ).item()

        x[..., start:start + width, :] = 0.0

        return x

    def __call__(self, x):

        x = x.clone()

        if torch.rand(1).item() < self.gain_probability:
            x = self.random_gain(x)

        if torch.rand(1).item() < self.time_mask_probability:
            x = self.time_mask(x)

        if torch.rand(1).item() < self.frequency_mask_probability:
            x = self.frequency_mask(x)

        return x


class AugmentedDataset(Dataset):

    def __init__(self, dataset, transform):

        self.dataset = dataset
        self.transform = transform

        self.data = dataset.data

    def __len__(self):

        return len(self.dataset)

    def __getitem__(self, index):

        x, y = self.dataset[index]

        x = self.transform(x)

        return x, y