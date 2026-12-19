"""PyTorch Dataset for cached DEAM Log-Mel spectrograms with optional SpecAugment."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class DEAMMelDataset(Dataset):
    """Loads precomputed DEAM Log-Mel spectrograms standardized by train stats."""

    def __init__(
        self,
        processed_dir: str | Path,
        models_dir: str | Path,
        split: str,
        variant: str = "rms",
        target_mode: str = "dynamic",
        spec_augment: bool = False,
        freq_mask_max: int = 16,
        time_mask_max: int = 32,
    ) -> None:
        if variant not in {"abs", "rms"}:
            raise ValueError("variant must be 'abs' or 'rms'")
        if target_mode not in {"dynamic", "static"}:
            raise ValueError("target_mode must be 'dynamic' or 'static'")

        pdir = Path(processed_dir)
        mdir = Path(models_dir)
        manifest = pd.read_csv(pdir / "manifest.csv")
        sub = manifest[manifest["split"] == split].sort_values("split_idx").reset_index(drop=True)

        self.specs = np.load(pdir / f"specs_{variant}_{split}.npy", mmap_mode="r")
        stats = np.load(mdir / f"mel_stats_{variant}.npz")
        self.mean = stats["mean"].astype(np.float32)
        self.std = stats["std"].astype(np.float32)

        a_col = f"{target_mode}_arousal"
        v_col = f"{target_mode}_valence"
        self.targets = sub[[a_col, v_col]].to_numpy(dtype=np.float32)
        self.song_ids = sub["song_id"].to_numpy(dtype=np.int64)
        self.subsets = sub["subset"].to_numpy()
        self.spec_augment = spec_augment and (split == "train")
        self.freq_mask_max = freq_mask_max
        self.time_mask_max = time_mask_max

    def __len__(self) -> int:
        return len(self.targets)

    def _apply_spec_augment(self, x: np.ndarray) -> np.ndarray:
        """Apply light frequency and time masking on a (M, T) spectrogram."""
        out = x.copy()
        n_mels, n_frames = out.shape
        f_w = int(np.random.randint(0, self.freq_mask_max + 1))
        if f_w > 0:
            f0 = int(np.random.randint(0, max(1, n_mels - f_w + 1)))
            out[f0 : f0 + f_w, :] = 0.0
        t_w = int(np.random.randint(0, self.time_mask_max + 1))
        if t_w > 0:
            t0 = int(np.random.randint(0, max(1, n_frames - t_w + 1)))
            out[:, t0 : t0 + t_w] = 0.0
        return out

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        spec = np.array(self.specs[idx], dtype=np.float32)
        spec = (spec - self.mean) / (self.std + 1e-6)
        if self.spec_augment:
            spec = self._apply_spec_augment(spec)
        x_tensor = torch.from_numpy(spec).unsqueeze(0)  # (1, 128, 431)
        y_tensor = torch.from_numpy(self.targets[idx])  # (2,)
        return x_tensor, y_tensor
