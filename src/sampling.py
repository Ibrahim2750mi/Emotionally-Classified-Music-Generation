import numpy as np
import pandas as pd
import torch

from torch.utils.data import WeightedRandomSampler

from src.config import RANDOM_SEED


def calculate_sample_weights(
    df,
    emotion_balance=True,
    recording_balance=True,
    max_relative_weight=3.0
):

    weights = np.ones(len(df), dtype=np.float64)

    if emotion_balance:

        bins = [-1.0, -0.6, -0.2, 0.2, 0.6, 1.0]

        arousal_bins = pd.cut(
            df["arousal"],
            bins=bins,
            labels=False,
            include_lowest=True
        )

        valence_bins = pd.cut(
            df["valence"],
            bins=bins,
            labels=False,
            include_lowest=True
        )

        if arousal_bins.isna().any() or valence_bins.isna().any():
            raise ValueError("Invalid emotion labels")

        emotion_groups = arousal_bins * 5 + valence_bins

        counts = emotion_groups.map(
            emotion_groups.value_counts()
        ).to_numpy(dtype=np.float64)

        emotion_weights = 1.0 / np.sqrt(counts)

        weights *= emotion_weights

    if recording_balance:

        recording_counts = df["song_id"].map(
            df["song_id"].value_counts()
        ).to_numpy(dtype=np.float64)

        recording_weights = 1.0 / np.sqrt(recording_counts)

        weights *= recording_weights

    # Normalize relative to the median sample
    weights = weights / np.median(weights)

    # Limit excessive oversampling
    weights = np.clip(
        weights,
        1.0 / max_relative_weight,
        max_relative_weight
    )

    if not np.isfinite(weights).all():
        raise ValueError("Invalid sampling weights")

    return weights


def create_weighted_sampler(
    df,
    emotion_balance=True,
    recording_balance=True
):

    weights = calculate_sample_weights(
        df,
        emotion_balance=emotion_balance,
        recording_balance=recording_balance
    )

    generator = torch.Generator()
    generator.manual_seed(RANDOM_SEED)

    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(
            weights,
            dtype=torch.double
        ),
        num_samples=len(df),
        replacement=True,
        generator=generator
    )

    return sampler