"""Unit tests for DSP silence guard, Log-Mel shape, and DEAM split leakage."""

from __future__ import annotations

import unittest
from pathlib import Path
import numpy as np
import pandas as pd

from src.dsp.audio_io import compute_rms, normalize_rms
from src.dsp.spectrograms import compute_channel_stats, extract_log_mel, standardize_mel


class DSPAndLeakageTests(unittest.TestCase):
    """Verify silence floor protection, Mel dimensions, and zero track leakage."""

    def test_rms_silence_guard_prevents_noise_amplification(self) -> None:
        quiet_noise = np.full(22050, 1e-6, dtype=np.float32)
        out, is_silent = normalize_rms(quiet_noise, target_rms=0.1, rms_floor=1e-4)
        self.assertTrue(is_silent)
        self.assertTrue(np.allclose(out, quiet_noise))

        audible = np.sin(np.linspace(0, 40 * np.pi, 22050, dtype=np.float32)) * 0.02
        out2, is_silent2 = normalize_rms(audible, target_rms=0.1, rms_floor=1e-4)
        self.assertFalse(is_silent2)
        self.assertAlmostEqual(compute_rms(out2), 0.1, places=2)

    def test_log_mel_shape_and_standardization(self) -> None:
        wav = np.random.default_rng(42).normal(0.0, 0.05, size=220500).astype(np.float32)
        mel = extract_log_mel(wav, sr=22050, expected_frames=431)
        self.assertEqual(mel.shape, (128, 431))
        self.assertEqual(mel.dtype, np.float32)

        batch = np.stack([mel, mel * 0.9], axis=0)
        mean, std = compute_channel_stats(batch)
        normed = standardize_mel(mel, mean, std)
        self.assertEqual(normed.shape, (128, 431))
        self.assertTrue(np.isfinite(normed).all())

    def test_deam_manifest_has_zero_track_leakage_if_built(self) -> None:
        manifest_path = Path("data/processed/deam/manifest.csv")
        if not manifest_path.exists():
            self.skipTest("DEAM processed manifest not built yet.")
        df = pd.read_csv(manifest_path)
        self.assertFalse(df.isna().any().any())
        train_ids = set(df.loc[df["split"] == "train", "song_id"])
        val_ids = set(df.loc[df["split"] == "val", "song_id"])
        test_ids = set(df.loc[df["split"] == "test", "song_id"])
        self.assertEqual(len(train_ids & val_ids), 0)
        self.assertEqual(len(train_ids & test_ids), 0)
        self.assertEqual(len(val_ids & test_ids), 0)
        for col in ("dynamic_arousal", "dynamic_valence", "static_arousal", "static_valence"):
            self.assertTrue((df[col] >= -1.0).all() and (df[col] <= 1.0).all())


if __name__ == "__main__":
    unittest.main()
