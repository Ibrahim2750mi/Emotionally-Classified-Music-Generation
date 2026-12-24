"""End-to-end smoke tests for UI-agnostic pipeline facade."""

from __future__ import annotations

import io
from pathlib import Path
import unittest
import numpy as np
import soundfile as sf

from src.api.pipeline import inspect_uploaded_audio, run_walking_skeleton_roundtrip


def _wav_bytes(samples: np.ndarray, sr: int = 22050) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, samples.astype(np.float32), sr, format="WAV")
    return buf.getvalue()


class PipelineSmokeTests(unittest.TestCase):
    """Verify walking skeleton MIDI round-trip and uploaded WAV/MP3 inspection."""

    def test_walking_skeleton_midi_roundtrip(self) -> None:
        res = run_walking_skeleton_roundtrip(bpm=132.0)
        self.assertGreater(res["token_count"], 20)
        self.assertGreater(res["duration_sec"], 2.0)
        self.assertTrue(res["midi_bytes"].startswith(b"MThd"))

    def test_inspect_uploaded_wav_normal_and_silent(self) -> None:
        sr = 22050
        t = np.linspace(0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
        tone = 0.2 * np.sin(2.0 * np.pi * 440.0 * t)
        info = inspect_uploaded_audio(_wav_bytes(tone, sr=sr), suffix=".wav")
        self.assertFalse(info["is_silent"])
        self.assertEqual(info["mel_shape"], (128, 431))

        silent = np.full(2 * sr, 1e-6, dtype=np.float32)
        silent_info = inspect_uploaded_audio(_wav_bytes(silent, sr=sr), suffix=".wav")
        self.assertTrue(silent_info["is_silent"])
        self.assertEqual(silent_info["mel_shape"], (128, 431))

    def test_inspect_real_deam_mp3_if_present(self) -> None:
        mp3s = list(Path("data/raw/deam").rglob("*.mp3"))
        if not mp3s:
            self.skipTest("DEAM raw MP3s not present locally.")
        info = inspect_uploaded_audio(mp3s[0].read_bytes(), suffix=".mp3")
        self.assertFalse(info["is_silent"])
        self.assertEqual(info["sample_rate"], 22050)
        self.assertEqual(info["mel_shape"], (128, 431))


if __name__ == "__main__":
    unittest.main()
