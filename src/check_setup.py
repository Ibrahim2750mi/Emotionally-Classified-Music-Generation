"""Quick check that every Week 1 library is installed and working.

Run from the project root:
    python src/check_setup.py
"""
import sys

import librosa
import matplotlib
import numpy as np
import pandas as pd
import soundfile as sf

from spectrogram_pipeline import SAMPLE_RATE, mel_spectrogram_db

print(f"Python     : {sys.version.split()[0]}")
for module in (np, pd, matplotlib, librosa, sf):
    print(f"{module.__name__:<11}: {module.__version__}")
print(f"MP3 support: {'MP3' in sf.available_formats()}")

# Tiny end-to-end check: 10 s of a pure 440 Hz tone (the note A) -> spectrogram.
time = np.arange(SAMPLE_RATE * 10) / SAMPLE_RATE
spectrogram = mel_spectrogram_db(np.sin(2 * np.pi * 440 * time).astype(np.float32))
loudest_band = spectrogram.mean(axis=1).argmax()
centre = librosa.mel_frequencies(n_mels=130, fmax=SAMPLE_RATE / 2)[loudest_band + 1]
print(f"\n440 Hz tone -> spectrogram {spectrogram.shape}, loudest band is around {centre:.0f} Hz")
print("Everything works.")
