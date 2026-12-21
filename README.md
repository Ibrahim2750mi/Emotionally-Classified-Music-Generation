# Emotionally Classified Music Generation

**By:** Gunakala Piyoosh Pranav (24114038) · GitHub: [Piyoosh693](https://github.com/Piyoosh693)

Choose a mood and get a new music clip of 5–15 seconds that sounds like it. Mood is described by two numbers: **valence** (negative to positive) and **arousal** (calm to energetic).

| Week | Goal | Status |
|---|---|---|
| 1 | Turn music into mel-spectrograms paired with emotion labels | Done |
| 2 | Train a CNN that scores valence and arousal | Next |
| 3 | Generate music for a chosen mood | |
| 4 | Demo app, sample clips and video | |

The full plan is in [PLAN.md](PLAN.md).

---

# Week 1: Audio Basics and Data Pipeline

```
1,802 songs → 4 clips of 10 s each → mel-spectrograms + valence and arousal
```

## How it works

1. **Labels:** DEAM gives each song a valence and an arousal score from 1 to 9. They are rescaled to -1 … +1, so 0 is neutral.
2. **Clips:** each song gives four 10-second clips, spread evenly and never overlapping.
3. **Audio:** every clip is converted to mono at 22,050 samples per second.
4. **Mel-spectrogram:** 128 mel bands × 431 time frames, in decibels. The reference is fixed, so loud songs stay louder than quiet ones.
5. **Split:** 80% train, 10% validation, 10% test, **by song** and with the same mix of moods in each.

## Files

| File | Purpose |
|---|---|
| `notebooks/week1_audio_basics.ipynb` | Sampling, FFT, STFT, mel scale and decibels, explained cell by cell |
| `notebooks/week1_dataset.ipynb` | Explores DEAM, compares calm and energetic songs, checks the saved data |
| `src/spectrogram_pipeline.py` | The full pipeline as a script |
| `src/download_data.py` | Downloads DEAM (about 1.4 GB) |
| `src/check_setup.py` | Checks that every library is installed |

## How to run

Tested with Python 3.11 on Windows.

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/Mac: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python src/check_setup.py
python src/download_data.py
python src/spectrogram_pipeline.py
```

Add `--limit 20` to the last command for a quick try. The full run takes 3–4 minutes on a laptop and needs 760 MB. Results are saved in `data/processed/`:

- `melspecs/<song_id>.npy`: the spectrograms of one song, shape `(4, 128, 431)`
- `clips.csv`: one row per clip with its file, position, labels, mood and split

## Results

All 1,802 songs were processed without errors, which gives **7,208 labelled clips**.

**One song, three views**

![Waveform, STFT and mel-spectrogram](screenshots/three_views.png)

**Calm songs leave empty space, energetic songs fill the picture**

![Calm and energetic songs](screenshots/calm_vs_energetic.png)

**Measured on every song** (Spearman correlation, where +1 is a perfect link and 0 is none)

| Feature | Arousal | Valence |
|---|---|---|
| Brightness (average frequency) | **+0.51** | +0.48 |
| Loudness | +0.32 | +0.30 |
| Change (sudden sounds) | +0.32 | +0.32 |

![Features and emotion](screenshots/features_vs_emotion.png)

No single feature is enough, which is why Week 2 trains a CNN.

## Limits

- **Moods are unbalanced:** 36% happy, 38% sad, but only 13% tense and 13% calm.
- **Valence and arousal are linked** (correlation 0.57), so they must be reported separately.
- All four clips of a song share one label, even if a part of the song feels different.

## Libraries

librosa (audio and spectrograms), soundfile (reading MP3), NumPy (arrays), pandas (tables), Matplotlib (plots).

Music and labels: [DEAM dataset](https://cvml.unige.ch/databases/DEAM/), CC BY-NC. The audio is not included in this repository. Aljanaki, Yang, Soleymani, *Developing a benchmark for emotional analysis of music*, PLOS ONE, 2017.
