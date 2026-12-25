# 🎵 Emotion-to-Music Generator

Generate short (5–15 second) music clips from a chosen mood. Pick how **energetic** (Arousal) and how **happy** (Valence) you want the music to be, and a Conditional VAE generates a matching clip.

> **Status:** Student project. Audio quality is experimental (see [Limitations](#-limitations)).

<!-- Add a screenshot of your Gradio demo here -->
<!-- ![Demo screenshot](images/demo.png) -->

🎬 **Demo video:** _add link here_
🎧 **Sample clips:** see the [`samples/`](samples/) folder

---

## 📌 Table of Contents
1. [What this project does](#-what-this-project-does)
2. [Background: Arousal & Valence](#-background-arousal--valence)
3. [How it works (pipeline)](#-how-it-works-pipeline)
4. [Dataset](#-dataset)
5. [Repository structure](#-repository-structure)
6. [Setup & installation](#-setup--installation)
7. [How to run](#-how-to-run)
8. [Results](#-results)
9. [Limitations](#-limitations)
10. [Future work](#-future-work)
11. [References & acknowledgements](#-references--acknowledgements)

---

## 🎯 What this project does

1. **Preprocesses** music audio into Mel-spectrograms paired with emotion labels (arousal, valence).
2. **Trains an emotion predictor** (CNN) that scores any 5–15 s clip on arousal and valence.
3. **Trains a Conditional VAE (CVAE)** that generates new Mel-spectrograms for a requested mood.
4. **Converts spectrograms to audio** (`.wav`) using the Griffin-Lim algorithm.
5. **Wraps everything in a Gradio web demo** with sliders for mood and length.

## 🧠 Background: Arousal & Valence

Emotion in music is described using two dimensions:

| | Low Valence (negative) | High Valence (positive) |
|---|---|---|
| **High Arousal (energetic)** | Angry, tense | Joyful, excited |
| **Low Arousal (calm)** | Sad, gloomy | Peaceful, content |

Labels in the dataset range from 1 to 9 and are rescaled to **−1 … +1** in this project.

## 🔧 How it works (pipeline)

```
 Audio (.mp3)
     │  librosa: resample to 16 kHz, mono
     ▼
 5.12 s chunks ──► Mel-spectrogram (64 × 160), dB-scaled & normalized
     │                         │
     │                         ├──► CNN  ──► predicted (arousal, valence)   [Emotion Predictor]
     │                         │
     │                         └──► CVAE encoder ─► latent z ─► CVAE decoder ─► spectrogram
     │                                   ▲                           ▲
     │                                   └──── mood (A, V) ──────────┘
     ▼
 Generation:  random z + chosen mood ──► decoder ──► Mel-spectrogram ──► Griffin-Lim ──► .wav
```

**Key settings**

| Parameter | Value |
|---|---|
| Sample rate | 16,000 Hz |
| `n_fft` | 1024 |
| `hop_length` | 512 |
| Mel bands | 64 |
| Frames per chunk | 160 (≈ 5.12 s) |
| dB range | −80 to 40 (fixed, mapped to 0–1) |
| Latent size | 64 |

**Design notes**
- Fixed dB normalization (not per-clip) keeps real loudness differences between songs. In our data loudness is only a weak mood cue (r = 0.18), while brightness is a stronger one (r = 0.46 to 0.49).
- Train/validation split is done **by song**, not by chunk, to avoid data leakage.
- KL weight (β) is warmed up gradually during CVAE training to avoid posterior collapse.

## 📊 Dataset

**DEAM** (MediaEval Database for Emotional Analysis of Music), with song-level arousal and valence annotations.

- Download: https://cvml.unige.ch/databases/DEAM/
- The dataset is **not** included in this repo (please respect its license). Download it yourself and place it as described below.

## 📁 Repository structure

```
Emotionally-Classified-Music-Generation/
├── README.md
├── LICENSE
├── requirements.txt
├── notebooks/
│   ├── 00_audio_basics.ipynb                 # Learning notes: waveforms, FFT, STFT, Mel
│   ├── 01_explore_and_preprocess.ipynb       # Dataset exploration, dataset creation
│   ├── 02_emotion_cnn.ipynb                  # PyTorch basics, CNN, overfit test
│   ├── 03_train_evaluate_emotion_cnn.ipynb   # Full training, test-set evaluation
│   ├── 04_cvae_music_generator.ipynb         # AE, VAE, CVAE, audio generation
│   └── 05_demo.ipynb                         # Gradio app (week 4)
├── samples/                                  # Generated .wav examples
├── images/                                   # Spectrograms, plots, loss curves
└── models/                                   # Trained weights and config files
```

## ⚙️ Setup & installation

**Recommended:** run on Google Colab with a free T4 GPU (Runtime → Change runtime type → T4 GPU).

```bash
git clone https://github.com/alhaanhabib-netizen/Emotionally-Classified-Music-Generation.git
cd Emotionally-Classified-Music-Generation
pip install -r requirements.txt
```

`requirements.txt`:
```
torch
numpy
pandas
matplotlib
librosa
soundfile
gradio
tqdm
```

## ▶️ How to run

Run the notebooks in order:

1. **`01_explore_and_preprocess.ipynb`**: explore DEAM and build `dataset.npz` (spectrograms, labels, song IDs).
2. **`02_emotion_cnn.ipynb`**: create the song-level split (`splits.npz`) and check the CNN with an overfit test.
3. **`03_train_evaluate_emotion_cnn.ipynb`**: train and test the emotion predictor.
4. **`04_cvae_music_generator.ipynb`**: train the Conditional VAE and generate audio.
5. **`05_demo.ipynb`**: launch the Gradio demo.

Quick generation example:

```python
wav, mel, score = generate_clip(0.4, 0.4, seconds=10)   # energetic, happy
sf.write("samples/happy_energetic.wav", wav, 16000)
```

## 📈 Results

### Dataset

- 1,802 songs, cut into 18,020 spectrogram chunks (64 × 160, about 5.12 s each)
- Split by song: 1,262 train / 270 validation / 270 test

| Simple feature (200 songs) | Correlation with arousal | Correlation with valence |
|---|---|---|
| Loudness (RMS) | 0.18 | 0.18 |
| Brightness (spectral centroid) | 0.46 | 0.49 |

Arousal and valence labels are themselves correlated (r = 0.56), so "energetic + negative" and "calm + positive" songs are rare.

### Emotion predictor (test set, 270 unseen songs)

| Metric | Arousal | Valence |
|---|---|---|
| Baseline MSE (always predict the average) | 0.110 | 0.085 |
| CNN MSE, per 5 s chunk | 0.052 | 0.058 |
| CNN MSE, per song | 0.046 | 0.051 |
| Correlation, per song (Pearson r) | 0.77 | 0.69 |
| Correct side (high/low) | 78% | 75% |

![Predicted vs true](images/test_pred_vs_true.png)

Three training seeds gave validation correlations of 0.752 ± 0.004 (arousal) and 0.666 ± 0.006 (valence). SpecAugment made no clear difference, so the plain model was kept.

### Generator

_To be filled in after notebook 04 (Cells 11 to 13)._

**Closed-loop check:** we request 25 moods × 40 clips and score the results with the emotion predictor.

| Sampling method | Correlation arousal | Correlation valence | Diversity |
|---|---|---|---|
| Plain random code | _x.xx_ | _x.xx_ | _x.xx_ |
| Mood-aware random code | _x.xx_ | _x.xx_ | _x.xx_ |

| Requested mood | Requested (A, V) | Judged arousal | Judged valence |
|---|---|---|---|
| Energetic + happy | (0.4, 0.4) | _x.xx_ | _x.xx_ |
| Energetic + tense | (0.4, −0.4) | _x.xx_ | _x.xx_ |
| Calm + peaceful | (−0.4, 0.4) | _x.xx_ | _x.xx_ |
| Calm + sad | (−0.4, −0.4) | _x.xx_ | _x.xx_ |

**Visuals:** add spectrogram comparisons and loss curves from `images/`.

## ⚠️ Limitations

- Audio is reconstructed with **Griffin-Lim**, so it sounds buzzy/metallic.
- The CVAE is small and trained on limited data, so output is more **texture/ambient** than clear melody.
- Longer clips are made by blending related 5 s chunks, so there is **no long-term musical structure**.
- Valence is somewhat harder to predict than arousal (r = 0.69 vs 0.77 per song).
- The predictor is cautious: it pulls extreme songs towards the middle of the scale.
- DEAM labels are song-level averages, so they may not match every segment exactly.

## 🚀 Future work

- Neural vocoder (e.g., HiFi-GAN) for cleaner audio.
- Transformer / LSTM / xLSTM over latent codes for smooth long clips.
- MIDI-based generation for real melodies and instruments.
- Data augmentation and additional datasets.
- Use dynamic (per-second) annotations for finer emotion control.

## 📚 References & acknowledgements

- DEAM dataset: https://cvml.unige.ch/databases/DEAM/
- librosa: https://librosa.org
- Valerio Velardo, *Audio Signal Processing for Machine Learning* (YouTube)
- PyTorch tutorials: https://pytorch.org/tutorials/
- Gradio: https://www.gradio.app
- Kingma & Welling, *Auto-Encoding Variational Bayes* (2013)
- Griffin & Lim, *Signal estimation from modified short-time Fourier transform* (1984)

## 📄 License

Code released under the GNU General Public License v3.0 (see `LICENSE`). The DEAM dataset has its own license; see its website.

## 👤 Author

**Alhaan Habib**: [GitHub](https://github.com/alhaanhabib-netizen)
