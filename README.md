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
- Fixed dB normalization (not per-clip) is used so loudness, a key cue for arousal, is preserved.
- Train/validation split is done **by song**, not by chunk, to avoid data leakage.
- KL weight (β) is warmed up gradually during CVAE training to avoid posterior collapse.

## 📊 Dataset

**DEAM** (MediaEval Database for Emotional Analysis of Music), with song-level arousal and valence annotations.

- Download: https://cvml.unige.ch/databases/DEAM/
- The dataset is **not** included in this repo (please respect its license). Download it yourself and place it as described below.

## 📁 Repository structure

```
emotion-music-gen/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_explore_and_preprocess.ipynb   # DSP basics, plots, dataset creation
│   ├── 02_emotion_cnn.ipynb              # Emotion predictor training & evaluation
│   ├── 03_cvae.ipynb                     # CVAE training & generation
│   └── 04_demo.ipynb                     # Griffin-Lim + Gradio app
├── samples/                              # Generated .wav examples
├── images/                               # Spectrograms, plots, loss curves
└── models/                               # (optional) small saved weights
```

## ⚙️ Setup & installation

**Recommended:** run on Google Colab with a free T4 GPU (Runtime → Change runtime type → T4 GPU).

```bash
git clone https://github.com/<your-username>/emotion-music-gen.git
cd emotion-music-gen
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

1. **`01_explore_and_preprocess.ipynb`**: load DEAM, visualize spectrograms of high vs. low arousal songs, and build `dataset.npz` (spectrograms + labels + song IDs).
2. **`02_emotion_cnn.ipynb`**: train the CNN emotion predictor and evaluate it.
3. **`03_cvae.ipynb`**: train the Conditional VAE and generate spectrograms for chosen moods.
4. **`04_demo.ipynb`**: convert to audio and launch the Gradio demo.

Quick generation example:

```python
wav = generate_clip(arousal=0.8, valence=0.8, chunks=2)   # high energy, happy
sf.write("samples/happy_energetic.wav", wav, 16000)
```

## 📈 Results

> Fill these in with your real numbers after training.

**Emotion predictor (validation set, split by song)**

| Metric | Arousal | Valence |
|---|---|---|
| MSE | _x.xx_ | _x.xx_ |
| Baseline MSE (predict mean) | _x.xx_ | _x.xx_ |
| Correlation (Pearson r) | _x.xx_ | _x.xx_ |

**Closed-loop check:** generated clips were scored by the emotion predictor.

| Requested mood | Predicted arousal | Predicted valence |
|---|---|---|
| High A / High V | _x.xx_ | _x.xx_ |
| High A / Low V | _x.xx_ | _x.xx_ |
| Low A / High V | _x.xx_ | _x.xx_ |
| Low A / Low V | _x.xx_ | _x.xx_ |

**Visuals:** add spectrogram comparisons and loss curves from `images/`.

## ⚠️ Limitations

- Audio is reconstructed with **Griffin-Lim**, so it sounds buzzy/metallic.
- The CVAE is small and trained on limited data, so output is more **texture/ambient** than clear melody.
- Longer clips are made by joining independent 5 s chunks, so there is **no long-term musical structure**.
- Valence is much harder to predict and generate than arousal.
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

Code released under the MIT License (add a `LICENSE` file). The DEAM dataset has its own license; see its website.

## 👤 Author

**Alhaan Habib**: [GitHub](https://github.com/alhaanhabib-netizen) ·
