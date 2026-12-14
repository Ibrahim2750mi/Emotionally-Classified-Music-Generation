# 🎵 MoodWave: Emotion-Conditioned Music Generation with Self-Critique

> Generate short (5–15 s) music clips for a chosen mood, defined by **Arousal** (energy) and **Valence** (positivity), and check them with an emotion classifier that acts as a built-in critic.

**Status:** Project proposal

---

## 1. Overview

Music carries emotion, and emotion can be described with two numbers:

| Dimension   | Meaning            | Low → High       |
| ----------- | ------------------ | ---------------- |
| **Arousal** | Energy / intensity | calm → energetic |
| **Valence** | Positivity         | sad → happy      |

Any mood is a point on this 2D plane (e.g. _High Arousal + High Valence_ = joyful and exciting; _Low Arousal + Low Valence_ = sombre and slow).

This project builds a full pipeline that bridges **Digital Signal Processing (DSP)** and **Generative Deep Learning**:

1. Convert audio into Mel-spectrograms paired with arousal–valence labels.
2. Train an **emotion predictor** that scores any audio clip on arousal and valence.
3. Train a **Conditional VAE (CVAE)** that generates new spectrograms for a target (arousal, valence) point.
4. Convert generated spectrograms to `.wav` audio and serve them through a **Gradio** demo.

On top of this required structure, the project adds four extensions (Section 4) that make the system self-checking, interactive, interpretable and rigorously evaluated.

## 2. Objectives

- Build a reproducible preprocessing pipeline from raw audio to (Mel-spectrogram, arousal, valence) pairs.
- Train a CNN-based emotion predictor and report how well it performs on held-out data.
- Build an emotion-conditioned generator for 5–15 s clips.
- Go beyond the baseline with the four innovations below, each with its own measurable result.
- Deliver a documented GitHub repo, sample generated clips, and a 2-minute demo video.

## 3. Core Pipeline

```
                ┌──────────────────────────────────────────────────────────┐
 DEAM audio ──► │ Resample → fixed-length clips → log-Mel spectrogram       │
 + A/V labels   └───────────────┬──────────────────────────┬───────────────┘
                                │                          │
                                ▼                          ▼
                   ┌────────────────────────┐   ┌──────────────────────────┐
                   │ CNN emotion predictor  │   │ Conditional VAE          │
                   │ spectrogram → (A, V)   │   │ (z, A, V) → spectrogram  │
                   └───────────┬────────────┘   └────────────┬─────────────┘
                               │   critic score               │ candidates
                               └──────────────◄───────────────┘
                                         closed loop
                                              │
                                              ▼
                       Griffin-Lim / vocoder → .wav → Gradio demo
```

### 3.1 Data

- **Dataset:** DEAM (MediaEval _Emotion in Music_): roughly 1,800 music excerpts with arousal and valence annotations (original scale 1–9; we rescale to [−1, 1]). _Exact clip counts and label format will be confirmed during Week 1 exploration._
- **Split:** train / validation / test split **by song** (never by segment of the same song) to avoid data leakage.

### 3.2 Preprocessing (Week 1)

- Load audio with `librosa`, convert to mono, resample to a fixed sampling rate (22.05 kHz).
- Cut into fixed-length clips (≈10 s, within the 5–15 s target range).
- Compute **log-Mel spectrograms** (STFT → Mel filterbank → log amplitude), normalised per dataset.
- Save `(spectrogram, arousal, valence)` tuples for training.
- Visualise high-arousal vs. calm tracks to understand how energy appears in a spectrogram.

### 3.3 Emotion Predictor (Week 2)

- A CNN (optionally CNN + LSTM) takes a spectrogram and outputs `(arousal, valence)`.
- Framed as **regression** because DEAM labels are continuous.
- Loss: MSE. Metrics: **MAE, RMSE, Pearson r, R²** for arousal and valence separately.
- Trained on Google Colab (free GPU).

### 3.4 Conditional VAE Generator (Week 3)

- **Encoder:** conv layers compress a spectrogram (conditioned on its A/V label) into a latent vector `z`.
- **Decoder:** takes `z` plus the target `(A, V)` and reconstructs a spectrogram.
- **Loss:** reconstruction loss + β·KL divergence (with KL annealing to avoid posterior collapse).
- **Generation:** sample `z ~ N(0, I)`, choose a target mood, decode to a new spectrogram.

### 3.5 Audio Synthesis and Demo (Week 4)

- Convert spectrograms to audio with **Griffin-Lim** (baseline), and optionally a pretrained neural vocoder if time permits.
- Wrap everything in a **Gradio** app.
- Publish sample clips and record a 2-minute demo video.

## 4. Innovations (beyond the required structure)

### 4.1 Closed-loop generation: the classifier as a critic

The trained emotion predictor from Week 2 is reused to check the generator's output.

- **Best-of-N sampling:** generate N candidates for a target mood, score each with the predictor, keep the closest to the target.
- **Latent refinement:** optimise `z` by gradient descent so the predicted (A, V) of the decoded clip moves toward the target.
- **Measured by:** mean target-vs-predicted error with and without the loop (ablation).
- **Known risk:** the same model that guides generation should not be its only judge, so this is validated independently by innovations 4.3 and 4.4.

### 4.2 Mood morphing

Because the CVAE is conditioned on _continuous_ values, the mood can change over time.

- Generate consecutive segments while interpolating the target (A, V) (and optionally `z`) between a start and end mood, then crossfade segments.
- The Gradio demo exposes a **2D arousal–valence pad** and a "morph from → to" mode.
- **Measured by:** whether predicted A/V trends monotonically along the morph.

### 4.3 Interpretable baseline

Alongside the CNN, train a lightweight model on handcrafted audio features (tempo, RMS energy, spectral centroid/rolloff, zero-crossing rate, MFCC statistics, chroma).

- Models: Ridge regression and Random Forest.
- Analyse **which features drive arousal vs. valence** and compare accuracy with the CNN.
- Also serves as an independent second judge for generated clips.

### 4.4 Evaluation beyond loss curves

- **Human listening test:** ~10+ listeners rate a set of blind, shuffled clips (generated and real) for perceived arousal and valence. We compare ratings with target moods and with predictor scores (Spearman correlation).
- **Distribution metric:** a Fréchet distance between real and generated clips computed in the predictor's embedding space (a non-standard embedding, so used for relative comparison between our own model variants only).
- **Ablations:** CVAE with vs. without critic loop; with vs. without KL annealing.

## 5. Evaluation Plan

| Component               | Metric                                      | Target                                                                  |
| ----------------------- | ------------------------------------------- | ----------------------------------------------------------------------- |
| Emotion predictor (CNN) | MAE, RMSE, Pearson r, R² (arousal, valence) | Beat the handcrafted-feature baseline; reported honestly even if modest |
| Handcrafted baseline    | Same metrics + feature importance           | Explains what drives arousal/valence                                    |
| Generator               | Target-vs-predicted A/V error               | Lower with critic loop than without                                     |
| Mood morphing           | Trend of predicted A/V along morph          | Monotonic in the intended direction                                     |
| Human study             | Correlation of perceived vs. target A/V     | Positive, significant correlation                                       |

_Results will be filled in as each stage completes._

## 6. 4-Week Timeline

| Week  | Focus                                                                    | Milestone                                 |
| ----- | ------------------------------------------------------------------------ | ----------------------------------------- |
| **1** | Audio DSP (STFT, Mel), DEAM exploration, spectrogram visualisation       | Script: audio → spectrogram + A/V labels  |
| **2** | CNN emotion predictor + handcrafted-feature baseline (4.3)               | Working predictor scoring any 5–15 s clip |
| **3** | CVAE generator, critic loop (4.1)                                        | Mood-conditioned clips generated          |
| **4** | Synthesis, mood morphing (4.2), Gradio UI, human study (4.4), demo video | Final repo + 2-minute video               |

## 7. Tech Stack

Python · PyTorch · librosa · NumPy / pandas · scikit-learn · matplotlib · Gradio · Google Colab · GitHub

## 8. Planned Repository Structure

```
moodwave/
├── data/                 # DEAM download scripts, processed spectrograms (not committed)
├── notebooks/            # EDA and experiments (Colab-friendly)
├── src/
│   ├── preprocess.py     # audio → Mel-spectrogram + labels
│   ├── features.py       # handcrafted features (4.3)
│   ├── predictor.py      # CNN emotion predictor
│   ├── cvae.py           # Conditional VAE
│   ├── critic.py         # best-of-N and latent refinement (4.1)
│   ├── morph.py          # mood morphing (4.2)
│   ├── synth.py          # spectrogram → .wav
│   └── evaluate.py       # metrics and ablations (4.4)
├── app/app.py            # Gradio demo
├── samples/              # generated audio clips
├── results/              # plots, tables
├── requirements.txt
└── README.md
```

## 9. Deliverables

- [ ] Spectrogram + arousal/valence preprocessing pipeline
- [ ] Emotion predictor with reported metrics
- [ ] Emotion-conditioned music generation model (5–15 s clips)
- [ ] Four innovations (critic loop, mood morphing, interpretable baseline, human + distribution evaluation)
- [ ] Gradio demo
- [ ] GitHub repo with sample generated audio
- [ ] 2-minute demo video

## 10. Risks and Limitations

- **Audio quality:** Griffin-Lim estimates phase and tends to sound buzzy; a small VAE trained on ~1,800 clips will produce blurry, abstract output rather than polished music. We state this openly and try a pretrained vocoder if time allows.
- **Label subjectivity:** emotion annotations are noisy and vary between listeners, which caps achievable accuracy.
- **Small dataset:** limits both the predictor and generator; mitigated with augmentation and clip-level sampling.
- **Circular evaluation:** the critic is also a judge; mitigated with the handcrafted model and the human study.
- **Time:** four weeks is tight, so Week 3 starts with a minimal CVAE before adding the critic loop.

## 11. References

- DEAM dataset: MediaEval _Emotion in Music_ (https://cvml.unige.ch/databases/DEAM/)
- Valerio Velardo, _Audio Signal Processing for ML_ (YouTube)
- librosa documentation: https://librosa.org/doc/latest/tutorial.html
- PyTorch tutorials: https://pytorch.org/tutorials/
- Kingma & Welling, _Auto-Encoding Variational Bayes_ (2013)
- Sohn et al., _Learning Structured Output Representation using Deep Conditional Generative Models_ (2015)
- Griffin & Lim, _Signal estimation from modified short-time Fourier transform_ (1984)
- Russell, _A circumplex model of affect_ (1980)

---
