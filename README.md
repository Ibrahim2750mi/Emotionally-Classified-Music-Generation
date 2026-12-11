# Emotionally Classified Music Generation (AI / Audio DSP)

An end-to-end deep learning pipeline that maps music onto Russell’s 2D **Arousal–Valence** emotion space and generates short (5–15s), mood-conditioned audio clips on demand.

---

## 1. Problem Statement
Most generative audio models either lack fine-grained emotional control or operate directly on high-sample-rate raw waveforms, making training prohibitively slow on standard free-tier GPUs (such as Google Colab). 

This project solves two core tasks:
1. **Affective Audio Analysis (Classifier):** Quantify the emotional profile of any 5–15s audio clip along two continuous dimensions—**Arousal** (calm to energetic) and **Valence** (sad/tense to happy/peaceful).
2. **Emotion-Conditioned Synthesis (Generator):** Generate coherent 5–15s musical sequences conditioned on target emotion quadrants/coordinates without phase distortion or robotic audio artifacts.

---

## 2. Proposed Solution (Proven Two-Stage Architecture)
To ensure reliable convergence within a 4-week timeline on Google Colab GPUs, this implementation uses a **hybrid two-stage architecture** validated across standard Music Information Retrieval (MIR) benchmarks:

### Stage 1: Audio Emotion Classifier (The "Critic")
* **Dataset:** **DEAM** (Database for Emotional Analysis in Music) — 1,802 tracks with static and dynamic (2Hz) Arousal–Valence annotations.
* **DSP Feature Extraction:** Audio clips are resampled to `22,050 Hz`, sliced into 10-second windows, and transformed via STFT into **128-bin Log-Mel Spectrograms** (`n_fft=2048`, `hop_length=512`) using `librosa`.
* **Model Architecture (CRNN):** A **Convolutional Recurrent Neural Network** (2D CNN blocks for timbral/harmonic feature extraction followed by a Bidirectional GRU/LSTM for temporal rhythm modeling) trained with MSE / Concordance Correlation Coefficient (CCC) loss to regress `(Arousal, Valence)` scores.
* **Role:** Acts as the Week 2 MVP and serves as an automated **perceptual evaluator** in Week 4 to verify whether generated tracks match the requested target emotion.

### Stage 2: Emotion-Conditioned Music Generator
* **Primary Track (Symbolic MIDI Generation — Highest Audio Quality):**
  * **Dataset:** **EMOPIA** (or emotion-tagged MIDI sequences mapped to the 4 Arousal–Valence quadrants: `Q1: Happy/Excited`, `Q2: Angry/Tense`, `Q3: Sad/Depressed`, `Q4: Calm/Peaceful`).
  * **Model:** **Conditional Autoregressive Transformer / LSTM** trained on tokenized musical events (Pitch, Velocity, Duration, Time-Shift) prefixed with a target emotion conditioning token.
  * **Synthesis:** Rendered into clean 44.1 kHz `.wav` audio via `pretty_midi` and **FluidSynth** SoundFonts—guaranteeing crisp instrumentation with zero spectrogram inversion noise.
* **Secondary / Experimental Track (Spectrogram CVAE):**
  * A **Conditional Variational Autoencoder (CVAE)** trained directly on DEAM Log-Mel Spectrograms conditioned on `[Arousal, Valence]` vectors, reconstructed via **Griffin-Lim** / pretrained **HiFi-GAN** vocoder.

---