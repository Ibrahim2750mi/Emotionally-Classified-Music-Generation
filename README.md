# Emotion-Conditioned Music Generation

**Contributor:** `@AshiAg13`

A 4-week project to classify musical emotion along continuous **Arousal** (energy/intensity) and **Valence** (positivity/happiness) dimensions from real audio and generate emotionally expressive 5–15 second piano music clips using symbolic MIDI generation.

## Proposed Methodology

This project separates **audio emotion analysis** from **music generation** so that each task uses its strongest representation:

1. **Audio DSP & Dataset Exploration (Week 1)**
   - Dataset: **DEAM** (1,802 audio excerpts & songs with static and dynamic Arousal–Valence annotations).
   - Preprocessing with **Librosa**: mono conversion, resampling (`22,050 Hz`), windowing, STFT, and Log-Mel spectrograms.
   - Song-level train/validation/test splits to prevent data leakage across chunks of the same track.

2. **Emotion Classification (Week 2)**
   - Baseline: Classical audio features + Ridge regression.
   - Deep learning progression: **2D CNN** → **CRNN (CNN + BiGRU/LSTM)** trained on Log-Mel spectrograms using `MSE + CCC` (Concordance Correlation Coefficient) loss to predict continuous `(Arousal, Valence)`.
   - Evaluated with Pearson `r`, CCC, RMSE, and `R²` on held-out songs.

3. **Emotion-Conditioned Music Generation (Week 3)**
   - Dataset: **EMOPIA** (1,087 piano MIDI clips annotated across Russell's four Arousal–Valence quadrants).
   - Model: Emotion-conditioned **LSTM / Transformer** trained on tokenized MIDI sequences rather than raw spectrograms, avoiding phase-reconstruction artifacts and MSE blurriness while preserving harmonic and rhythmic structure.

4. **Audio Synthesis, Evaluation & Demo (Week 4)**
   - MIDI → `.wav` synthesis using **FluidSynth** with a SoundFont.
   - Closed-loop evaluation: score generated clips using the Week 2 DEAM emotion classifier alongside musicality statistics (pitch range, note density, velocity).
   - Interactive **Gradio** demo with continuous Arousal/Valence sliders, 4 mood presets, waveform/spectrogram view, and live classifier readout.

## Development Workflow

- **VS Code** — modular Python development (`src/`, `tests/`)
- **GitHub** — version control and incremental PRs
- **Google Colab (T4 GPU)** — model training and experimentation

## Roadmap

- [ ] **Week 1:** Repository setup, DEAM EDA, STFT & Log-Mel spectrogram pipeline
- [ ] **Week 2:** Ridge baseline, 2D CNN & CRNN emotion classifier
- [ ] **Week 3:** EMOPIA MIDI tokenization & conditional LSTM/Transformer generator
- [ ] **Week 4:** FluidSynth synthesis, closed-loop evaluation, Gradio demo & video
