# Emotionally Classified Music Generation (AI Audio)

An end-to-end individual deep learning project that:
1. **Predicts continuous Arousal & Valence (`[-1, 1]`)** from 5–15 s music audio clips using Log-Mel spectrograms and a 2D CNN regressor (trained on DEAM).
2. **Generates new 5–15 s solo-piano MIDI music** conditioned on user-selected Arousal & Valence coordinates using tempo-aware `MidiTok` REMI tokenization (`use_tempos=True`) and a conditioned 2-layer LSTM, rendered to WAV with `FluidSynth` (`TimGM6mb.sf2`).

## Project Status (Week 1 Deliverables + EmotionCNN Baseline Verified — 24 December 2026)
- [x] **Dataset Inspection Gate:** Verified `DEAM` (`1,802` MP3s + static/dynamic CSVs) and `VGMIDI` (`204` full-tempo labelled + `3,850` unlabelled MIDIs + raw JSON scores) in [`docs/DAY1_INSPECTION_REPORT.md`](docs/DAY1_INSPECTION_REPORT.md)
- [x] **DEAM DSP & Track-Level Split:** Silence-guarded RMS norm, `(128, 431)` Log-Mel spectrograms, and zero-leakage `song_id` `70/15/15` split (`3,875` train / `820` val / `823` test; [`docs/assets/deam_4quadrants.png`](docs/assets/deam_4quadrants.png))
- [x] **Tempo-Aware Tokenizer & Synthesis Wrapper:** `MidiTok` `REMI` (`use_tempos=True`) mid-piece carry-over + `FluidSynth` CLI wrapper (`packages.txt`: `fluidsynth`, `timgm6mb-soundfont`, `ffmpeg`)
- [x] **Thin UI & Cloud-Hardened Config:** `src/api/pipeline.py` facade + `app/streamlit_app.py` + `.streamlit/config.toml` + platform-scoped CPU `requirements.txt`
- [x] **EmotionCNN Baseline & Loudness A/B:** 80-step overfit smoke test, 2-min CPU timing run, and `abs` vs. `rms` (`±6 dB` gain-shift) comparison ([`docs/DAY2_TO_4_REPORT.md`](docs/DAY2_TO_4_REPORT.md))
- [ ] **Next:** Deploy Walking Skeleton on Streamlit Community Cloud (`share.streamlit.io`), finish full 40-epoch `EmotionCNN` training on Colab T4, and start Component B symbolic labeling & LSTM generator

## 4-Quadrant DEAM Log-Mel Spectrograms
![4-Quadrant DEAM Log-Mel Spectrograms](docs/assets/deam_4quadrants.png)

## Quick Cloud Deploy (`Streamlit Community Cloud`)
- **Repository:** `lezcore1-max/Emotionally-Classified-Music-Generation` (`branch: main`)
- **Main file path:** `app/streamlit_app.py`
- **Cold-start note:** Per Streamlit Community Cloud documentation, apps without traffic for **12 hours** go to sleep and rebuild/wake on first visit (causing a brief cold-start delay).

## Datasets & Attribution (Not Committed to Repo)
- **DEAM** (MediaEval Database for Emotional Analysis in Music): Aljanaki, Yang, & Soleymani (2017), *PLOS ONE* — Non-Commercial Creative Commons (BY-NC) license; audio originates from FMA, Jamendo, and MedleyDB and is never committed to this repository.
- **VGMIDI**: Ferreira & Whitehead (2019), *ISMIR* — used strictly for MIDI/CSV/JSON data files.
