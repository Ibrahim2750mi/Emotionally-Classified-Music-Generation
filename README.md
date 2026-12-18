# Emotionally Classified Music Generation (AI Audio)

An end-to-end individual deep learning project that:
1. **Predicts continuous Arousal & Valence (`[-1, 1]`)** from 5–15 s music audio clips using Log-Mel spectrograms and a 2D CNN regressor (trained on DEAM).
2. **Generates new 5–15 s solo-piano MIDI music** conditioned on user-selected Arousal & Valence coordinates using tempo-aware `MidiTok` REMI tokenization (`use_tempos=True`) and a conditioned 2-layer LSTM, rendered to WAV with `FluidSynth` (`TimGM6mb.sf2`).

## Project Status (Days 1–4 Complete — 18 December 2026)
- [x] **Day 1:** Isolated repo structure, `.gitignore` (raw datasets excluded), `configs/default.yaml`, `packages.txt`, CPU `requirements.txt`, and Dataset Inspection Gate ([`docs/DAY1_INSPECTION_REPORT.md`](docs/DAY1_INSPECTION_REPORT.md))
- [x] **Day 2:** Walking Skeleton — tempo-aware `MidiTok` REMI carry-over (`src/generation/tokenizer.py`), `FluidSynth` CLI synthesis (`src/synthesis/midi_to_wav.py`), thin UI-agnostic facade (`src/api/pipeline.py`), and `app/streamlit_app.py`
- [x] **Day 3:** Audio DSP with silence-guarded RMS norm (`src/dsp/`) and track-level `70/15/15` DEAM preprocessing (`5,518` segments across `1,802` tracks; zero track leakage verified)
- [x] **Day 4:** `EmotionCNN` classifier + 80-step smoke test + 2-min CPU timing benchmark + `abs` vs. `rms` (`±6 dB` gain-shift) A/B comparison ([`docs/DAY2_TO_4_REPORT.md`](docs/DAY2_TO_4_REPORT.md))
- [ ] **Next (Day 5):** Full 40-epoch `EmotionCNN` training on Colab T4 / Apple Silicon MPS + standalone inference (`predict.py`) + Streamlit Cloud Walking Skeleton deploy verification

## Deployment & Cold-Start Note
- Target free host: **Streamlit Community Cloud** (`packages.txt` installs `fluidsynth`, `timgm6mb-soundfont`, and `ffmpeg`).
- Per Streamlit Community Cloud documentation, apps without traffic for **12 hours** go to sleep and rebuild/wake on first visit (causing a brief cold-start delay).

## Datasets & Attribution (Not Committed to Repo)
- **DEAM** (MediaEval Database for Emotional Analysis in Music): Aljanaki, Yang, & Soleymani (2017), *PLOS ONE* — Non-Commercial Creative Commons (BY-NC) license; audio originates from FMA, Jamendo, and MedleyDB and is never committed to this repository.
- **VGMIDI**: Ferreira & Whitehead (2019), *ISMIR* — used strictly for MIDI/CSV/JSON data files.
