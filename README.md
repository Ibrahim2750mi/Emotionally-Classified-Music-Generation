# Emotionally Classified Music Generation (AI Audio)

An end-to-end individual deep learning project that:
1. **Predicts continuous Arousal & Valence (`[-1, 1]`)** from 5–15 s music audio clips using Log-Mel spectrograms and a 2D CNN regressor (trained on DEAM).
2. **Generates new 5–15 s solo-piano MIDI music** conditioned on user-selected Arousal & Valence coordinates using tempo-aware `MidiTok` REMI tokenization (`use_tempos=True`) and a conditioned 2-layer LSTM, rendered to WAV with `FluidSynth` (`TimGM6mb.sf2`).

## Project Status (Day 1 Complete — 9 December 2026)
- [x] Isolated repository structure, `.gitignore` (raw datasets excluded), `configs/default.yaml`, `packages.txt`, and CPU `requirements.txt`
- [x] Local Python 3.11 `.venv` verified (`torch 2.15.0+cpu`, `librosa 0.11.0`, `symusic 0.6.0`, `miditok 3.1.1`, `streamlit 1.68.0`)
- [x] Raw datasets downloaded locally (`DEAM` 1,802 MP3s + annotations; `VGMIDI` 204 full-tempo labelled + 3,850 unlabelled MIDIs + raw JSON annotations)
- [x] **Dataset Inspection Gate passed** — see [`docs/DAY1_INSPECTION_REPORT.md`](docs/DAY1_INSPECTION_REPORT.md) for verified schemas, discrete vs. continuous label discovery, tempo findings, and measured 10 s window counts

## Deployment & Cold-Start Note
- Target free host: **Streamlit Community Cloud** (`packages.txt` installs `fluidsynth`, `timgm6mb-soundfont`, and `ffmpeg`).
- Per Streamlit Community Cloud documentation, apps without traffic for **12 hours** go to sleep and rebuild/wake on first visit (causing a brief cold-start delay).

## Datasets & Attribution (Not Committed to Repo)
- **DEAM** (MediaEval Database for Emotional Analysis in Music): Aljanaki, Yang, & Soleymani (2017), *PLOS ONE* — Non-Commercial Creative Commons (BY-NC) license; audio originates from FMA, Jamendo, and MedleyDB and is never committed to this repository.
- **VGMIDI**: Ferreira & Whitehead (2019), *ISMIR* — used strictly for MIDI/CSV/JSON data files.
