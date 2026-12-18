# Days 2–4 Implementation & Verification Report (18 December 2026)

All code modules are self-authored and tested locally against the Day 1 dataset inspection rules.

---

## 1. Day 2 — Walking Skeleton & Tempo Carry-Over
- **Tempo-Aware Tokenization ([`src/generation/tokenizer.py`](../src/generation/tokenizer.py)):**
  - Configured `MidiTok` `REMI` with `use_tempos=True, num_tempos=32, tempo_range=(40, 250)` and `pitch_range=(21, 108)` (verified in `miditok 3.1.1` that `pitch_range` bounds are inclusive!).
  - Implemented `slice_score_window()` converting `symusic.Score` to seconds, carrying over the active tempo at `t_start` into a `t = 0` `Tempo` event, preserving intra-window tempo changes, merging non-drum tracks into a solo-piano track, and rejecting windows with pitches outside `[21, 108]`.
- **Synthesis & Thin UI ([`src/synthesis/midi_to_wav.py`](../src/synthesis/midi_to_wav.py), [`src/api/pipeline.py`](../src/api/pipeline.py), [`app/streamlit_app.py`](../app/streamlit_app.py)):**
  - Built UI-agnostic `src/api/pipeline.py` facade and <50-line thin Streamlit app testing MIDI → REMI → `FluidSynth` CLI WAV rendering (`TimGM6mb.sf2`) and `ffmpeg` + `librosa` MP3 upload decoding.
  - Confirmed `run_walking_skeleton_roundtrip()` produces 69 REMI tokens / `3.56s` MIDI locally (and raises an actionable `fluidsynth binary not found on PATH` message on Windows where `packages.txt` is inactive until Streamlit Cloud deploy).
- **Automated Test ([`tests/test_tempo_roundtrip.py`](../tests/test_tempo_roundtrip.py)):** Passed (`3/3`) including mid-piece slice (`t_start=10.0s`) on `VGMIDI` `Banjo-Kazooie` (`142 BPM`).

---

## 2. Day 3 — Audio DSP & Non-Leaky DEAM Preprocessing
- **DSP & Silence Guard ([`src/dsp/audio_io.py`](../src/dsp/audio_io.py), [`src/dsp/spectrograms.py`](../src/dsp/spectrograms.py)):**
  - Implemented `normalize_rms(target_rms=0.1, rms_floor=1e-4)` leaving near-silent waveforms unamplified.
  - Computed centered `(128, 431)` Log-Mel spectrograms (`sr=22050`, `n_fft=2048`, `hop_length=512`, `fmin=20`, `fmax=11025`, `top_db=80`) standardized strictly via training-split channel stats (`models/mel_stats_abs.npz` & `models/mel_stats_rms.npz`).
- **DEAM Preprocessing ([`src/preprocessing/deam_dataset.py`](../src/preprocessing/deam_dataset.py)):**
  - Processed **1,802 / 1,802** DEAM MP3s (`0` skipped corrupt, `0` skipped silent), splitting strictly by `song_id` (70/15/15 stratified by static quadrant) *before* slicing 10 s windows inside `[15.0s, track_end]`.
  - **Cached Segments:** `3,875` Train / `820` Val / `823` Test (`5,518` total `(128, 431)` spectrograms saved for both `abs` and `rms` variants inside `.gitignore`d `data/processed/deam/`).
- **Tests ([`tests/test_deam_leakage.py`](../tests/test_deam_leakage.py)):** Passed (`3/3`) confirming zero overlapping `song_id`s across splits, finite bounds in `[-1, 1]`, and RMS silence-floor invariance.

---

## 3. Day 4 — EmotionCNN, 2-Min Timing Run, & Loudness A/B Check
- **Model & Dataset ([`src/classification/model.py`](../src/classification/model.py), [`src/classification/dataset.py`](../src/classification/dataset.py), [`src/classification/train_cls.py`](../src/classification/train_cls.py)):**
  - Built 4-block 2D `EmotionCNN` (`<600k` params, verified by [`tests/test_cnn_shapes.py`](../tests/test_cnn_shapes.py)) with optional `TemporalAttentionPool`.
- **80-Step Overfit Smoke Test (16 clips):** Loss dropped cleanly `0.3432 -> 0.0171`.
- **Mandatory 2-Minute Timing Run (Windows CPU, `torch 2.15.0+cpu`, `batch_size=32`):**
  - Measured `2,560.63 ms/step` across `100` steps (`122 steps/epoch`), projecting **`208.26 min (~3.5 hrs)`** for a full 40-epoch run on Windows CPU. Full 40-epoch training will run on **Colab T4 GPU or MacBook M4 MPS** on Day 5.
- **Quick A/B Loudness + `±6 dB` Waveform Gain Experiment (`2 epochs × 40 steps/epoch`, full Val/Test):**

| Variant | Val Track Pearson $r$ (A / V) | Test Track Pearson $r$ (A / V) | Test Track RMSE (A / V) | `-6 dB` Gain Drift (A / V) | `+6 dB` Gain Drift (A / V) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`rms` (Silence-Guarded Per-Clip RMS)** | **0.750 / 0.449** | **0.765 / 0.601** | **0.209 / 0.205** | **~0.000 / ~0.000** (`<3e-8`) | **0.028 / 0.019** |
| **`abs` (`ref=1.0` Unnormalized)** | 0.689 / 0.418 | 0.705 / 0.560 | 0.230 / 0.215 | 0.077 / 0.036 | 0.047 / 0.032 |

- **Takeaway:** Per-clip RMS normalization (`rms`) beat `abs` on both Arousal and Valence accuracy while achieving near-zero drift under `-6 dB` gain scaling (with minor `+6 dB` shift solely from `[-1, 1]` peak clipping on hot mastered clips).
