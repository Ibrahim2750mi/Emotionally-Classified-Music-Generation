# Week 2 — Non-Vocal Emotion Curation, Representation Benchmarks & `Decoupled_MoE` Report

## 1. Objective
Build, benchmark, and profile a **continuous Valence–Arousal (`[-1.0, 1.0]`) and 4-Quadrant emotion classifier** for **`10s` instrumental music and sound-type audio clips (strictly no vocals and no lyrics)**, keeping memory and CPU inference fast enough for free-tier Hugging Face Spaces deployment.

Executed across [notebooks/week2_classifier.ipynb](../notebooks/week2_classifier.ipynb), with visual outputs exported to [outputs/week2/](../outputs/week2/) and reproducible scripts under [src/classifier/](../src/classifier/).

---

## 2. How Week 2 Evolved (From Initial Survey to Non-Vocal `Decoupled_MoE`)

1. **Initial Vocal-Era Baseline & Key Diagnostic Lessons:**
   - Week 2 began by balancing `DEAM + PMEmo + MERGE Balanced` (`11,980` clips) and testing AudioSet spectrogram models (**`PANNs CNN14`**, **`EfficientAT_mn10_as`**, **`PaSST`**) alongside **`Discogs_MAEST_10s`** (`85.9M`) and **`MERT-v1-95M`**.
   - **Key finding:** AudioSet-pretrained models predicted **Arousal** cleanly (loudness/energy/spectral brightness) but lagged on **Valence** because AudioSet has general environmental/speech classes rather than musical pleasantness or harmony. Switching to **`Discogs_MAEST_10s`** (music-style supervised) improved Valence, while **`BTC-ISMIR19`** (170-class chord labels) proved too narrow alone because chord templates ignore timbre, dynamics, and tempo.
2. **Non-Vocal & Lyric-Free Dataset Pivot:**
   - Because Week 2 targets **pure music + soundscapes with no singing or spoken lyrics**, `PMEmo` (vocal pop choruses) was dropped completely.
   - Two new non-vocal / music datasets were added: **`Emo-Soundscapes`** (`1,213` `6s` audio clips crossfade-looped to `10s`) and **`amaai-lab/MERP`** (`50` non-DEAM FMA tracks yielding `755` `10s` slices).
3. **Why Simple AudioSet Thresholding Wasn't Enough (`HDEMUCS + Whisper` Purity Filter):**
   - AudioSet vocal probability `< 0.10` alone still let lyrical disco/soul tracks slip through. Adding **`HDEMUCS`** vocal stem separation + **`openai/whisper-base`** transcription on vocal stems (and raw soundscapes) produced an **Ultra-Pure** `3,791`-clip pool across `1,899` unique tracks.
4. **Solving the Music-vs.-Soundscape Split (`Decoupled_MoE`):**
   - In Section 3, `Discogs_MAEST_10s` dominated `Emo_Soundscapes` (`0.777 / 0.869 R²`) thanks to its `PaSST`/AudioSet `dist_token`, while all single models clustered around `0.42–0.49 R²` on `Instrumental_Music` (`Tiny_Mel_CNN` and `MERT` beat frozen `MAEST` on music Arousal).
   - Section 4 resolved this by adding **`laion/clap2m-music-emotion40-arousal-valence`** (`152.8M` params trained on `14,972` tracks with zero DEAM overlap), **`MAEST` multi-block `[4, 6, 8, 10]` + `blocks[5:7]` Patchout fine-tuning + Mixup**, **`MSE + (1 - CCC)`** composite loss, a **`99.72%` accurate Audio Domain Router**, and **`Decoupled_MoE`**.

---

## 3. Ultra-Pure Non-Vocal Dataset & Zero-Leakage Splits

Implemented in [src/classifier/prepare_dataset.py](../src/classifier/prepare_dataset.py) (`table_sec1_*.png`, `table_sec2_*.png`):

| Dataset | Raw `10s` Clips (Tracks) | Ultra-Pure Clips (Tracks) | Balanced Clips (`611`/Q) | Role |
| :--- | :---: | :---: | :---: | :--- |
| **DEAM** | 5,397 (1,802) | 2,020 (897) | 1,095 (859) | Multi-genre instrumental excerpts |
| **MERGE Balanced** | 8,688 (3,231) | 921 (513) | 761 (513) | Multi-genre commercial clips (all genres kept) |
| **Emo-Soundscapes** | 1,213 (1,213) | 443 (443) | 443 (443) | Non-speech environmental soundscapes (`6s -> 10s`) |
| **MERP** *(FMA subset)* | 755 (50) | 407 (46) | 145 (46) | Full-song `2 Hz` continuous dynamic music slices |
| **Total** | **16,053 (6,296)** | **3,791 (1,899)** | **2,444 (1,861)** | **All `44 / 44` genres & categories preserved** |

- **Track-Grouped Splits (`data/processed/week2_balanced_clips.csv`):** Zero song overlap across splits (`1,715` train / `374` val / `355` test: `290` `Instrumental_Music` + `65` `Emo_Soundscapes` in `test`).

---

## 4. Model Benchmarks (`Test Split, n=355`)

### 4.1 Section 3 — Single-Backbone Comparison
| Model | Params (M) | Overall Val `R²` (`r`) | Overall Ar `R²` (`r`) | Quad Acc (`AUC`) | Music Val / Ar `R²` | Sound Val / Ar `R²` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Discogs_MAEST_10s`** | 86.53 | **0.6411** (`0.8068`) | **0.6841** (`0.8272`) | **0.6366** (`0.8717`) | **0.4929** / 0.4439 | **0.7770** / **0.8688** |
| `MERT_Stage1_Attentive_DSP` | 94.88 | 0.5017 (`0.7100`) | 0.5171 (`0.7226`) | 0.5690 (`0.8320`) | 0.4396 / 0.4803 | 0.5581 / 0.5107 |
| `MERT_Stage2_Top2_Finetune` | 94.88 | 0.4828 (`0.6968`) | 0.5191 (`0.7239`) | 0.5859 (`0.8368`) | 0.4439 / 0.4833 | 0.5177 / 0.5118 |
| `MERT_Stage1_MARBLE_MeanPool` | 94.77 | 0.4757 (`0.6933`) | 0.4700 (`0.6895`) | 0.5859 (`0.8326`) | 0.4227 / 0.4465 | 0.5236 / 0.4480 |
| `Tiny_Mel_CNN` | 0.46 | 0.4062 (`0.6484`) | 0.4452 (`0.6683`) | 0.5803 (`0.8223`) | 0.4206 / **0.4915** | 0.3920 / 0.3603 |

### 4.2 Section 4 — Domain Experts, `CLAP2M-Emotion42` & `Decoupled_MoE`
A Logistic **Audio Domain Router** (`99.72%` Test Acc, `0.9998` AUC from `MAEST` embeddings alone) separates music from soundscapes, routing music to a music-only `RidgeCV` stacker (`music_va_idx`) and soundscapes to `Expert_Soundscapes_MAEST_MB`:

| Model | Overall Val `R²` | Overall Ar `R²` | Overall Acc (`AUC`) | Music Val / Ar `R²` (`n=290`) | Sound Val / Ar `R²` (`n=65`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Decoupled_MoE_Hard`** | **0.6890** | **0.7500** | **0.6592** (`0.8804`) | 0.5890 / 0.5746 | 0.7805 / 0.8834 |
| **`Decoupled_MoE_Soft`** | 0.6881 | 0.7492 | **0.6592** (`0.8805`) | **0.5891** / **0.5757** | 0.7788 / 0.8807 |
| `Audio_Gated_MoE` | 0.6693 | 0.7457 | 0.6507 (`0.8785`) | 0.5552 / 0.5682 | 0.7738 / 0.8806 |
| `Expert_Soundscapes_MAEST_MB` | 0.6577 | 0.7051 | 0.6141 (`0.8630`) | 0.5021 / 0.4461 | **0.8003** / **0.9080** |
| `Stacked_MoE_Meta` | 0.6459 | 0.6652 | 0.6535 (`0.8801`) | 0.5818 / 0.5518 | 0.7044 / 0.7376 |
| `Expert_Music_Fusion` *(music-only)* | 0.2647 | 0.4427 | 0.6394 (`0.8583`) | 0.5281 / 0.5660 | 0.0210 / 0.2901 |
| `Expert_Music_MAEST_FT` *(music-only)* | 0.2466 | 0.4279 | 0.6254 (`0.8494`) | 0.5545 / 0.4800 | -0.0383 / 0.3365 |
| `Expert_Music_CLAP2M_42` *(music-only)* | 0.2814 | 0.3066 | 0.6028 (`0.8423`) | 0.4371 / 0.4507 | 0.1368 / 0.1250 |

### 4.3 Quadrant Derivation & Center Neutral Insight (`Cell 19`)
- Deriving quadrants directly from predicted `(Valence, Arousal)` at threshold `0.0` outperformed the direct 4-class head: **`Decoupled_MoE_Soft` reached `67.89%` Accuracy / `68.03%` Macro Recall** (`67.61% / 67.75%` for `Hard` vs. `65.92% / 65.98%` for `Direct_4Class_Head`).
- **`57.9%`** of `Instrumental_Music` test clips fall within `±0.15` of `Valence=0` or `Arousal=0` (vs. `15.4%` / `12.3%` for Soundscapes). Most quadrant misses are minor axis-border crossings (`Q1↔Q4`, `Q3↔Q4`) rather than opposite-emotion errors (`1%–9%`), motivating an optional center **Neutral / Balanced** display zone (`neutral_radius=0.12`) in [src/classifier/classifier.py](../src/classifier/classifier.py).

---

## 5. Production Resource & CPU Profiling (`Section 5`)

Measured in isolated CPU subprocesses on a `10s` test audio clip (`1,277.7 MB` / `1.25 GB` total downloaded Hub cache):

| Profile | Threads | Cold Load | Deployed Weights | Peak RAM | 1-Clip Latency (`10s`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`MAEST-Only MoE` (Local CPU)** | 32 | `1.187s` | `330.8 MB` | `1,305.1 MB` | **`0.145s`** |
| **`MAEST-Only MoE` (HF 2-vCPU)** | 2 | `1.059s` | `330.8 MB` | `1,275.1 MB` | **`0.407s`** |
| **`Full Decoupled_MoE` (Local CPU)** | 32 | `8.812s` | `949.6 MB` | `2,235.2 MB` | **`0.822s`** |
| **`Full Decoupled_MoE` (HF 2-vCPU)** | 2 | `9.486s` | `949.6 MB` | `2,205.5 MB` | **`1.816s`** |

- **Hosting Decision:** **Hugging Face Spaces Free CPU Basic (`16 GB` RAM, `50 GB` disk, `2` vCPU)** comfortably accommodates `Full Decoupled_MoE` (`2.21 GB` Peak RAM, `1.82s`/clip), leaving `~14 GB` RAM headroom for Week 3 music generation and the Week 4 app UI.

---

## 6. Replication Modules (`src/classifier/`)
- [prepare_dataset.py](../src/classifier/prepare_dataset.py) — Downloads `MERP` & `Emo-Soundscapes`, audits non-vocal/lyric purity, balances `611`/quadrant, and writes zero-leakage splits.
- [download_models.py](../src/classifier/download_models.py) — Downloads and tensor-verifies `Discogs-MAEST-10s`, `MERT-v1-95M`, and `CLAP2M-Emotion42`.
- [classifier.py](../src/classifier/classifier.py) — `EmotionClassifier` app loader supporting `save_bundle()`, `from_checkpoint()`, `mode="decoupled_moe"` vs. `mode="maest_only"`, and `predict_audio()`.
