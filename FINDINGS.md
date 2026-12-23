# Project Findings & Engineering Decisions Log

A running log of verified dataset audits, preprocessing decisions, model benchmarks, and architectural insights across Weeks 1–4.

---

## Week 1 — Audio DSP & Continuous Valence–Arousal Dataset Exploration

### 1.1 Dataset Selection (DEAM + PMEmo)
- **DEAM (`data/raw/deam/`):** `1,802` `.mp3` clips/songs (`45.00s–45.34s`, `0` failed reads). Provides static `1–9` VA means (`0` NaNs) and `2 Hz` (`500 ms`) dynamic VA trajectories in `[-1, 1]` starting at `15,000 ms` (`15.0s`), yielding **`5,397`** 10s candidate clips (`15.0s+`, up to 3 clips/track).
- **PMEmo (`data/raw/pmemo/`):** `794` `.mp3` chorus clips (`12.08s–53.16s`, median `30.61s`, `0` failed reads). `767` unique `musicId`s have static & dynamic (`15.5s+`, `2 Hz`) annotations on `[0, 1]` (`Arousal`: `0.0875–0.9750`, median `0.6500`; `Valence`: `0.1250–0.9125`, median `0.6250`), yielding **`2,066`** 10s candidate clips (`27` unannotated MP3s are skipped automatically).
- **Unified VA Scale:** All annotations are normalized onto **`[-1.0, 1.0]`**, with `0.0` dividing Russell's four emotion quadrants (`Q1_Happy_Excited`, `Q2_Angry_Tense`, `Q3_Sad_Melancholic`, `Q4_Calm_Peaceful`).

### 1.2 DSP & Spectrogram Findings (`240`-Clip Balanced Exploration Sample)
From `notebooks/week1_exploration.ipynb` (`120` DEAM + `120` PMEmo, `60` per quadrant, `(128, 431)` Mel-spectrograms at `22,050 Hz`):

| Quadrant | Clips | Mean V | Mean A | Mean RMS | Mean Centroid (Hz) | Mean Bandwidth (Hz) | Mean ZCR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Q1: Happy / Excited** | 60 | +0.3312 | +0.4059 | 0.2051 | 2489.77 | 2557.38 | 0.1102 |
| **Q2: Angry / Tense** | 60 | -0.1644 | +0.2012 | 0.2157 | 2115.60 | 2226.32 | 0.0896 |
| **Q3: Sad / Melancholic** | 60 | -0.2282 | -0.2618 | 0.1755 | 1720.63 | 1989.90 | 0.0696 |
| **Q4: Calm / Peaceful** | 60 | +0.1449 | -0.1744 | 0.1661 | 1681.59 | 2081.50 | 0.0634 |

- **High-Arousal vs. Calm:** High-arousal audio (`pmemo #292`, `V=+0.72, A=+0.90`) shows dense `±1.0` waveform amplitude, strong transient bursts, and broadband energy past `8 kHz`; calm audio (`pmemo #419`, `V=-0.55, A=-0.82`) stays near `±0.2` with sparse harmonic lines below `2 kHz`.
- **Feature Separability:** Arousal tracks strongly with RMS loudness and spectral centroid, while positive valence (Q1 vs. Q2) increases spectral brightness and zero-crossing rate.

---

## Week 2 — Ultra-Pure Non-Vocal Curation, Representation Benchmarks & Domain-Routed MoE

All Week 2 dataset audits, model training, and evaluations below were executed in [week2_classifier.ipynb](notebooks/week2_classifier.ipynb) (`outputs/week2/*.png`).

### 2.1 Non-Vocal Pivot & Two-Stage Vocal/Lyric Audit (`16,053` → `3,791` Clips)
Because the Week 2 objective requires `10s` instrumental music + sound-type audio **with zero vocals or lyrics**:
- **Dataset Pool (`16,053` raw `10s` candidates across `6,296` tracks):** `DEAM` (`5,397` clips / `1,802` tracks), `MERGE Balanced` (`8,688` clips / `3,231` tracks), `amaai-lab/MERP` (`755` clips / `50` FMA tracks after removing `4` overlapping DEAM anchors), and `Emo-Soundscapes` (`1,213` `6s` clips crossfade-looped to `10s` across `1,213` clips). `PMEmo` was excluded from Week 2 training due to vocal content.
- **Two-Stage Audio Purity Filter:** Scored candidate clips using AudioSet vocal probabilities (`PaSST` + `EfficientAT_mn10_as`), followed by `HDEMUCS` vocal stem separation + `Whisper-base` lyric detection (`is_ultra_pure == True`), retaining **`3,791` ultra-pure clips** across **`1,899` unique tracks** (`DEAM: 2,020`, `MERGE: 921`, `Emo-Soundscapes: 443`, `MERP: 407`).

### 2.2 Category-Preserving Balancing (`2,444` Clips) & Zero-Leakage Splits (`70 / 15 / 15`)
- **Balanced Pool (`611` per quadrant = `2,444` clips):** Capped by `Q2_Angry_Tense` (`611`) using duplicate-song trimming first and round-robin `(dataset, primary_genre)` sampling, preserving all **`44 / 44`** genres and soundscape categories (`DEAM: 1,095`, `MERGE: 761`, `Emo-Soundscapes: 443`, `MERP: 145`).
- **Track-Grouped Splits (`data/processed/week2_balanced_clips.csv`):** Zero song overlap across splits (`1,861` unique tracks total):
  - **Train:** `1,715` clips (`1,307` tracks — `1,404` Music + `311` Soundscapes; `430` Q1 / `424` Q2 / `436` Q3 / `425` Q4)
  - **Val:** `374` clips (`281` tracks — `307` Music + `67` Soundscapes; `93` Q1 / `99` Q2 / `89` Q3 / `93` Q4)
  - **Test:** `355` clips (`273` tracks — `290` Music + `65` Soundscapes; `88` Q1 / `88` Q2 / `86` Q3 / `93` Q4)

### 2.3 Section 3 — Single-Backbone Non-Vocal Benchmark (`Test Split, n=355`)
Evaluated `5` architectures trained independently for Valence, Arousal, and 4-Quadrant classification:

| Model | Params (M) | Overall Val `R²` (`r`) | Overall Ar `R²` (`r`) | Quad Acc (`AUC`) | Music Val / Ar `R²` (`n=290`) | Sound Val / Ar `R²` (`n=65`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Discogs_MAEST_10s` (Frozen)** | 86.53 | **0.6411** (`0.8068`) | **0.6841** (`0.8272`) | **0.6366** (`0.8717`) | **0.4929** / 0.4439 | **0.7770** / **0.8688** |
| `MERT_Stage1_Attentive_DSP` | 94.88 | 0.5017 (`0.7100`) | 0.5171 (`0.7226`) | 0.5690 (`0.8320`) | 0.4396 / 0.4803 | 0.5581 / 0.5107 |
| `MERT_Stage2_Top2_Finetune` | 94.88 | 0.4828 (`0.6968`) | 0.5191 (`0.7239`) | 0.5859 (`0.8368`) | 0.4439 / 0.4833 | 0.5177 / 0.5118 |
| `MERT_Stage1_MARBLE_MeanPool` | 94.77 | 0.4757 (`0.6933`) | 0.4700 (`0.6895`) | 0.5859 (`0.8326`) | 0.4227 / 0.4465 | 0.5236 / 0.4480 |
| `Tiny_Mel_CNN` | 0.46 | 0.4062 (`0.6484`) | 0.4452 (`0.6683`) | 0.5803 (`0.8223`) | 0.4206 / **0.4915** | 0.3920 / 0.3603 |

- **Key Insight:** `Discogs_MAEST_10s` led overall primarily due to `Emo_Soundscapes` (`0.7770 / 0.8688`, aided by AudioSet-distilled `dist_token` + native `10s` 2D spectrogram attention). On pure `Instrumental_Music`, all models sat in `0.42–0.49 R²`, with `Tiny_Mel_CNN` and `MERT` outperforming frozen `MAEST` on music Arousal.

### 2.4 Section 4 — Domain Experts (`CLAP2M-Emotion42`, `MAEST`, `MERT`) & `Decoupled_MoE`
To lift `Instrumental_Music` without sacrificing `Emo_Soundscapes`, Section 4 introduced `MSE + (1 - CCC)` loss, `MAEST` multi-block `[4, 6, 8, 10]` + `blocks[5:7]` Patchout fine-tuning with Mixup, `laion/clap2m-music-emotion40-arousal-valence` (`152.8M`, zero DEAM overlap), and a zero-metadata Logistic **Audio Domain Router** (**`99.72%` Test Acc**, **`0.9998` AUC**):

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

- **`Decoupled_MoE` solved the multi-domain tradeoff:** Fitting a music-only `RidgeCV` stacker strictly on `music_va_idx` (`n=307`) and routing Soundscapes to `Expert_Soundscapes_MAEST_MB` via $p_{\text{music}}(x)$ raised `Instrumental_Music` to **`0.589` Valence / `0.576` Arousal `R²`** (`+0.096 / +0.132` over Section 3 `Discogs_MAEST_10s`) while retaining **`0.781 / 0.883`** on Soundscapes.

### 2.5 VA-Derived Quadrant Evaluation & Boundary Findings (`Cell 19`)
Mapping continuous `(Valence, Arousal)` predictions at `0.0` outperformed training a dedicated 4-class head:
- **`Decoupled_MoE_Soft` (`From_Pred_VA`):** **`67.89%` Accuracy**, **`68.03%` Macro Recall**, **`68.11%` Macro F1** overall (`66.21%` Music / `75.38%` Soundscapes, vs. `65.92%` Acc / `65.98%` Recall for `Direct_4Class_Head`).
- **`Decoupled_MoE_Hard` (`From_Pred_VA`):** **`67.61%` Accuracy**, **`67.75%` Macro Recall**, **`67.84%` Macro F1** (`Q1: 0.6932` recall, `Q2: 0.7500` recall / `0.8462` precision, `Q3: 0.6860` recall, `Q4: 0.5806` recall).
- **Borderline Concentration:** **`57.9%`** of `Instrumental_Music` test clips sit within `±0.15` of `Valence=0` or `Arousal=0` (vs. `15.4%` / `12.3%` for Soundscapes), explaining why most quadrant misses are small border crossings rather than opposite-quadrant errors (`1%–9%`) and motivating a center **Neutral** zone around `(0, 0)` in the downstream UI.

### 2.6 Production Resource & CPU Inference Profiling (`Section 5`)
Standalone clean-subprocess CPU profiling (`10s` test audio clip, `1` warmup + `3` timed runs):
- **Checkpoint Disk Footprint (`1,277.7 MB` / `1.25 GB` raw Hub cache):** `MAEST_10s_ckpt` (`327.8 MB`) + `MERT_95M_bin` (`360.1 MB`) + `CLAP2M_backbone_safetensors` (`582.8 MB`, includes unused text tower) + `CLAP2M_42heads_bf16` (`7.0 MB`). Deployed audio-only weights: **`949.6 MB`** (`Full Decoupled_MoE`) vs. **`330.8 MB`** (`MAEST-Only MoE`).

| Profile | Threads | Cold Load | Peak RAM | 1-Clip Latency (`10s`) | Stage Breakdown (`Audio+DSP / MAEST / MERT / CLAP2M`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`MAEST-Only MoE` (Local CPU)** | 32 | `1.187s` | **`1,305.1 MB`** | **`0.145s`** | `0.011s` / `0.135s` / — / — |
| **`MAEST-Only MoE` (HF 2-vCPU)** | 2 | `1.059s` | **`1,275.1 MB`** | **`0.407s`** | `0.010s` / `0.397s` / — / — |
| **`Full Decoupled_MoE` (Local CPU)** | 32 | `8.812s` | **`2,235.2 MB`** | **`0.822s`** | `0.056s` / `0.170s` / `0.437s` / `0.159s` |
| **`Full Decoupled_MoE` (HF 2-vCPU)** | 2 | `9.486s` | **`2,205.5 MB`** | **`1.816s`** | `0.056s` / `0.427s` / `1.004s` / `0.328s` |

- **Deployment Decision:** Both models exceed Streamlit Community Cloud's `~1 GB` RAM baseline, whereas **Hugging Face Spaces Free CPU Basic (`16 GB` RAM, `50 GB` disk, `2` vCPU)** easily accommodates **`Full Decoupled_MoE`** (`2.21 GB` Peak RAM = `~13.5%` of limit, `1.82s` per `10s` clip) with `~14 GB` RAM headroom remaining for the Week 3 music generator and UI.
