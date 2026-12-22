# Week 1 — Continuous Valence–Arousal Dataset Research & Inspection Report

## 1. Objective
Identify and inspect diverse, open-access, real-human music emotion datasets with **continuous Valence–Arousal (VA)** annotations so that:
- The **emotion classifier** (Week 2) generalizes across varied genres, instrumentation, and vocal vs. instrumental music.
- The **music generator** (Week 3) can be fine-tuned on diverse, real musical clips (5s–15s) conditioned on continuous VA.

---

## 2. Dataset Comparison & Selection

### Selected Core Datasets (5,801 Real Music Tracks Combined)

| Dataset | Size | Audio Diversity | VA Label Format | Audio Access & License |
| :--- | :--- | :--- | :--- | :--- |
| **DEAM** *(MediaEval)* | 1,802 tracks (~45s clips + full songs) | Multi-genre royalty-free music (rock, pop, electronic, jazz, classical, country, world; vocal & instrumental) from FMA, Jamendo, MedleyDB | Static (`1–9` scale) + Dynamic (`2 Hz` from `15.0s` onward, `[-1, 1]`) | Public ([CVML](https://cvml.unige.ch/databases/DEAM/) / Kaggle); CC BY-NC |
| **PMEmo** *(Zhejiang Univ.)* | 794 chorus clips (~45s MP3) | Mainstream chart pop & OSTs (Billboard Hot 100, iTunes Top 100, UK Top 40; vocal-heavy) | Static + Dynamic (`2 Hz` / `0.5s`) VA on `[0, 1]` | Hosted via [HuiZhangDB/PMEmo](https://github.com/HuiZhangDB/PMEmo) |
| **MERGE Balanced** *(CISUC)* | 3,232 tracks (30s excerpts) | Multi-genre commercial catalog across `81` AllMusic primary genres (Pop/Rock, Electronic, Country, Jazz, Blues, Rap, Classical, etc.), evenly split across Q1–Q4 (`808`/quadrant) | Continuous `av_values` (`[0, 1]`) + Quadrant labels (`Q1–Q4`) | Public ([Zenodo DOI: 10.5281/zenodo.13939205](https://zenodo.org/records/13939205)); CC BY-NC 4.0 |

**Why DEAM + PMEmo + MERGE Balanced are the strongest open-access trio:**
- **Complementary diversity:** DEAM covers diverse indie/royalty-free genres, PMEmo covers modern mainstream vocal pop & OST choruses, and MERGE Balanced adds commercial tracks across `81` genres evenly spanning all 4 VA quadrants (fixing Q2/Q4 scarcity observed in DEAM + PMEmo alone).
- **Scale & Balance:** Together they provide **5,801 unique real tracks** (**16,151** raw 10s labeled candidate clips, balanced cleanly to **11,980** clips at `2,995` per quadrant while preserving all `81` MERGE genres and `5,800` valid songs). See [FINDINGS.md](../FINDINGS.md) for the full Week 1–2 audit.

### Other Datasets Evaluated & Excluded
- **EmoMusic (1000 Songs):** Already subsumed into DEAM (using both separately duplicates tracks).
- **AMG1608 (1,608 clips), CH818 (818 clips), PSIC3839 (3,839 songs), Soundtracks (Eerola & Vuoskoski):** Continuous VA annotations exist, but raw commercial MP3 audio is copyright-restricted and not publicly downloadable in bulk.
- **Emotify / Emotify+ (400 tracks), EMOPIA (1,078 clips), MTG-Jamendo (55,000 tracks), MER500 (500 clips), 13-Dimensions (~1,840 clips):** Provide categorical emotion tags, quadrants, or multi-class labels rather than native continuous Valence–Arousal coordinates.
- **MusAV (2,092 previews):** Uses relative pairwise preferences rather than continuous per-track VA scores.
- **VGMIDI (204 tracks):** Symbolic MIDI (video game piano only), not raw audio.
- **Emo-Soundscapes (1,213 clips):** Environmental soundscapes rather than music.

---

## 3. Standardization & DSP Configuration
All three datasets are normalized onto a **unified continuous Valence–Arousal range `[-1.0, 1.0]`**:
- **DEAM static (`1–9`):** Mapped via $(x - 5.0) / 4.0$; dynamic (`15s+`) used directly in `[-1, 1]`.
- **PMEmo & MERGE (`[0, 1]`):** Auto-normalized via $2x - 1$ to `[-1, 1]`.
- **Audio DSP (`configs/default.yaml`):** `22,050 Hz` mono, `10.0s` clip windows (up to `3` clips/track), `n_fft=2048`, `hop_length=512`, `n_mels=128`, `fmin=20 Hz`, `fmax=11,025 Hz`, `top_db=80.0`.

---

## 4. Empirical Inspection Findings (Verified Locally)
Executed via [inspect_datasets.py](../src/preprocessing/inspect_datasets.py), [extract_spectrograms.py](../src/preprocessing/extract_spectrograms.py), and [notebooks/week1_exploration.ipynb](../notebooks/week1_exploration.ipynb):

### 4.1 Raw Dataset Inspection
- **DEAM (`data/raw/deam/`):**
  - **Audio:** `1,802` `.mp3` files (`0` failed reads in sampled audit; durations `45.00s – 45.34s`, median `45.02s`).
  - **Dynamic Annotations (`arousal.csv`, `valence.csv`):** `1,802` songs, `2 Hz` (`500 ms`) ratings starting at `15,000 ms` (`15.0s`) on a native `[-1, 1]` scale.
  - **Static Annotations:** `1,744` songs (`1–2000`, `0` NaNs, `1–9` scale: valence `[1.60, 8.40]`, arousal `[1.60, 8.10]`, median `4.90`) + `58` songs (`2000–2058`).
  - **Candidate 10s Clips (`15.0s+`, up to 3/track):** **`5,397` clips**.
- **PMEmo (`data/raw/pmemo/`):**
  - **Audio:** `794` `.mp3` chorus files (`0` failed reads in sampled audit; durations `12.08s – 53.16s`, median `30.61s`).
  - **Annotations (`static_annotations.csv`, `dynamic_annotations.csv`):** `767` unique annotated `musicId`s (`0` NaNs; `27` unannotated MP3s are automatically skipped). Native `[0, 1]` scale (`Arousal`: `0.0875 – 0.9750`, median `0.6500`; `Valence`: `0.1250 – 0.9125`, median `0.6250`), normalized to `[-1, 1]`. Dynamic annotations start at `15.5s` (`2 Hz`), while static annotations cover all `767` choruses including shorter `<25s` tracks.
  - **Candidate 10s Clips (up to 3/track):** **`2,066` clips**.
- **Combined Week 1 Pool (DEAM + PMEmo):** **`7,463` labeled 10s candidate audio clips** across `2,569` annotated tracks.
- **Expanded Balanced Pool (+ MERGE Audio Balanced, audited in Week 2):** Adding `3,232` MERGE tracks (`8,688` 10s clips across `81` primary genres; `Arousal` `[0.025, 0.975]`, `Valence` `[0.0, 0.975]`) brings the full pool to **`16,151` clips**, which is balanced cleanly to **`11,980` clips (`2,995` per quadrant)** in [FINDINGS.md](../FINDINGS.md).

### 4.2 Balanced Week 1 Spectrogram Extraction (`240` Clips)
- Extracted **`240` balanced 10.0s clips** (`120` DEAM + `120` PMEmo; `30` clips per `(dataset, quadrant)` cell = `60` clips per emotion quadrant), each saved as a `(128, 431)` log-Mel spectrogram paired with standardized `[-1, 1]` Valence–Arousal labels in `data/processed/week1_sample_metadata.csv`.

| Emotion Quadrant | Clips | Mean Valence | Mean Arousal | Mean RMS Energy | Mean Spectral Centroid (Hz) | Mean Spectral Bandwidth (Hz) | Mean ZCR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Q1: Happy / Excited** | 60 | +0.3312 | +0.4059 | 0.2051 | 2489.77 | 2557.38 | 0.1102 |
| **Q2: Angry / Tense** | 60 | -0.1644 | +0.2012 | 0.2157 | 2115.60 | 2226.32 | 0.0896 |
| **Q3: Sad / Melancholic** | 60 | -0.2282 | -0.2618 | 0.1755 | 1720.63 | 1989.90 | 0.0696 |
| **Q4: Calm / Peaceful** | 60 | +0.1449 | -0.1744 | 0.1661 | 1681.59 | 2081.50 | 0.0634 |

### 4.3 Spectral & Visual Observations (`outputs/week1/`)
- **High-Arousal vs. Calm (`high_arousal_vs_calm_spectrograms.png`):**
  - High-arousal example (`pmemo #292`, `V=+0.72, A=+0.90`) exhibits dense, sustained waveform amplitude reaching `±1.0`, strong vertical transient/percussive energy, and broadband spectral power extending past `8 kHz`.
  - Calm/low-arousal example (`pmemo #419`, `V=-0.55, A=-0.82`) exhibits lower waveform amplitude (`~±0.2`), clear dynamic breathing room, and sparse horizontal harmonic contours concentrated mostly below `2 kHz`.
- **Arousal & Valence Acoustic Separability (`quadrant_spectral_comparison.png` & `va_distribution.png`):**
  - **Arousal correlates strongly with loudness and high-frequency energy:** Q1/Q2 mean RMS (`0.205–0.216`) and Spectral Centroid (`2,116–2,490 Hz`) are substantially higher than Q3/Q4 (`RMS 0.166–0.176`, `Centroid 1,682–1,721 Hz`).
  - **Valence separates brightness & bandwidth within high/low arousal:** Happy/Excited tracks (Q1) show the highest spectral brightness (`2,490 Hz` centroid, `2,557 Hz` bandwidth, `0.110` ZCR) compared to Angry/Tense (Q2) or Sad/Melancholic (Q3).
  - **Cross-dataset complementarity:** PMEmo expands coverage into higher-energy pop choruses (`A` up to `+0.90`, `V` up to `+0.72`), complementing DEAM's broad mid-range instrumental and multi-genre coverage.
