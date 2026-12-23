# Emotionally Classified Music Generation

An end-to-end **transfer-learning** system that predicts continuous **Valence–Arousal (VA)** emotions from music audio and generates **5s–15s** raw audio clips conditioned on target emotions using pretrained open-source models with built-in audio encoders/decoders.

---

## Project Overview & Approach
1. **Continuous VA Dataset Curation (Week 1 — Done, Pivoted to Non-Vocal in Week 2):** Standardize continuous Valence–Arousal onto `[-1.0, 1.0]`, filter strictly to **non-vocal instrumental music + soundscapes** (**`DEAM` + `MERGE Balanced` + `MERP` + `Emo-Soundscapes`** → `3,791` ultra-pure clips), balance to **`2,444` clips** (`611`/quadrant across all `44` categories), and enforce zero-leakage track-grouped `70 / 15 / 15` splits.
2. **Emotion Classification & Domain-Routed MoE (Week 2 — Done):** Benchmark `Tiny_Mel_CNN`, `Discogs_MAEST_10s`, `MERT-v1-95M`, and `CLAP2M-Emotion42`, and combine specialized music & soundscape experts via **`Decoupled_MoE`** (`Valence R² = 0.6890`, `Arousal R² = 0.7500`).
3. **Pretrained Direct-Audio Generator Conditioning (Week 3):** Fine-tune/condition open-source music generation models with built-in neural audio codecs/vocoders for 5s–15s emotion-aligned audio synthesis under free-tier hosting constraints.
4. **Web Application & Deployment (Week 4):** Build and deploy an interactive UI (Hugging Face Spaces) for both audio emotion classification and emotion-conditioned music generation.

> Full 4-week roadmap: [`implementation.md`](implementation.md) | Running log of verified results: [`FINDINGS.md`](FINDINGS.md)

---

## Repository Guide
```text
├── configs/
│   └── default.yaml                   # Audio DSP, dataset paths, and label config
├── docs/
│   ├── WEEK1_DATASET_REPORT.md        # Week 1 dataset comparison, schema audit & DSP findings
│   └── WEEK2_CLASSIFIER_REPORT.md     # Week 2 non-vocal pivot, MoE benchmarks & profiling report
├── notebooks/
│   ├── week1_exploration.ipynb        # Executed Week 1 notebook with inline DSP/VA plots
│   └── week2_classifier.ipynb         # Non-vocal audit, balancing, Sec 3-5 benchmarks & Decoupled MoE
├── outputs/
│   ├── week1/                         # Week 1 spectrogram & VA PNG plots
│   └── week2/                         # Week 2 chart & table PNGs from week2_classifier.ipynb
├── src/
│   ├── preprocessing/
│   │   ├── inspect_datasets.py        # Audits audio counts, durations, CSV schemas & VA ranges
│   │   └── extract_spectrograms.py    # Audio segment loading, DSP & VA distribution plots
│   └── classifier/
│       ├── prepare_dataset.py         # Downloads MERP/Soundscapes, runs non-vocal/lyric audit & builds splits
│       ├── download_models.py         # Pre-downloads & verifies Discogs-MAEST, MERT-95M & CLAP2M-Emotion42
│       └── classifier.py              # App-ready Decoupled MoE / MAEST-Only emotion inference loader
├── FINDINGS.md                        # Central log of verified findings across Weeks 1–4
├── implementation.md                  # 4-week engineering plan & progress checklist
└── requirements.txt                   # Base Python dependencies
```

*(Large raw audio files in `data/` and generated plots/arrays in `outputs/` are excluded via `.gitignore`.)*

---

## Libraries & Tools Used
- **Deep Learning & Pretrained Audio Models:** `torch`, `torchaudio`, `transformers`, `open-clip-torch`, `maest-infer`
- **Audio DSP & Visualization:** `librosa`, `soundfile`, `scipy`, `matplotlib`, `ffmpeg`
- **Data, ML & Config:** `numpy`, `pandas`, `scikit-learn`, `pyyaml`, `tqdm`
- **Environment & Notebooks:** Python `3.11`, Conda, Jupyter Notebook

---

## Setup & Replication Guide

### 1. Clone the Repository
```bash
git clone -b saivashista-23 https://github.com/Ibrahim2750mi/Emotionally-Classified-Music-Generation.git
cd Emotionally-Classified-Music-Generation
```

### 2. Create Environment & Install Dependencies
Using Conda (recommended so `ffmpeg` is included automatically for `.mp3` decoding):
```bash
conda create -n emo-music python=3.11 ffmpeg -c conda-forge -y
conda activate emo-music
pip install -r requirements.txt

# Week 2 training, non-vocal filtering & app inference packages
pip install torch torchaudio transformers==4.47.1 huggingface-hub==0.27.1 maest-infer open-clip-torch hear21passt scikit-learn pyarrow requests
```

---

## Replicating Week 1 & Week 2 Step by Step

### Step 1 — Acquire Raw Datasets (`data/raw/`)
1. **Automatic download (`MERP` & `Emo-Soundscapes`):**
   ```bash
   python -m src.classifier.prepare_dataset --download
   ```
2. **Manual archives (download and extract locally before running filtering/splits):**
   - **DEAM** → `data/raw/deam/` ([CVML DEAM](https://cvml.unige.ch/databases/DEAM/))
   - **MERGE Balanced** → `data/raw/merge/` ([Zenodo Record 13939205](https://zenodo.org/records/13939205))
   - *(Week 1 exploration only)* **PMEmo** → `data/raw/pmemo/` ([HuiZhangDB/PMEmo](https://github.com/HuiZhangDB/PMEmo))

### Step 2 — Run Week 1 Inspection & DSP Sample *(Optional)*
```bash
python src/preprocessing/inspect_datasets.py
python src/preprocessing/extract_spectrograms.py --max-tracks 240
jupyter notebook notebooks/week1_exploration.ipynb
```

### Step 3 — Filter Non-Vocal Audio & Build Balanced Splits (`Week 2`)
Runs the two-stage purity filter (`PaSST + EfficientAT + HDEMUCS + Whisper`) to write `data/processed/week2_nonvocal_scores.csv` (`3,791` ultra-pure clips), then balances `611`/quadrant across all `44` categories and generates zero-leakage `70/15/15` splits (`data/processed/week2_balanced_clips.csv`):
```bash
# Full non-vocal audit + balancing + splits (GPU recommended for HDEMUCS/Whisper)
python -m src.classifier.prepare_dataset --audit-nonvocal --build-splits

# Or, if week2_nonvocal_scores.csv already exists, rebuild balanced splits only:
python -m src.classifier.prepare_dataset --build-splits
```

### Step 4 — Pre-Download All Week 2 Candidate Models
Downloads and verifies **`Discogs-MAEST-10s`**, **`MERT-v1-95M`**, and **`CLAP2M-Emotion42`** (`~1.25 GB` total hub cache):
```bash
python -m src.classifier.download_models
# Add --include-audit-models to also cache PaSST, EfficientAT, HDEMUCS & Whisper-base
```

### Step 5 — Run Week 2 Training, Evaluation & Resource Profiling
```bash
pip install jupyter ipykernel
jupyter notebook notebooks/week2_classifier.ipynb
```
- **Sections 1–2:** Non-vocal pool audit, balancing, and zero-leakage split verification.
- **Section 3:** Single-backbone benchmarks (`Tiny_Mel_CNN`, `Discogs_MAEST_10s`, `MERT Stage 1 & 2`).
- **Section 4:** Domain specialists (`CLAP2M-Emotion42`, `MAEST_FT`, `MERT_DSP`, `Fusion`), Audio Router, **`Decoupled_MoE`**, and `(V, A) -> Quadrant` metrics.
- **Section 5:** Standalone CPU inference latency, Peak RAM, and HF Spaces vs. Streamlit Cloud profiling.

### App Integration Loader (`src/classifier/classifier.py`)
Once a trained bundle is exported with `EmotionClassifier.save_bundle(...)`, the Week 4 app loads **`mode="decoupled_moe"`** (`1.82s`/clip, `2.21 GB` RAM on 2 vCPU) or **`mode="maest_only"`** (`0.41s`/clip, `1.28 GB` RAM on 2 vCPU):
```python
from src.classifier import EmotionClassifier

clf = EmotionClassifier.from_checkpoint("models/week2_classifier_bundle.pt", mode="decoupled_moe", device="cpu")
pred = clf.predict_audio("sample_10s.wav")  # returns valence, arousal, quadrant, display_label (with Neutral zone), p_music
```

---

## Key Findings Summary
- **Week 1 DSP & Exploration:** High-arousal tracks (**Q1/Q2**) show higher RMS loudness (`0.205–0.216` vs. `0.166–0.176`) and brighter spectral centroids (`2,116–2,490 Hz` vs. `1,682–1,721 Hz`) with broadband energy past `8 kHz`, while calm tracks (**Q4**) concentrate harmonic energy below `2 kHz`.
- **Week 2 Non-Vocal Curation & Splits:** Audited `16,053` `10s` candidates (`DEAM`, `MERGE`, `MERP`, `Emo-Soundscapes`), filtered out vocals/lyrics (`AudioSet + HDEMUCS + Whisper`) down to `3,791` ultra-pure clips, balanced to **`2,444` clips** (`611`/quadrant across all `44` categories), and saved zero-leakage track-grouped splits (`data/processed/week2_balanced_clips.csv`: `1,715` train / `374` val / `355` test).
- **Week 2 Classification (`Decoupled_MoE`):** An audio-routed (`99.72%` Test Acc) Mixture of Experts combining a music-only `RidgeCV` stacker (`MAEST FT`, `MERT+DSP`, `CLAP2M-Emotion42`, `Fusion`) with `Expert_Soundscapes_MAEST_MB` reached **`Valence R² = 0.6890`**, **`Arousal R² = 0.7500`** (`Music = 0.5890 / 0.5757`; `Soundscapes = 0.7805 / 0.8834`), and **`67.89%` / `68.03%`** VA-derived quadrant accuracy / macro recall (`Decoupled_MoE_Soft`).
- **Week 2 Deployment Footprint (CPU 2-vCPU Simulation):** `Full Decoupled_MoE` uses `1.25 GB` hub cache (`949.6 MB` deployed audio weights), **`2,205.5 MB` Peak RAM**, and **`1.816s`** per `10s` clip (`MAEST-Only MoE`: `1,275.1 MB` Peak RAM, `0.407s`/clip), fitting **Hugging Face Spaces Free CPU Basic (`16 GB` RAM)**.
- Full details: [`FINDINGS.md`](FINDINGS.md), [`docs/WEEK1_DATASET_REPORT.md`](docs/WEEK1_DATASET_REPORT.md), [`docs/WEEK2_CLASSIFIER_REPORT.md`](docs/WEEK2_CLASSIFIER_REPORT.md), and `outputs/week2/`.
