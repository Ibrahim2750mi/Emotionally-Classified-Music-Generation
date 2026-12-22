# Emotionally Classified Music Generation — Implementation Plan

## 1. Project Overview
This project builds an end-to-end **Emotionally Classified Music Generation** system using **transfer learning** over open-source pretrained models:
1. **Emotion Classification (Audio → Emotion):** Predict continuous **Valence–Arousal (VA)** scores from music audio (and map them to the four Russell emotion quadrants: *Happy/Excited*, *Angry/Tense*, *Calm/Peaceful*, *Sad/Melancholic*).
2. **Emotion-Conditioned Music Generation (Emotion → Raw Audio):** Generate **5s–15s** music clips conditioned on target Valence–Arousal emotions using **pretrained open-source generators with built-in neural audio encoders/decoders**, producing direct raw audio without building a waveform synthesizer from scratch.
3. **Interactive Web Application:** Provide a free-tier deployable web UI for both emotion classification and emotion-conditioned music generation.

---

## 2. Core Engineering Approach
1. **Dataset Discovery & Inspection:** Survey publicly available music emotion datasets with **continuous Valence–Arousal** labels, inspect audio/annotation quality, standardize VA scales, and document findings.
2. **Pretrained Model Selection:** Research top open-source pretrained models for (a) music representation/classification and (b) direct-audio music generation with built-in audio codecs/vocoders.
3. **Transfer Learning & Fine-Tuning:** Extract features and fine-tune selected models on local GPU hardware (**NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB VRAM**) to match continuous VA targets and 5s–15s generation requirements.
4. **Resource Benchmarking & Architecture Decision:** Measure RAM, CPU/GPU latency, and model footprint against free-tier hosting constraints (**Streamlit Community Cloud** vs. **Hugging Face Spaces**), then decide between serving **individual fine-tuned models** or an **ensemble model** built on top of them.
5. **Web App & Delivery:** Build, test, and deploy the evaluator-ready web interface with clean documentation and reproducible scripts.

---

## 3. Target Standards & Constraints
- **Emotion Representation:** Standardized continuous **Valence–Arousal (VA)** coordinates (normalized to a unified scale such as `[-1, 1]` or `[0, 1]`, plus derived 4-quadrant discrete labels for intuitive UI presets).
- **Generation Length:** **5s–15s** raw audio sequences via pretrained models with built-in audio encoders/decoders (codec/neural vocoder).
- **Training Compute:** Local **NVIDIA GeForce RTX 4060 (8 GB VRAM)** (using mixed precision / LoRA / frozen-backbone feature extraction where needed).
- **Deployment Target:** Free-tier web hosting (**Streamlit Community Cloud** ~1 GB baseline RAM CPU, and/or **Hugging Face Spaces** 16 GB RAM CPU Basic / ZeroGPU).

---

## 4. Weekly Roadmap & Checklists

### Week 1 — Continuous VA Dataset Discovery, DSP & Inspection
**Goal:** Identify the best continuous Valence–Arousal datasets, inspect them thoroughly, complete the DSP spectrogram-extraction milestone, and document findings.

- [x] **Dataset Research:** Survey open emotion-labeled music datasets that provide **continuous Valence–Arousal** annotations (e.g., DEAM, PMEmo, EmoMusic, and related candidates).
- [x] **Dataset Selection & Acquisition:** Select primary dataset(s) based on audio availability, continuous VA label quality, licensing, and suitability for transfer learning.
- [x] **Schema & Audio Inspection:** Inspect file formats, sample rates, clip durations, missing/NaN annotations, and dynamic vs. static VA label alignment.
- [x] **Label Standardization:** Define a unified continuous Valence–Arousal normalization scheme across selected dataset(s).
- [x] **Audio DSP & Visualization:** Compute STFT and Mel-spectrograms (`librosa`) and visualize spectral differences between high-arousal vs. calm tracks.
- [x] **Week 1 Milestone Script:** Build a script that converts dataset audio clips into Mel-spectrograms paired with standardized arousal–valence labels.
- [x] **Documentation:** Record dataset comparison, inspection statistics, and preprocessing decisions in a Week 1 findings document.

---

### Week 2 — Non-Vocal Curation, Representation Benchmarks & Domain-Routed MoE
**Goal:** Curate a strictly vocal-free, lyric-free `10s` music & soundscape dataset with balanced quadrants and zero-leakage splits, benchmark audio/music foundation models (`Discogs_MAEST_10s`, `MERT-v1-95M`, `Tiny_Mel_CNN`, `CLAP2M-Emotion42`), and build the best continuous Valence–Arousal + derived-quadrant predictor.

- [x] **Non-Vocal Dataset Curation & Anti-Leakage Splits:** Audited `16,053` candidates (`DEAM`, `MERGE`, `MERP`, `Emo-Soundscapes`), filtered to **`3,791` ultra-pure non-vocal clips** (`AudioSet + HDEMUCS + Whisper`), balanced to **`2,444` clips** (`611`/quadrant across all `44/44` categories), and wrote zero-leakage `70/15/15` splits (`data/processed/week2_balanced_clips.csv`).
- [x] **Single-Backbone Non-Vocal Benchmarks (Section 3):** Evaluated `Tiny_Mel_CNN`, `Discogs_MAEST_10s`, `MERT_Stage1_MARBLE_MeanPool`, `MERT_Stage1_Attentive_DSP`, and `MERT_Stage2_Top2_Finetune` across Overall, `Instrumental_Music`, and `Emo_Soundscapes`.
- [x] **Domain Specialists & `Decoupled_MoE` (Section 4):** Added `laion/clap2m-music-emotion40-arousal-valence`, `MAEST` multi-block `[4,6,8,10]` + `blocks[5:7]` Patchout FT + Mixup, `MSE + (1 - CCC)` loss, and a zero-metadata `Audio_Router` (`99.72%` Test Acc) driving `Decoupled_MoE_Hard` / `Soft` (`All Val/Ar R² = 0.6890 / 0.7500`, `Music = 0.5890 / 0.5757`, `Soundscapes = 0.7805 / 0.8834`).
- [x] **VA-Derived Quadrant Verification:** Verified `(Pred V, Pred A) -> Quadrant` accuracy/recall (`67.89% / 68.03%` Soft; `67.61% / 67.75%` Hard, outperforming the direct 4-class head `65.92%`) and quantified the `57.9%` neutral-border concentration in music clips.
- [x] **Resource Profiling:** Benchmarked standalone CPU cold load, disk footprint (`1,277.7 MB` raw hub cache / `949.6 MB` deployed weights vs. `330.8 MB` MAEST-Only), Peak RAM (`2,205.5 MB` Full `Decoupled_MoE` vs. `1,275.1 MB` MAEST-Only on 2 vCPU), and `10s`-clip CPU latency (`1.816s` Full vs. `0.407s` MAEST-Only on 2 vCPU) — confirming Hugging Face Spaces CPU Basic (`16 GB` RAM) suitability over Streamlit Cloud (`~1 GB`).
- [x] **Documentation & Visual Exports:** Exported Week 2 chart and table PNGs to `outputs/week2/` and logged verified results in `FINDINGS.md`.

---

### Week 3 — Pretrained Music Generator Fine-Tuning & Model Architecture Choice
**Goal:** Select and fine-tune/condition an open-source pretrained direct-audio music generator (5s–15s), validate emotional alignment, and finalize the individual vs. ensemble architecture.

- [ ] **Generator Survey:** Research open-source pretrained music generation models with built-in audio encoders/decoders that fit 8 GB VRAM (e.g., MusicGen-small, AudioLDM / MusicLDM, Riffusion, etc.).
- [ ] **Emotion Conditioning & Fine-Tuning:** Adapt/fine-tune the selected generator(s) to condition 5s–15s raw audio synthesis on continuous Valence–Arousal (and/or emotion prompts derived from VA).
- [ ] **Closed-Loop Evaluation:** Run the Week 2 emotion classifier on generated 5s–15s clips to verify emotional alignment alongside audio quality checks.
- [ ] **Resource Availability Check:** Benchmark combined classifier + generator memory and runtime on **Streamlit Community Cloud** vs. **Hugging Face Spaces** free tiers.
- [ ] **Architecture Decision Gate:** Decide whether to deploy **individual fine-tuned models** or an **ensemble model** built on top of the fine-tuned classifiers/generators.
- [ ] **Documentation:** Record generator benchmarks, audio evaluation results, and the final deployment architecture decision.

---

### Week 4 — Web Interface, Deployment & Final Deliverables
**Goal:** Build and deploy an intuitive, reliable web application and finalize all evaluator deliverables.

- [ ] **UI Design:** Design the web interface with:
  - Emotion-conditioned music generator (2D Valence–Arousal pad + emotion presets + duration selector `5s–15s` + audio playback/download).
  - Music emotion classifier (audio upload/sample → predicted Valence/Arousal, emotion quadrant, and spectrogram/VA plot).
- [ ] **Backend Optimization:** Implement model caching, lazy loading, and memory safeguards for free-tier stability.
- [ ] **Testing & Verification:** End-to-end tests for audio preprocessing, classification, generation, and edge cases.
- [ ] **Deployment:** Deploy the working application (Streamlit Community Cloud and/or Hugging Face Spaces) and verify live execution.
- [ ] **Final Deliverables:** Update `README.md` and documentation with setup instructions, architecture overview, results summary, and live app link.

---

## 5. Planned Repository Layout
```text
├── configs/              # Dataset, DSP, training, and inference configs
├── docs/                 # Weekly inspection, experiment, and architecture reports
├── src/
│   ├── preprocessing/    # Dataset inspection, VA standardization, Mel-spectrogram extraction
│   ├── classification/   # Pretrained encoder feature extraction & VA classifier fine-tuning
│   ├── generation/       # Pretrained direct-audio generator conditioning & fine-tuning
│   └── evaluation/       # Metrics, plots, and closed-loop VA verification
├── app/                  # Web interface (Streamlit / HF Spaces)
├── tests/                # Unit and pipeline verification tests
├── FINDINGS.md           # Running log of verified findings across Weeks 1–4
├── implementation.md     # Project roadmap & weekly checklist (this file)
└── requirements.txt      # Python dependencies
```
