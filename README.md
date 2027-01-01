# Emotionally Classified Music Generation

## 1. Introduction

This project explores AI-based music generation conditioned on emotional characteristics.

It uses the arousal-valence (AV) framework to represent emotion through two dimensions:

- **Arousal:** the intensity or energy of an emotion.
- **Valence:** the positivity or negativity of an emotion.

The system generates approximately 10-second MIDI compositions and can render them as WAV audio.

## 2. Development Approach

The project evolved through several experiments:

1. **DEAM-based emotion classification:** A CNN was trained on mel-spectrogram features. Cross-dataset evaluation showed that the learned representations did not transfer reliably to EMOPIA.
2. **EMOPIA emotion classification:** A four-category classifier was explored, but confusion between sad and relaxed samples remained.
3. **Piano-roll-based generation:** A conditional generation approach was tested, but it produced excessively dense simultaneous notes.
4. **Beat-aligned sequence generation:** An AV-conditioned LSTM was evaluated, but its conditioning effect was weak.
5. **Event-based generation:** The project moved to MIDI note-event modelling, which provides a more structured representation of musical sequences.

The current implementation is based on the event-based AV-conditioned generation approach.

## 3. Dataset

The project uses the EMOPIA dataset.

The processed collection contains:

- 1,071 usable MIDI compositions.
- 387 distinct YouTube source IDs.
- Four emotional categories:

| Category | Number of compositions |
|---|---:|
| Happy | 246 |
| Angry | 263 |
| Sad | 253 |
| Relaxed | 309 |

The dataset is split by source YouTube ID to reduce the risk of source-level data leakage.

The training, validation and test split contains 759, 151 and 161 compositions respectively.

No source-group overlap was found between these splits.

## 4. Emotion Representation

The model uses approximate arousal-valence anchors for the four EMOPIA categories.

| Emotion | Arousal | Valence |
|---|---:|---:|
| Happy | 0.8 | 0.8 |
| Angry | 0.8 | -0.8 |
| Sad | -0.8 | -0.8 |
| Relaxed | -0.8 | 0.8 |

These values are approximate category anchors, not continuous ground-truth annotations for every generated composition.

## 5. Current Generation Model

The current implementation uses an event-based LSTM model.

Instead of representing music as a piano-roll matrix, it models sequences of MIDI note events.

Each event represents:

- Pitch
- Onset gap
- Note duration
- Velocity

The model receives two numerical conditioning inputs (arousal and valence), along with a learned embedding for the four emotional categories.

The current generation configuration uses:

- Two LSTM layers
- Hidden size: 256
- Generation tempo: 120 BPM
- Approximate duration: 10 seconds

The system supports four preset moods and numerical arousal-valence conditioning.

## 6. Training Results

The current V3 training run produced the following results:

| Metric | Result |
|---|---:|
| Best epoch | 51 |
| Best validation loss | 8.6172 |
| Test loss | 8.4590 |
| Training samples | 759 |
| Validation samples | 151 |
| Test samples | 161 |
| Source-group overlap | None |

**Note:** The reported losses are sequence-model training/evaluation losses. They should not be interpreted as emotion-classification accuracy or proof of perceptual emotional correctness.

## 7. Repository Structure

```text
Emotionally-Classified-Music-Generation/
│
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
│
├── scripts/
│   ├── prepare_emopia_features.py
│   ├── train_event_av_generator_v3.py
│   ├── generate_music_on_demand_v3.py
│   └── evaluate_v3_generations.py
│
├── models/
│   └── event_av_v3/
│       ├── training_summary.json
│       ├── generation_summary.json
│       ├── split_metadata.csv
│       └── training_history.csv
│
└── results/
    └── v3_generation_evaluation.csv

## 8. Installation

Clone the repository and enter the project directory:

```bash
git clone --branch implementation-v1 https://github.com/aadityabishnoi890-creator/Emotionally-Classified-Music-Generation.git
cd Emotionally-Classified-Music-Generation
```

Create and activate a Python virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required Python packages:

```bash
pip install -r requirements.txt
```

The current implementation has been tested with Python 3.14.8 and PyTorch 2.15.0 on an Apple Silicon Mac with MPS acceleration.

## 9. Dataset Preparation

This project uses the EMOPIA 2.2 dataset.

1. Obtain the dataset from its official distribution.
2. Place the dataset files under the following directory:

```text
data/
└── emopia/
    └── EMOPIA_2.2/
```

3. Run the feature preparation script:

```bash
python scripts/prepare_emopia_features.py
```

The script prepares the musical features used by the generation model and saves:

```text
data/emopia_features.csv
```

The raw dataset and derived feature files are not included in this repository. Users must obtain and prepare the dataset locally.

## 10. Model Training

After preparing the dataset and feature file, run:

```bash
python scripts/train_event_av_generator_v3.py
```

The training script creates the model checkpoint and training metadata under:

```text
models/event_av_v3/
```

Important outputs include:

- `best_emotion_event_lstm_v3.pth` — trained model checkpoint.
- `training_summary.json` — training configuration and summary.
- `training_history.csv` — training and validation history.
- `split_metadata.csv` — dataset split information.

The trained checkpoint is excluded from Git because of its size. A new user must train the model locally or obtain a compatible checkpoint separately before generating music.

## 11. Music Generation

Activate the virtual environment and run the generation script.

Generate music using a preset emotion:

```bash
python scripts/generate_music_on_demand_v3.py --mood happy
```

The available preset moods are:

- `happy`
- `angry`
- `sad`
- `relaxed`

Additional generation options include:

```bash
python scripts/generate_music_on_demand_v3.py --mood angry --seed 42 --temperature 0.9
```

The model also accepts numerical arousal and valence inputs:

```bash
python scripts/generate_music_on_demand_v3.py --arousal 0.6 --valence -0.4
```

The generated MIDI and WAV files are saved under:

```text
generated_midi/on_demand_v3/
generated_audio/on_demand_v3/
```

Generated compositions are approximately 10 seconds long.

### Audio Rendering

MIDI generation does not require an external SoundFont. WAV rendering uses FluidSynth and a compatible SoundFont.

The current configuration expects the SoundFont at:

```text
~/soundfonts/GeneralUser_GS.sf2
```

If audio-rendering dependencies or the SoundFont are unavailable, MIDI output can still be generated, but WAV rendering may not be available.

## 12. Generation Evaluation

After generating MIDI compositions, run:

```bash
python scripts/evaluate_v3_generations.py
```

The evaluation script analyses generated MIDI compositions and saves:

```text
generated_midi/on_demand_v3/v3_generation_evaluation.csv

The reported sequence-model losses and MIDI-derived statistics should not be interpreted as human-perception scores. Assessing whether listeners perceive the intended emotion requires a separate perceptual evaluation.

## 13. Reproducibility and Limitations

- The four arousal-valence values are approximate anchors derived from EMOPIA's categorical emotion labels.
- The model has not been established as a fully calibrated continuous arousal-valence generator.
- Training and evaluation losses measure sequence modelling performance, not emotional accuracy.
- Generated music should be evaluated through listening tests and, where possible, structured human feedback.
- Results may vary with random seeds, hardware and software versions.

## 14. Licensing and Dataset Attribution

The software in this repository is distributed under the license specified in `LICENSE`.

The EMOPIA dataset is a separate resource and is subject to its own licensing and attribution requirements. Users must obtain the dataset from its official distribution and follow its terms of use.

The dataset and generated working files are not redistributed through this repository.
