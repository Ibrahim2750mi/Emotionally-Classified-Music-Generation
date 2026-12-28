# Emotionally Classified Music Generation

Learning musical emotion from audio and MIDI to build an emotion-conditioned piano generation system.

**Sohan023 Â· IIT Roorkee Tinkering Lab Winter Project 2026**

The project recognises musical emotion from recordings and symbolic piano performances. The current system scores candidates and estimates valence and arousal. Emotion-conditioned generation is planned.

| Week | Milestone | Status |
| --- | --- | --- |
| 1 | Audio DSP and emotion dataset exploration | Complete |
| 2 | Audio and symbolic emotion recognition | Complete |
| 3 | Emotion-conditioned piano generation | Planned |
| 4 | Audio synthesis, interactive demonstration and video | Planned |

## Emotion representation

Russell's circumplex describes emotion along valence and arousal. The classifier uses the signs of these continuous values.

| Quadrant | Label | Valence | Arousal |
| --- | --- | --- | --- |
| Q1 | Happy | Positive | High |
| Q2 | Angry | Negative | High |
| Q3 | Sad | Negative | Low |
| Q4 | Calm | Positive | Low |

Zero is assigned to the positive side. These categories simplify subjective annotations.

```mermaid
flowchart LR
    A[Audio] --> B[Preprocessing]
    B --> C[Acoustic and musical features]
    C --> D[Audio classification and V/A regression]
    E[MIDI] --> F[REMI and symbolic features]
    F --> G[MIDI emotion recognition]
    D --> H[Candidate scoring]
    G --> H
    H -.-> I[Planned generation evaluation]
```

## Data and processing

[DEAM](https://cvml.unige.ch/databases/DEAM/) provides dynamic valence and arousal annotations for audio. This project uses 1,802 songs and 6,460 labelled 10-second windows. [EMOPIA 2.2](https://zenodo.org/records/5257995) provides 1,071 usable piano MIDI clips, split into 749 training, 159 validation and 163 test clips. The MIDI test contains 47 songs.

Week 1 decodes audio to float, averages channels and resamples to 16 kHz. It aligns complete windows to paired half-second annotations and computes 64-band log-Mel spectrograms using a 1,024-point Hann STFT and 256-sample hop. Song-level splits keep windows from one recording together. Amplitude is preserved without per-recording peak normalisation.

![Training high-arousal and calm comparison](docs/figures/week1/arousal_comparison.png)

The examples use deterministic median-based selection from training windows and share scales. Their spectral differences describe these recordings alone. [Preprocessing details](docs/preprocessing.md)

## Recognition

The official spectrogram CNN predicts continuous valence and arousal using a compact 26,998-parameter network. The training entry point reconstructs the data orchestration around the recovered training loop. The historical checkpoint is unavailable, so its reported scores come from stored predictions. The new CLI has passed synthetic and small development-data smoke checks.

The audio classifier averages CatBoost probabilities from 309-dimensional acoustic and musical features and a 709-dimensional view that adds frozen MusiCNN embeddings. A kernel ridge head supplies fast continuous estimates. The separate MERT and ridge regressor adds pretrained MERT features for valence and arousal.

The MIDI ensemble averages a handcrafted-feature logistic classifier and three augmented BiGRU models over REMI tokens. Predictions and candidate rankings use the same four emotion labels. Evaluation keeps songs and identified duplicate groups together.

| Model and partition | Accuracy | Macro F1 | Balanced accuracy |
| --- | ---: | ---: | ---: |
| CNN, historical audio test | 51.30% | 0.3715 | 0.3708 |
| CatBoost, development grouped OOF | 61.91% | 0.5049 | 0.5024 |
| CatBoost, deployed historical audio test | 58.78% | 0.4641 | 0.4642 |
| CatBoost, development refit historical test | 57.86% | 0.4703 | 0.4670 |
| MIDI fusion, validation | 71.70% | 0.7117 | — |
| MIDI fusion, independent test | 69.33% | 0.6931 | 0.6905 |

MERT and ridge achieved historical audio test RÂ² of 0.314 for valence and 0.653 for arousal. DEAM's historical test was previously used in earlier modules. The independent MIDI result applies to symbolic piano clips. [Detailed aggregate results](docs/recognition_results.json) and [methodology](docs/emotion_recognition.md)

![Audio and MIDI confusion matrices](docs/figures/week2/confusion.png)

![Historical CNN training curve](docs/figures/week2/cnn_training_curve.png)

![Training-only feature correlations](docs/figures/week2/feature_emotion_correlation.png)

The correlation analysis covers 100 training songs and 332 windows. It is exploratory.

## Install and verify

Use Python 3.11 from the repository root.

```powershell
git clone --branch week-2-emotion-recognition https://github.com/Sohan023/Emotionally-Classified-Music-Generation.git
Set-Location Emotionally-Classified-Music-Generation
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.audio.cnn_baseline_training --smoke --device cpu
```

The synthetic checks work without datasets or trained bundles. Asset-dependent tests skip when local assets are absent. [Setup and training](docs/setup.md) covers official downloads, model preparation and GPU options. Trained bundles and pretrained weights are excluded from Git.

## Use the trained system

After preparing the assets and bundles described in the setup guide, run

```powershell
python -m src.interfaces audio recording.wav
python -m src.interfaces va recording.wav
python -m src.interfaces midi piece.mid
python -m src.interfaces rank --target calm a.mid b.mid
```

The selected audio classifier was checked on one development recording. Five seconds produced a padded window with `sad`, V=0.0305 and A=0.0074. Ten seconds produced `calm`, V=0.0864 and A=âˆ’0.0029. Fifteen seconds produced `calm` across two windows, V=0.1056 and A=âˆ’0.0041. The corresponding winning probabilities were 0.7391, 0.5869 and 0.4756. A validation MIDI example scored happy with probability 0.7355. The cached MERT regressor returned V=0.0309 and A=−0.0967 for the five-second audio example. These audio class results use the CatBoost and kernel ridge bundle. The `va` command defaults to the separate MERT regressor.

## Repository guide

| Path | Purpose |
| --- | --- |
| `src/preprocessing/` | Audio and MIDI preparation |
| `src/audio/` | Spectrogram CNN, features, audio models and evaluation |
| `src/symbolic/` | MIDI tokenisation, features, models and ranking |
| `src/interfaces.py` | Prediction and candidate scoring CLI |
| `configs/` | Preprocessing and selected model recipes |
| `scripts/` | Setup, verification and figure reproduction |
| `tests/` | Unit and integration checks |
| `notebooks/` | Training-only dataset exploration |
| `docs/` | Methods, results and setup |

## Limitations and next steps

Valence is harder to predict than arousal in DEAM. Recorded music and rendered piano differ in timbre and recording conditions, so cross-domain scores need separate interpretation. The historical CNN weights were removed during earlier cleanup and cannot be independently rescored. MERT and MusiCNN require external assets with their own terms.

Week 3 will explore an emotion-conditioned Transformer for piano continuation. An interactive application and audio rendering remain planned.

## References

[Russell's circumplex model](https://doi.org/10.1037/h0077714), [DEAM](https://cvml.unige.ch/databases/DEAM/), [EMOPIA](https://github.com/annahung31/EMOPIA), [MusiCNN and Essentia models](https://essentia.upf.edu/models.html), and [MERT](https://huggingface.co/m-a-p/MERT-v1-95M). The source is distributed under the upstream [GPL-3.0 license](LICENSE). Dataset and model terms apply separately.
