# Emotionally Classified Music Generation

Emotion-conditioned music generation using audio signal processing, machine learning and symbolic music modelling.

**Contributor:** [Sohan023](https://github.com/Sohan023) · IIT Roorkee Tinkering Lab Winter Project

Music emotion is subjective and changes over time. This project represents emotion using continuous valence (negative to positive) and arousal (low to high), with four quadrants: happy (+,+), angry (−,+), sad (−,−), calm (+,−). Zero belongs to the positive side. These labels are operational categories, not universal judgements.

The intended system will recognise emotion and later generate and rank symbolic music for a requested emotion. **This branch completes Week 1 preprocessing and exploration; recognition and generation are future work here.**

| Milestone | Scope | Status in this branch |
| --- | --- | --- |
| Week 1 | Digital audio, STFT, Mel features and emotion labels | Implemented and verified |
| Week 2 | Spectrogram CNN and emotion recognition | Next |
| Later weeks | Emotion-conditioned generation, rendering and evaluation | Planned |

## Data and signal processing

[DEAM](https://cvml.unige.ch/databases/DEAM/) supplies music recordings and dynamic valence/arousal annotations. [EMOPIA 2.2](https://zenodo.org/records/5257995) supplies emotion-labelled piano MIDI. Download through their official pages and follow the dataset terms; source recordings and archives are not redistributed here.

| DEAM partition | Songs | Labelled 10-second windows |
| --- | ---: | ---: |
| Training | 1,442 | 5,132 |
| Validation | 180 | 673 |
| Historical test | 180 | 655 |
| Total | 1,802 | 6,460 |

The pipeline also prepares 1,071 EMOPIA MIDI clips. Its initial song split is a preprocessing output, not a claim about later recognition evaluation.

```mermaid
flowchart LR
    A[Audio archive] --> B[Float decoding · mono · 16 kHz]
    B --> C[Aligned 10-second windows]
    D[Paired 2 Hz annotations] --> C
    C --> E[Hann STFT · power]
    E --> F[64 Mel bands · log power]
    F --> G[Keyed features and label manifest]
```

Audio is decoded to floating-point amplitude, channels are averaged, and polyphase resampling preserves timing. There is **no per-recording peak or loudness normalisation**: the original energy differences are retained. STFT uses a 1,024-sample Hann window and 256-sample hop. Squared magnitudes are normalised by the squared window sum, mapped through 64 HTK Mel filters, floored at 1e-10, and converted to decibels. Output shape is **64 × 622 float32** per window.

Windows begin at the first paired annotation timestamp and require all 20 half-second ratings on both axes. Labels are their arithmetic means. Incomplete or effectively silent windows are excluded; no silence trimming or speculative annotation time shift is applied. Song-level seeded 80/10/10 assignment keeps all windows of a recording together. See [processing details](docs/preprocessing.md).

## Training-only exploration

![Training quadrant, emotion and duration distributions](docs/figures/week1/distribution.png)

The duration plot counts recordings once; quadrant and valence/arousal plots count windows. Long recordings can therefore influence the window distribution more strongly.

![High-arousal and calm comparison](docs/figures/week1/arousal_comparison.png)

Both examples are genuine training windows. Selection uses the nearest window to the coordinate-wise median within (1) positive-arousal windows and (2) positive-valence, negative-arousal windows, with a stable feature-key tie break. [Selection records](docs/figures/week1/examples.json) contain the exact labels and timestamps.

The positive-arousal example shows stronger broadband energy and more pronounced repeated transients; the calm example concentrates more energy at lower frequencies. This is a comparison of two recordings, not evidence that these patterns universally determine emotion. Durations, waveform limits, frequency ranges and within-row colour scales are shared.

## Reproduce Week 1

Python 3.11 is the supported environment. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
```

Place the official downloads at:

```text
data/raw/DEAM_audio.zip
data/raw/DEAM_Annotations.zip
data/raw/EMOPIA_2.2.zip
```

Then run:

```powershell
python -m src.preprocessing.prepare_dataset
python -m scripts.visualize_week1
```

The preparation command requires a fresh output directory and never overwrites existing results. Use `--raw` and `--output` for custom locations, or set `EMOTION_DATA_DIR` before launching Python. It writes `data/cache/prepared/{mel.zip,notes.zip,deam.csv,emopia.csv,summary.json,exclusions.csv}`. A DEAM manifest row contains song ID, archive member, stable feature key, start milliseconds, valence, arousal and partition; `mel.zip` maps the feature key to its NumPy array. No dataset is needed for the synthetic unit tests; the cache-dependent test skips when data are absent.

## Repository

| Path | Purpose |
| --- | --- |
| `configs/preprocessing.yaml` | Sampling, features and split seed |
| `src/preprocessing/` | Audio, MIDI, annotations, STFT and dataset preparation |
| `scripts/visualize_week1.py` | Executable exploration and comparison |
| `tests/test_preprocessing.py` | Signal, alignment, split and MIDI checks |
| `docs/figures/week1/` | Compact derived figures, no audio |

Verification: four automated tests passed, one optional prepared-cache test skipped in the clean clone. The figure script decoded two representative training recordings, computed the documented transforms and inspected training-recording duration metadata. Full preprocessing was not repeated for submission.

Week 2 will add the required spectrogram CNN baseline, short-clip classification and continuous valence/arousal prediction. Generation remains planned.

## References and attribution

- Russell, J. A. (1980), *A circumplex model of affect* — emotion representation.
- [DEAM dataset and publications](https://cvml.unige.ch/databases/DEAM/).
- [EMOPIA project](https://github.com/annahung31/EMOPIA) and [2.2 archive](https://zenodo.org/records/5257995).
- NumPy, SciPy, SoundFile, pretty_midi and Matplotlib provide numerical, audio, MIDI and plotting utilities.

The upstream [GPL-3.0 license](LICENSE) and contributor workflow are preserved. Dataset and third-party asset terms remain separate from the source-code license.
