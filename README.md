# Emotionally Classified Music Generation

**By:** Gunakala Piyoosh Pranav (24114038) · GitHub: [Piyoosh693](https://github.com/Piyoosh693)

Set two numbers and get a new music clip of 5–15 seconds that fits them: **valence** (negative to positive) and **arousal** (calm to energetic).

| Week | Goal | Status |
|---|---|---|
| 1 | Turn music into mel-spectrograms paired with emotion labels | Done |
| 2 | Train a network that scores valence and arousal | Done |
| 3 | Generate music for a chosen valence and arousal | Done, listening test to follow |
| 4 | Demo app, sample clips and video | App done |

![The demo app](screenshots/demo_app.png)

The full plan is in [PLAN.md](PLAN.md).

---

# Week 1: Audio Basics and Data Pipeline

```
1,802 songs → 4 clips of 10 s each → mel-spectrograms + valence and arousal
```

## How it works

1. **Labels:** DEAM gives each song a valence and an arousal score from 1 to 9. They are rescaled to -1 … +1, so 0 is neutral.
2. **Clips:** each song gives four 10-second clips, spread evenly and never overlapping.
3. **Audio:** every clip is converted to mono at 22,050 samples per second.
4. **Mel-spectrogram:** 128 mel bands × 431 time frames, in decibels. The reference is fixed, so loud songs stay louder than quiet ones.
5. **Split:** 80% train, 10% validation, 10% test, **by song** and with the same mix of moods in each.

## Files

| File | Purpose |
|---|---|
| `notebooks/week1_audio_basics.ipynb` | Sampling, FFT, STFT, mel scale and decibels, explained cell by cell |
| `notebooks/week1_dataset.ipynb` | Explores DEAM, compares calm and energetic songs, checks the saved data |
| `src/spectrogram_pipeline.py` | The full pipeline as a script |
| `src/download_data.py` | Downloads DEAM (about 1.4 GB) |
| `src/check_setup.py` | Checks that every library is installed |

## How to run

Tested with Python 3.11 on Windows.

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/Mac: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python src/check_setup.py
python src/download_data.py
python src/spectrogram_pipeline.py
```

Add `--limit 20` to the last command for a quick try. The full run takes 3–4 minutes on a laptop and needs 760 MB. Results are saved in `data/processed/`:

- `melspecs/<song_id>.npy`: the spectrograms of one song, shape `(4, 128, 431)`
- `clips.csv`: one row per clip with its file, position, labels, mood and split

## Results

All 1,802 songs were processed without errors, which gives **7,208 labelled clips**.

**One song, three views**

![Waveform, STFT and mel-spectrogram](screenshots/three_views.png)

**Calm songs leave empty space, energetic songs fill the picture**

![Calm and energetic songs](screenshots/calm_vs_energetic.png)

**Measured on every song** (Spearman correlation, where +1 is a perfect link and 0 is none)

| Feature | Arousal | Valence |
|---|---|---|
| Brightness (average frequency) | **+0.51** | +0.48 |
| Loudness | +0.32 | +0.30 |
| Change (sudden sounds) | +0.32 | +0.32 |

![Features and emotion](screenshots/features_vs_emotion.png)

No single feature is enough, which is why Week 2 trains a CNN.

## Limits

- **Moods are unbalanced:** 36% happy, 38% sad, but only 13% tense and 13% calm.
- **Valence and arousal are linked** (correlation 0.57), so they must be reported separately.
- All four clips of a song share one label, even if a part of the song feels different.

# Week 2: Scoring Valence and Arousal

```
10 s of music → small CNN + ResNet18 + MERT → average → valence, arousal
```

## How it works

1. **Baseline:** linear regression on loudness, brightness and change. A network is only worth using if it beats this.
2. **Three networks on spectrograms:** our own small CNN (4 blocks of Conv → BatchNorm → ReLU → MaxPool, then average → Dropout → Linear), and ResNet18 and EfficientNet-B0 pretrained on photos.
3. **MERT:** a network pretrained on a large amount of music. It is not changed. Only a small ridge regression on top of its features is trained.
4. **Choosing:** by R² over clips in cross-validation. The songs are cut into 5 parts, and each part is scored by a network that never heard it.
5. **Final scorer:** the average of the small CNN, ResNet18 and MERT. They make different mistakes, so the average beats each one.

R² of 1 is perfect and 0 is always guessing the average. Listeners disagree with each other, so even a perfect model could only reach about 0.80 for valence and 0.85 for arousal on whole songs (our estimate from DEAM's individual ratings).

## Results

**Cross-validation** (average of 5 rounds, test songs left out)

| Model | R² over clips: valence | R² over clips: arousal |
|---|---|---|
| Baseline | 0.31 | 0.33 |
| Small CNN (ours) | 0.48 | 0.53 |
| ResNet18 | 0.46 | 0.54 |
| MERT | 0.51 | 0.59 |
| Small CNN + ResNet18 | 0.51 | 0.58 |
| **Small CNN + ResNet18 + MERT** | **0.54** | **0.61** |

**Test songs** (181 songs never used for training)

| | R² over clips: valence | R² over clips: arousal | R² over songs: valence | R² over songs: arousal |
|---|---|---|---|---|
| Baseline | 0.24 | 0.15 | | |
| Small CNN, one run (first test) | 0.49 | 0.41 | 0.56 | 0.50 |
| **Final scorer** | **0.54** | **0.52** | **0.59** | **0.58** |

For one 10 s clip, the final scorer misses by 0.67 (valence) and 0.68 (arousal) points on average, on the 1–9 scale.
The test songs were scored twice: once with the small CNN and once with the final scorer. The final scorer was chosen by cross-validation, not by its test result.

## Everything we tried

| Trial | Result | Kept in use? |
|---|---|---|
| Baseline | clearly weaker than every network | No, for comparison |
| Small CNN, ResNet18, EfficientNet-B0 | validation MSE 0.0404, 0.0405, 0.0426 (3 runs each) | CNN and ResNet18 |
| Errors on rare songs count more, mild and strong | finds 1 to 3 more of the 23 tense songs, but R² is lower | No |
| Training on CCC instead of squared error | much better on extreme songs, but R² is lower | No |
| Stretching the scores away from the middle | same effect as CCC without retraining, but R² is lower | No, may help in Week 3 |
| MERT | best single model in cross-validation | Yes |
| **Average of CNN, ResNet18 and MERT** | **best overall** | **Yes** |

The scores of every trial are in `models/` and `models/cv/`.

## How to run

```bash
python src/baseline.py
python src/train_classifier.py --model small_cnn --seeds 0 1 2      # also: resnet18, efficientnet_b0
python src/evaluate_classifier.py                                   # compares the trained networks
```

MERT (378 MB, CC BY-NC 4.0) has to be downloaded once into `data/mert/`:

```bash
curl -L --create-dirs -o data/mert/config.json https://huggingface.co/m-a-p/MERT-v1-95M/resolve/12af15fef9d0ac838c3f475bfbbf26d2060dd4f5/config.json
curl -L -o data/mert/pytorch_model.bin https://huggingface.co/m-a-p/MERT-v1-95M/resolve/12af15fef9d0ac838c3f475bfbbf26d2060dd4f5/pytorch_model.bin
python src/mert_features.py
```

```bash
python src/cross_validate.py --model small_cnn                      # also: resnet18
python src/mert_cv.py
python src/cross_validate.py --summary                              # compares everything
python src/final_scorer.py --build --test
python src/predict_mood.py song.mp3                                 # score any clip
```

Run the training commands one at a time; two at once overheated our laptop. For GPU support, install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/).

| File | Purpose |
|---|---|
| `notebooks/week2_classifier.ipynb` | The CNN layer by layer, training, all trials and the test, explained |
| `src/models.py` | The three networks |
| `src/baseline.py`, `src/train_classifier.py`, `src/evaluate_classifier.py` | Baseline, training, and first comparison and test |
| `src/cross_validate.py` | Cross-validation and the comparison of all models |
| `src/mert_features.py`, `src/mert_cv.py` | MERT features, and their score on the same rounds |
| `src/final_scorer.py`, `src/predict_mood.py` | The final scorer, and scoring any audio clip |

## Limits

- Scores are pulled towards the middle, so extreme songs are underestimated.
- Low valence with high arousal, and high valence with low arousal, are rare in DEAM and scored less reliably.
- **It fails on valence for solo piano** (see Week 3), so piano has its own scorer.

# Week 3, step 1: A Scorer for Piano

The generator will write piano music, so we first checked whether the Week 2 scorer can judge piano. It can for arousal, but not for valence. In DEAM, positive songs also tend to be energetic, and this link does not hold for piano.

**The piano scorer** is trained on [EMOPIA](https://zenodo.org/records/5257995): 1,071 piano clips that people labelled as high or low in valence and arousal. Two views of a clip vote:

- **Its notes:** 37 facts such as notes per second, how hard the keys are hit, major or minor, and which notes sound together.
- **Its sound:** MERT features.

**Stability:** 5-fold cross-validation by song, repeated with 10 different splits (lowest and highest in brackets)

| | Valence | Arousal |
|---|---|---|
| Ranks a "high" clip above a "low" one | 0.84 (0.83–0.84) | 0.97 (0.96–0.97) |
| Says high or low correctly | 75% (75–76%) | 91% (90–92%) |

**Proof on another dataset:** [VGMIDI](https://github.com/lucasnfe/vgmidi), 200 piano pieces, each rated by about 30 people. Nothing was trained on it. Rank correlation with the listeners' average (1 is perfect), with 95% range:

| | Valence | Arousal |
|---|---|---|
| Week 2 scorer | 0.22 (0.09–0.34) | 0.72 (0.65–0.78) |
| **Piano scorer** | **0.76 (0.69–0.80)** | **0.81 (0.75–0.85)** |

```bash
python src/score_piano.py                       # needs EMOPIA 2.2 unpacked in data/emopia/
python src/check_piano.py                       # the Week 2 scorer against EMOPIA's labels
python src/piano_scorer.py --stability --build
python src/score_piano.py --dataset vgmidi      # needs VGMIDI's "labelled" folder in data/vgmidi/
python src/piano_scorer.py --unseen
```

**Limits:** EMOPIA says only high or low, so the scorer gives the chance that people call a clip high, not a true 1–9 rating. VGMIDI states no licence, so it is not included here and is used only for testing.

# Week 3, step 2: The Generator

```
valence, arousal → Transformer writes notes one by one → 8 clips → the piano scorer keeps the closest → sound
```

## How it works

1. **Tokens:** every note becomes 4 whole numbers: wait, pitch, velocity (how hard the key is hit) and duration. Time is real time, not bars, because the recordings follow human pianists.
2. **Model:** a decoder-only Transformer with 14.8 million values. It sees the last 255 notes and predicts the next token.
3. **The two numbers** go in with every token, together with major or minor. All training music is moved to C, so major and minor are easy to tell apart. When writing, valence decides how likely a major key is: never at 1, always at 9.
4. **Stage 1** learns how piano music goes from Pop1K7 (1,747 songs, no emotion labels).
5. **Stage 2** learns how valence and arousal change it, from EMOPIA and PIAST-AT (1,813 clips to train, 272 to validate).
6. **Best of several:** the program writes several clips and keeps the one that the piano scorer places closest to the two numbers.

## Results

The separate judge learned from VGMIDI, where about 30 people rated each piece. It had no part in training the generator or in choosing clips. On VGMIDI pieces it has not seen, its rank correlation with the listeners is 0.77 for valence and 0.83 for arousal.

Rank correlation between the number asked for and the number the judge gives (1 is perfect), with 95% range:

| | One clip (240 clips) | Best of 8 (30 clips) |
|---|---|---|
| Valence, piano scorer | 0.61 (0.53–0.68) | 0.95 (0.89–0.97) |
| **Valence, separate judge** | 0.56 (0.47–0.64) | **0.84 (0.71–0.91)** |
| Arousal, piano scorer | 0.82 (0.77–0.86) | 0.94 (0.90–0.95) |
| **Arousal, separate judge** | 0.73 (0.66–0.78) | **0.77 (0.54–0.88)** |

The piano scorer also chooses the clips, so only the separate judge shows that choosing really helps.

**What we tried:** version 1 had no major/minor input and no PIAST-AT clips. Arousal worked, but moving valence from 1 to 9 barely changed the notes. In version 2 the share of clips in a major key goes from 25% to 91%.

**Copying:** 2 of 240 clips share a run of 16 steps between notes with the training music.

## How to run

```bash
python src/label_emopia.py                      # EMOPIA's labels -> numbers
python src/mood_data.py                         # adds PIAST-AT (data/piast/) and EMOPIA+ keys (data/emopia_plus/)
```

Training took 1 hour 40 minutes on a free Kaggle GPU. Upload `src/` and `data/processed/mood_tokens.npz` as a private Kaggle dataset, import `notebooks/week3_generator_kaggle.ipynb`, add the dataset, choose **GPU T4 x2** and run **Save Version > Save & Run All**. Put the finished `generator_mood.pt` in `models/`.

```bash
python src/generate.py --valence 8 --arousal 7 --seconds 10     # writes a .mid and a .wav to outputs/
python src/generate.py --sliders                                # how the notes change with each number
python src/evaluate_generator.py                                # the table above
```

| File | Purpose |
|---|---|
| `src/tokens.py` | Notes to tokens and back |
| `src/label_emopia.py`, `src/emopia_keys.py`, `src/mood_data.py` | Training data for stage 2 |
| `src/generator.py`, `src/train_generator.py` | The Transformer and its training |
| `src/generate.py`, `src/evaluate_generator.py` | Writing clips and testing them |

## Limits

- **No person has rated the clips yet.** Both judges are programs. A listening test comes next.
- Valence works mostly through major and minor. Hiding valence from the trained model raises its error only from 1.911 to 1.912.
- The exact training values are estimates, because people only said high or low. PIAST-AT has no arousal ratings at all, so those are estimates by a scorer.
- At high valence the clips have slightly fewer notes per second than at low valence.

# Week 4: The Demo App

```bash
python src/app.py                               # then open http://127.0.0.1:7860
```

Drag the point on the mood map or move the sliders, choose 5 to 15 seconds, and press **Write a clip**. The app plays the clip, draws its notes, and shows what you asked for next to what the piano scorer hears. The sound and the notes (MIDI) can be downloaded. A clip took 4 to 29 seconds on a laptop with an RTX 4050.

It needs `models/generator_mood.pt` and `models/piano_scorer.joblib`, which are not in this repository (see Week 3).

---

## Libraries

librosa (audio and spectrograms), soundfile (reading MP3), NumPy (arrays), pandas (tables), Matplotlib (plots), PyTorch and torchvision (networks), Transformers (MERT), scikit-learn (piano scorer), pretty_midi and tinysoundfont (reading and playing MIDI), Gradio (demo app).

Music and labels: [DEAM dataset](https://cvml.unige.ch/databases/DEAM/), CC BY-NC. The audio is not included in this repository. Aljanaki, Yang, Soleymani, *Developing a benchmark for emotional analysis of music*, PLOS ONE, 2017.

MERT: [m-a-p/MERT-v1-95M](https://huggingface.co/m-a-p/MERT-v1-95M), CC BY-NC 4.0. Li et al., *MERT: Acoustic Music Understanding Model with Large-Scale Self-supervised Training*, ICLR 2024.

EMOPIA: Hung et al., ISMIR 2021, CC BY 4.0. [EMOPIA+](https://zenodo.org/records/13122742) (corrected keys) and [Pop1K7](https://zenodo.org/records/13167761): CC BY 4.0. [PIAST](https://huggingface.co/datasets/Hayeonbang/PIAST): its pages disagree on the licence, so it is not included here. VGMIDI: Ferreira and Whitehead, *Learning to Generate Music with Sentiment*, ISMIR 2019.
