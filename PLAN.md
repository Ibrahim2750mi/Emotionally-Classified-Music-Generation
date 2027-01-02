# Project Plan: Emotionally Classified Music Generation

Contributor: [Piyoosh693](https://github.com/Piyoosh693) · Deadline: **10 January**

> **Changes:** Week 1 moved the plan from MIDI only to DEAM audio, as the project brief asks. Week 2 replaced the four
> mood choices with exact valence and arousal values, and dropped the LSTM because a CNN and a Transformer are enough.

## Goal

Set two numbers, get a new music clip of 5–15 seconds that fits them.

- **Valence:** 1 (negative) to 9 (positive)
- **Arousal:** 1 (calm) to 9 (energetic)

Mood names such as "happy" are never an input. They are only shown next to a result, worked out from the two numbers:

| | Low valence | High valence |
|---|---|---|
| **High arousal** | angry, tense | happy, excited |
| **Low arousal** | sad | calm, relaxed |

## The idea

```
DEAM songs → network learns to score music → it scores piano music → that teaches the generator
                                                                   → user sets 2 numbers → new music
```

## Data

| Dataset | Content | Used for |
|---|---|---|
| [DEAM](https://cvml.unige.ch/databases/DEAM/) | 1,802 songs as audio, with valence and arousal scores | Scoring network (Weeks 1–2) |
| [EMOPIA](https://zenodo.org/records/5257995) | 1,071 piano clips as MIDI, each with one of 4 mood labels | Generator (Week 3) |

EMOPIA has no exact scores, only high or low. The piano scorer, trained on those labels, places each clip in between.
Both datasets are split **by song**, so clips of one song never appear in both training and test data.

## Weeks

### Week 1: audio basics and data pipeline (done)
- **Milestone:** a script that turns DEAM audio into mel-spectrograms paired with labels.

### Week 2: scoring valence and arousal (done)
- Baseline: linear regression on loudness, brightness and change.
- Compare three networks: our own small CNN, a pretrained ResNet18 and a pretrained EfficientNet-B0.
- Add MERT, a network pretrained on music, and average the best models.
- Choose by R² over clips in cross-validation, then score the winner on songs it has never heard.
- **Milestone:** a script that scores any 5–15 s clip.

### Week 3: generator
- (done) Check the Week 2 scorer on piano. It fails on valence, so a piano scorer was trained on EMOPIA's human labels and tested on VGMIDI.
- (done) Turn the notes into tokens: 4 per note (wait, pitch, velocity, duration), in real time instead of bars, because the recordings follow a human pianist and have no reliable beat.
- (done) Give each EMOPIA clip two numbers. The human label sets the half of the scale; the piano scorer sets the place inside it, so exact values are estimates.
- (done) Train a small Transformer that receives valence and arousal as numbers and predicts the next token: first on [Pop1K7](https://zenodo.org/records/13167761) (1,747 piano songs, no emotion labels), then on EMOPIA and PIAST-AT. Runs on Kaggle with `notebooks/week3_generator_kaggle.ipynb`.
- **Milestone:** short clips for any two values.

### Week 4: sound, demo and polish
- (done) Turn the MIDI into `.wav` with a synthesiser.
- (done) Build a Gradio app: set two sliders, listen, and see the score the network gives the result.
- Clean README, sample clips, 2-minute demo video.

## How the generator will be judged

1. **Do the sliders work?** Generate clips at arousal 1, 3, 5, 7 and 9 and measure whether notes really get faster and louder. Same idea for valence.
2. **Listening test:** a few people score clips without knowing the settings. This matters most, because the network helped to train the generator and cannot be its only judge.

## Risks

| Risk | What I will do |
|---|---|
| The network learns from all kinds of music but must score solo piano | Check it against EMOPIA's human labels first. If it fails, estimate arousal from the notes (speed, loudness) and use the human label for valence |
| Valence is harder than arousal | Report the two separately |
| EMOPIA is small, so the generator may copy its training songs | Transpose the music, use dropout, stop early, check for copied passages |
| 6 GB of GPU memory | Small models, short clips, and Kaggle for the long training |

## References

- Aljanaki, Yang, Soleymani. *Developing a benchmark for emotional analysis of music*. PLOS ONE, 2017. (DEAM)
- Hung et al. *EMOPIA: A Multi-Modal Pop Piano Dataset for Emotion Recognition and Emotion-based Music Generation*. ISMIR 2021.
- Huang, Yang. *Pop Music Transformer*. ACM Multimedia 2020.
- Russell. *A Circumplex Model of Affect*. 1980.
