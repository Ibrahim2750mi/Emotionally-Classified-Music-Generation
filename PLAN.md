# Project Plan: Emotionally Classified Music Generation

Contributor: [Piyoosh693](https://github.com/Piyoosh693) · Deadline: **10 January**

> **Changed in Week 1.** The first version of this plan used only MIDI data and ran for 8 weeks.
> The project brief asks for an *audio* emotion classifier and has 4 weeks, so the plan now starts
> from DEAM audio and keeps MIDI for the generator.

## Goal

Choose a mood, get a new music clip of 5–15 seconds that sounds like it.

Mood is described by two numbers:

- **Valence:** negative to positive
- **Arousal:** calm to energetic

| | Low valence | High valence |
|---|---|---|
| **High arousal** | Q2: angry, tense | Q1: happy, excited |
| **Low arousal** | Q3: sad | Q4: calm, relaxed |

## Data

| Dataset | Content | Used for |
|---|---|---|
| [DEAM](https://cvml.unige.ch/databases/DEAM/) | 1,802 songs as audio, with valence and arousal scores | Emotion classifier (Weeks 1–2) |
| [EMOPIA](https://zenodo.org/records/5090631) | 1,087 piano clips as MIDI, each labelled Q1–Q4 | Generator (Week 3) |

Both are split **by song**, so clips of one song never appear in both training and test data.

## Weeks

### Week 1: audio basics and data pipeline
- Learn sampling, FFT, STFT, mel-spectrograms and decibels.
- Explore DEAM: compare calm and energetic songs.
- **Milestone:** a script that turns DEAM audio into mel-spectrograms paired with labels.

### Week 2: emotion classifier
- Baseline: ridge regression on simple features (loudness, brightness, change over time).
- Main model: a small CNN on the mel-spectrograms that predicts valence and arousal.
- Measure R² and RMSE for valence and arousal separately, on songs the model has never heard.
- **Milestone:** a script that scores any 5–15 s clip.

### Week 3: conditional generator
- Turn EMOPIA MIDI into tokens (bar, position, pitch, duration, velocity).
- Train a small Transformer that receives the mood as its first token, with an LSTM as baseline.
- **Milestone:** short clips for each of the four moods.

### Week 4: sound, demo and polish
- Turn the MIDI into `.wav` with a synthesiser.
- Build a Gradio app: pick a mood, listen to the result, see the classifier's score.
- Clean README, sample clips, 2-minute demo video.

## How the generator will be judged

1. **Mood match:** how often the requested mood agrees with the Week 2 classifier.
2. **Music features:** do "energetic" clips really have more and louder notes than "calm" ones, as in the real data?
3. **Listening test:** a few people guess the mood without being told.

## Risks

| Risk | What I will do |
|---|---|
| Valence is harder to predict than arousal | Report the two separately |
| The classifier learns from all kinds of music but judges only piano clips | First test it on real EMOPIA clips rendered to audio, and rely on the listening test if it fails |
| EMOPIA is small, so the model may copy its training songs | Transpose the music, use dropout, stop early, check for copied passages |
| 6 GB of GPU memory | Small models, short clips, Google Colab as backup |

## References

- Aljanaki, Yang, Soleymani. *Developing a benchmark for emotional analysis of music*. PLOS ONE, 2017. (DEAM)
- Hung et al. *EMOPIA: A Multi-Modal Pop Piano Dataset for Emotion Recognition and Emotion-based Music Generation*. ISMIR 2021.
- Huang, Yang. *Pop Music Transformer*. ACM Multimedia 2020.
- Russell. *A Circumplex Model of Affect*. 1980.
