# Emotionally Classified Music Generation

**Status:** Proposal. This plan will change as I learn and experiment.

## Goal
1. Classify the emotion of a short music clip.
2. Generate a new 5-15 second clip for a chosen emotion.

Emotions are described by valence (negative to positive) and arousal (calm to energetic),
giving four classes: happy, angry/tense, sad, calm.

## Approach
- **Data:** EMOPIA (pop piano clips labelled with the four classes).
- **Baseline classifier:** simple note features (pitch, tempo, velocity) with logistic regression or random forest.
- **Improved classifier:** a small neural network in PyTorch.
- **Generator:** a small LSTM that predicts the next musical event, conditioned on the emotion class.
- **Output:** generated MIDI rendered to WAV.
- **Stretch goal:** spectrogram-based classification on the DEAM dataset.

## Evaluation
- Classifier: accuracy and macro F1 on songs not seen during training.
- Generator: how often the classifier agrees with the requested emotion, plus my own listening tests.

## Plan
| Week | Work |
|------|------|
| 1 | Learn NumPy, pandas and audio/MIDI basics; explore the dataset |
| 2 | Baseline and neural classifier |
| 3 | Emotion-conditioned generator |
| 4 | Evaluation, simple demo, documentation |

## Tools
Python, NumPy, pandas, scikit-learn, PyTorch, Google Colab
