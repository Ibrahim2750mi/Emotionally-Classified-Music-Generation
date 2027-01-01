# Emotionally Classified Music Generation

Generates short (5-15 s) music clips for a chosen mood, described by **valence** (sad to happy) and **arousal** (calm to energetic), both from -1 to +1.

## How it works

1. **Preprocessing** (`preprocess.py`): 7208 ten-second log-Mel clips from the DEAM dataset, split 70/15/15 by song.
2. **Emotion classifier** (`model.py`, `train.py`): a small CNN that predicts valence and arousal.
3. **Generation** (`generator.py`): the chosen mood becomes a text prompt for pretrained MusicGen-small. Three clips are generated and the classifier picks the one closest to the target.
4. **Demo** (`app.py`): a Gradio interface.

MusicGen is used as released. It is not fine-tuned.

## Run it

A GPU (for example a Colab T4) is recommended.

```bash
pip install -r requirements.txt
python app.py
```

Other commands:

```bash
python predict.py clip.mp3       # score an audio clip
python make_samples.py           # one sample per mood, saved in samples/
```

To retrain the classifier, download DEAM and run:

```bash
python preprocess.py --data path/to/deam --out processed
python train.py --data processed --out emotion_cnn.pt
```

## Results

### Classifier (test set)

| | MAE | Predict-the-mean MAE | R2 |
|---|---|---|---|
| Valence | 0.175 | 0.253 | 0.49 |
| Arousal | 0.183 | 0.283 | 0.53 |

### Generated samples (`.wav` files and `scores.csv` in the main folder)

| Mood | Target (V, A) | Classifier's prediction (V, A) | Distance from target |
|---|---|---|---|
| Happy, energetic | 0.6, 0.6 | 0.08, 0.13 | 0.71 |
| Happy, calm | 0.6, -0.6 | -0.35, -0.36 | 0.98 |
| Sad, calm | -0.6, -0.6 | -0.49, -0.52 | 0.14 |
| Tense, energetic | -0.6, 0.6 | -0.04, -0.01 | 0.83 |

In the author's informal listening, the clips matched their moods well. The classifier agreed closely only for sad, calm.

## Limitations

- The classifier both picks and scores the clips, so its scores are not an independent evaluation.
- It is moderately accurate (R2 about 0.5) and was trained on DEAM, not on MusicGen output.
- Picking from three clips changed the result for only one of the four sample moods.
- The listening check was done by one person.

## Future work

Fine-tune MusicGen on emotion-labelled music, and run a listening study with several people.

## Credits and licences

- [DEAM dataset](https://cvml.unige.ch/databases/DEAM/), not included in this repository.
- [MusicGen-small](https://huggingface.co/facebook/musicgen-small) by Meta. Its weights are licensed CC-BY-NC 4.0 (non-commercial).

## Demo video

- Watch the 2-minute demo (https://drive.google.com/file/d/12c-Vs4eInZ6dETJDl75Ft_5oW-zvQWrq/view?usp=sharing)
