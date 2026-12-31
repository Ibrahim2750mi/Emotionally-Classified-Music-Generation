# Emotionally Classified Music Generation

Music carries emotion. This project uses deep learning to recognise the emotion in a piece of music, and to generate short clips (5–15 seconds) that match a chosen mood.

Emotion is described with two numbers:

- **Valence:** how negative or positive the music feels
- **Arousal:** how calm or energetic it feels

For example, happy music has high valence and high arousal, while sad music is low in both.

The project brings together audio signal processing and generative deep learning. Songs are turned into mel spectrograms, which are pictures of how the frequencies in a sound change over time. A model can then learn how those patterns relate to emotion. The songs and their emotion ratings come from the **DEAM dataset**.

## Emotion classifier

A small CNN (97,890 weights) listens to a 5–15 second clip and predicts its valence and arousal, each from -1 to 1. It was trained on mel spectrograms from the DEAM songs. The 1,802 songs were split into training, validation and test sets, so no song appears in more than one.

Results on 270 test songs:

| Method | Valence RMSE | Arousal RMSE | Valence R² | Arousal R² |
| --- | --- | --- | --- | --- |
| Always the average | 0.28 | 0.34 | 0.00 | 0.00 |
| Loudness only | 0.25 | 0.24 | 0.21 | 0.48 |
| **CNN** | **0.19** | **0.16** | **0.55** | **0.77** |

![CNN guesses against listener ratings](results/predictions.png)

What I learned:

- A changing learning rate and 30 epochs lowered the validation loss from 0.0460 to 0.0415.
- DEAM's song-level file has valence and arousal swapped for songs 1–1000, so the preprocessing script corrects them.
- Valence is harder to predict than arousal because energy is easy to hear in loud instruments and drums, but the same loud sound can feel positive or negative. For example, test song 1993 was clearly energetic, but its ten listeners disagreed on whether it felt positive (3) or negative (7), and the CNN got its valence wrong. When the CNN got it wrong and I heard it myself, I was also confused on whether it feels positive or negative.

### How to run

```
pip install -r requirements.txt
python src/week1_pipeline.py --deam DEAM --out notebooks/deam_mels.npz
python src/train.py
python src/evaluate.py
python src/predict.py song.mp3
```

A trained model is included, so `predict.py` works without the dataset.

## Next step

Generate short piano clips that match a chosen emotion.


