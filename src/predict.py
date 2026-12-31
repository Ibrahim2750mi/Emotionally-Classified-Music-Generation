import sys

import librosa
import torch

from model import EmotionCNN
from week1_pipeline import SR, to_mel


def load_model(path="models/emotion_cnn.pt"):
    saved = torch.load(path, map_location="cpu")
    model = EmotionCNN()
    model.load_state_dict(saved["model"])
    model.eval()
    return model, saved["mean"], saved["std"]


def score_audio(y, model, mean, std):
    if len(y) < 5 * SR:
        raise ValueError("The clip must be at least 5 seconds long")
    mel = torch.tensor(to_mel(y), dtype=torch.float32)   # (64, time)
    x = ((mel - mean) / std)[None, None]                 # (1, 1, 64, time)
    with torch.no_grad():
        valence, arousal = model(x)[0].tolist()
    return valence, arousal


def mood(valence, arousal):
    if arousal >= 0:
        return "happy / excited" if valence >= 0 else "angry / tense"
    return "calm / relaxed" if valence >= 0 else "sad / gloomy"


if __name__ == "__main__":
    y, _ = librosa.load(sys.argv[1], sr=SR, duration=15)
    model, mean, std = load_model()
    valence, arousal = score_audio(y, model, mean, std)
    print(f"valence {valence:+.2f}  arousal {arousal:+.2f}  ->  {mood(valence, arousal)}")