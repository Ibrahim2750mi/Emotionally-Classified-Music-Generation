"""Score an audio clip for valence and arousal.

Usage: python predict.py clip.mp3 --model emotion_cnn.pt
"""
import argparse

import librosa
import torch

from model import EmotionCNN
from preprocess import SR, log_mel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio")
    parser.add_argument("--model", default="emotion_cnn.pt")
    args = parser.parse_args()

    y, _ = librosa.load(args.audio, sr=SR, duration=15)
    if len(y) < 5 * SR:
        raise SystemExit("Please use a clip of at least 5 seconds.")

    saved = torch.load(args.model, map_location="cpu")
    model = EmotionCNN()
    model.load_state_dict(saved["model"])
    model.eval()

    x = torch.from_numpy(log_mel(y)).float()
    with torch.no_grad():
        valence, arousal = model(((x - saved["mean"]) / saved["std"])[None])[0].tolist()
    print(f"valence {valence:+.2f}  arousal {arousal:+.2f}  (range -1 to +1)")


if __name__ == "__main__":
    main()
