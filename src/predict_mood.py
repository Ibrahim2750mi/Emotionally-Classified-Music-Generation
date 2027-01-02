"""Week 2 milestone: score any audio clip on valence and arousal.

Run from the project root:
    python src/predict_mood.py path/to/song.mp3

Uses the final scorer: the average of our small CNN, ResNet18 and MERT (final_scorer.py).
Works with 5-15 s clips. Longer files are cut into 10 s pieces and the scores are averaged.
"""
import argparse

import librosa

from final_scorer import Scorer
from spectrogram_pipeline import quadrant

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    scorer = Scorer(args.device)
    for file in args.files:
        audio, rate = librosa.load(file, sr=None, mono=True)
        valence, arousal = scorer.score(audio, rate)
        # Shown on DEAM's scale from 1 to 9, where 5 is neutral.
        print(f"{file}: valence {valence * 4 + 5:.1f}, arousal {arousal * 4 + 5:.1f}  ->  {quadrant(valence, arousal)[3:]}")
