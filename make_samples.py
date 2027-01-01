"""Save one sample clip per mood and record how close each is to its target."""
from pathlib import Path

import pandas as pd
import soundfile as sf
import torch

from generator import MoodGenerator

MOODS = {"happy_energetic": (0.6, 0.6), "happy_calm": (0.6, -0.6),
         "sad_calm": (-0.6, -0.6), "tense_energetic": (-0.6, 0.6)}


def main():
    torch.manual_seed(42)
    generator = MoodGenerator()
    out = Path("samples")
    out.mkdir(exist_ok=True)
    rows = []
    for name, (valence, arousal) in MOODS.items():
        prompt, clips = generator.generate(valence, arousal)
        sf.write(out / f"{name}.wav", clips[0]["audio"], generator.sample_rate)
        first = next(c for c in clips if c["index"] == 0)
        rows.append({"mood": name, "target_valence": valence, "target_arousal": arousal,
                     "predicted_valence": round(clips[0]["valence"], 2),
                     "predicted_arousal": round(clips[0]["arousal"], 2),
                     "distance_first_clip": round(first["distance"], 2),
                     "distance_best_of_3": round(clips[0]["distance"], 2),
                     "prompt": prompt})
    table = pd.DataFrame(rows)
    table.to_csv(out / "scores.csv", index=False)
    print(table.drop(columns="prompt").to_string(index=False))


if __name__ == "__main__":
    main()
