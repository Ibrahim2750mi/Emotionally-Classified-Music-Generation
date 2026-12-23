import os
import numpy as np
import pandas as pd
import librosa
from preprocess import load_annotations, AUDIO_DIR

OUT_DIR = os.path.join("data", "processed")
SPEC_DIR = os.path.join(OUT_DIR, "specs")
os.makedirs(SPEC_DIR, exist_ok=True)

SR = 22050
DURATION = 10
N_MELS = 128
# fixed time frames for 10 sec audio at default hop_length=512
TARGET_FRAMES = 431

def make_mel(path):
    y, sr = librosa.load(path, sr=SR, duration=DURATION)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    # pad or trim so every spectrogram has the same shape
    if mel_db.shape[1] < TARGET_FRAMES:
        pad_width = TARGET_FRAMES - mel_db.shape[1]
        mel_db = np.pad(mel_db, ((0, 0), (0, pad_width)), mode="constant")
    else:
        mel_db = mel_db[:, :TARGET_FRAMES]

    return mel_db.astype(np.float32)

df = load_annotations()
records = []

# change df.head(50) to df when you want to process all 1802 songs
for _, row in df.iterrows():
    song_id = int(row["song_id"])
    audio_path = os.path.join(AUDIO_DIR, f"{song_id}.mp3")

    if not os.path.exists(audio_path):
        continue

    spec = make_mel(audio_path)
    spec_path = os.path.join(SPEC_DIR, f"{song_id}.npy")
    np.save(spec_path, spec)

    records.append({
        "song_id": song_id,
        "spec_path": spec_path,
        "valence_mean": row["valence_mean"],
        "arousal_mean": row["arousal_mean"]
    })

labels_df = pd.DataFrame(records)
labels_path = os.path.join(OUT_DIR, "labels.csv")
labels_df.to_csv(labels_path, index=False)

print(f"Saved {len(labels_df)} spectrograms to {SPEC_DIR}")
print(f"Labels saved to {labels_path}")