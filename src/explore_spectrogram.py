import os
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from preprocess import load_annotations, AUDIO_DIR

df = load_annotations()

# pick highest and lowest arousal songs
high_song = df.sort_values("arousal_mean", ascending=False).iloc[0]
low_song = df.sort_values("arousal_mean", ascending=True).iloc[0]

high_id = int(high_song["song_id"])
low_id = int(low_song["song_id"])

print("High arousal:", high_id, "->", high_song["arousal_mean"], high_song["valence_mean"])
print("Low arousal :", low_id, "->", low_song["arousal_mean"], low_song["valence_mean"])

def show_mel(ax, song_id, title):
    path = os.path.join(AUDIO_DIR, f"{song_id}.mp3")
    y, sr = librosa.load(path, sr=22050, duration=15)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    img = librosa.display.specshow(mel_db, sr=sr, x_axis="time", y_axis="mel", ax=ax, cmap="magma")
    ax.set_title(title)
    return img

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

im1 = show_mel(ax1, high_id, f"High Arousal - Song {high_id} (Arousal: {high_song['arousal_mean']})")
fig.colorbar(im1, ax=ax1, format="%+2.0f dB")

im2 = show_mel(ax2, low_id, f"Low Arousal - Song {low_id} (Arousal: {low_song['arousal_mean']})")
fig.colorbar(im2, ax=ax2, format="%+2.0f dB")

plt.tight_layout()
plt.show()