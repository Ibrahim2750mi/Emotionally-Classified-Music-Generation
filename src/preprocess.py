import os
import pandas as pd
import librosa

# Project paths
AUDIO_DIR = os.path.join("data", "DEAM_audio", "MEMD_audio")
SONG_LEVEL_DIR = os.path.join(
    "data",
    "DEAM_Annotations",
    "annotations",
    "annotations averaged per song",
    "song_level",
)

CSV_1 = os.path.join(SONG_LEVEL_DIR, "static_annotations_averaged_songs_1_2000.csv")
CSV_2 = os.path.join(SONG_LEVEL_DIR, "static_annotations_averaged_songs_2000_2058.csv")


def load_annotations():
    """Load and combine DEAM song-level valence/arousal annotations."""
    df1 = pd.read_csv(CSV_1)
    df2 = pd.read_csv(CSV_2)
    df = pd.concat([df1, df2], ignore_index=True)
    # Remove leading/trailing spaces in column names
    df.columns = [c.strip() for c in df.columns]
    return df


def test_dataset(sample_size=3):
    """Verify that annotation CSVs and audio files load properly."""
    df = load_annotations()
    print(f"Total annotations loaded: {len(df)}")
    print("Columns:", list(df.columns))
    print("\nTesting sample audio files with librosa...")

    found = 0
    for _, row in df.head(sample_size).iterrows():
        song_id = int(row["song_id"])
        audio_path = os.path.join(AUDIO_DIR, f"{song_id}.mp3")

        if os.path.exists(audio_path):
            y, sr = librosa.load(audio_path, sr=22050, duration=5.0)
            valence = row.get("valence_mean", "N/A")
            arousal = row.get("arousal_mean", "N/A")
            print(
                f"  [OK] Song {song_id} | sr={sr}, samples={len(y)} "
                f"| valence_mean={valence}, arousal_mean={arousal}"
            )
            found += 1
        else:
            print(f"  [MISSING] {audio_path}")

    print(f"\nVerified {found}/{sample_size} sample songs successfully.")


if __name__ == "__main__":
    test_dataset(sample_size=3)