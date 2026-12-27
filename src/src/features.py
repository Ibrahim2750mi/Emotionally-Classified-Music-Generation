import os
import numpy as np
import pandas as pd
import pretty_midi

# EMOPIA 4-quadrant mapping
EMOTION_MAP = {
    1: "happy",       # High Valence, High Arousal (Q1)
    2: "angry_tense", # Low Valence, High Arousal  (Q2)
    3: "sad",         # Low Valence, Low Arousal   (Q3)
    4: "calm",        # High Valence, Low Arousal  (Q4)
}

def extract_midi_features(midi_path: str) -> dict | None:
    try:
        pm = pretty_midi.PrettyMIDI(midi_path)
    except Exception as e:
        print(f"Skipping {midi_path}: {e}")
        return None

    notes = [n for inst in pm.instruments if not inst.is_drum for n in inst.notes]
    if len(notes) < 5:
        return None

    pitches = np.array([n.pitch for n in notes], dtype=np.float32)
    velocities = np.array([n.velocity for n in notes], dtype=np.float32)
    durations = np.array([n.end - n.start for n in notes], dtype=np.float32)
    total_time = max(pm.get_end_time(), 1e-3)

    tempos = pm.get_tempo_changes()[1]
    mean_tempo = float(np.mean(tempos)) if len(tempos) > 0 else 120.0

    return {
        "pitch_mean": float(np.mean(pitches)),
        "pitch_std": float(np.std(pitches)),
        "pitch_range": float(np.max(pitches) - np.min(pitches)),
        "velocity_mean": float(np.mean(velocities)),
        "velocity_std": float(np.std(velocities)),
        "duration_mean": float(np.mean(durations)),
        "note_density": float(len(notes) / total_time),
        "tempo": mean_tempo,
    }

def build_feature_table(label_csv: str, midi_dir: str, out_csv: str = "data/features.csv"):
    df_labels = pd.read_csv(label_csv)
    rows = []

    for _, row in df_labels.iterrows():
        clip_id = str(row["ID"])
        label = int(row["4Q"]) - 1  # Convert 1..4 -> 0..3 for ML models
        midi_path = os.path.join(midi_dir, f"{clip_id}.mid")

        if not os.path.exists(midi_path):
            continue

        feats = extract_midi_features(midi_path)
        if feats is not None:
            feats["ID"] = clip_id
            feats["label"] = label
            feats["emotion"] = EMOTION_MAP[label + 1]
            rows.append(feats)

    df_out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df_out.to_csv(out_csv, index=False)
    print(f"Saved {len(df_out)} clips to {out_csv}")
    return df_out

if __name__ == "__main__":
    build_feature_table(
        label_csv="data/EMOPIA_1.0/label.csv",
        midi_dir="data/EMOPIA_1.0/midis",
        out_csv="data/features.csv",
    )