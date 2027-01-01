
import muspy
import pandas as pd
import numpy as np

# Load EMOPIA
dataset = muspy.EMOPIADataset("data/emopia/")
dataset.convert()

all_features = []

for index, music in enumerate(dataset):

    notes = []

    for track in music.tracks:
        notes.extend(track.notes)

    if len(notes) == 0:
        continue

    pitches = np.array([n.pitch for n in notes])
    velocities = np.array([n.velocity for n in notes])
    durations = np.array([n.duration for n in notes])

    resolution = music.resolution

    # Convert note durations into beats
    durations_beats = durations / resolution

    # Total duration of the sample
    end_time = max(n.time + n.duration for n in notes)
    total_beats = end_time / resolution

    if total_beats <= 0:
        continue

    # Extract metadata
    metadata = music.annotations[0].annotation

    emotion = metadata["emo_class"]
    youtube_id = metadata["YouTube_ID"]
    segment_id = metadata["seg_id"]

    # ---------------------------------
    # ORIGINAL 8 FEATURES
    # ---------------------------------

    note_count = len(notes)
    average_pitch = np.mean(pitches)
    pitch_std = np.std(pitches)
    pitch_range = np.max(pitches) - np.min(pitches)
    average_velocity = np.mean(velocities)
    average_note_duration = np.mean(durations_beats)
    note_density = note_count / total_beats

    # ---------------------------------
    # NEW FEATURE 1 & 2:
    # MELODIC DIRECTION AND PITCH INTERVALS
    # ---------------------------------

    # Group notes by starting time.
    # Use the highest pitch at each onset as a simple melody proxy.
    onset_groups = {}

    for n in notes:
        onset_groups.setdefault(n.time, []).append(n.pitch)

    melody = np.array([
        max(onset_groups[t])
        for t in sorted(onset_groups)
    ])

    pitch_intervals = np.diff(melody)

    if len(pitch_intervals) > 0:
        # Positive = upward tendency, negative = downward tendency
        melodic_direction_score = np.mean(np.sign(pitch_intervals))

        average_pitch_interval = np.mean(
            np.abs(pitch_intervals)
        )

        pitch_interval_std = np.std(pitch_intervals)
    else:
        melodic_direction_score = 0
        average_pitch_interval = 0
        pitch_interval_std = 0

    # ---------------------------------
    # NEW FEATURE 3:
    # RHYTHMIC VARIATION
    # ---------------------------------

    # Unique onset times prevent chord notes
    # from being counted as separate rhythmic events.
    onset_times = np.array(sorted(onset_groups.keys()))

    onset_beats = onset_times / resolution
    inter_onset_intervals = np.diff(onset_beats)

    if len(inter_onset_intervals) > 1 and np.mean(inter_onset_intervals) > 0:
        rhythmic_variation = (
            np.std(inter_onset_intervals)
            / np.mean(inter_onset_intervals)
        )
    else:
        rhythmic_variation = 0

    # ---------------------------------
    # NEW FEATURE 4:
    # POLYPHONY
    # ---------------------------------

    # Average number of simultaneously active notes.
    # This is time-weighted across the sample.
    events = []

    for n in notes:
        events.append((n.time, 1))
        events.append((n.time + n.duration, -1))

    # At equal times, process note endings before beginnings.
    events.sort(key=lambda event: (event[0], event[1]))

    active_notes = 0
    previous_time = 0
    total_active_note_time = 0
    max_polyphony = 0

    for event_time, change in events:
        elapsed = event_time - previous_time

        total_active_note_time += active_notes * elapsed

        active_notes += change
        max_polyphony = max(max_polyphony, active_notes)

        previous_time = event_time

    average_polyphony = (
        total_active_note_time / end_time
    )

    # ---------------------------------
    # NEW FEATURE 5:
    # OFFBEAT ONSET RATIO
    # ---------------------------------

    # A simple rhythmic proxy:
    # proportion of onsets more than 0.1 beat
    # away from the nearest quarter-note beat.
    distance_from_beat = np.abs(
        onset_beats - np.round(onset_beats)
    )

    offbeat_onset_ratio = np.mean(
        distance_from_beat > 0.1
    )

    # ---------------------------------
    # STORE ALL FEATURES
    # ---------------------------------

    features = {
        "sample": index,
        "youtube_id": youtube_id,
        "segment_id": segment_id,
        "emotion": emotion,

        # Original features
        "note_count": note_count,
        "duration_beats": total_beats,
        "average_pitch": average_pitch,
        "pitch_std": pitch_std,
        "pitch_range": pitch_range,
        "average_velocity": average_velocity,
        "average_note_duration": average_note_duration,
        "note_density": note_density,

        # New features
        "melodic_direction_score": melodic_direction_score,
        "average_pitch_interval": average_pitch_interval,
        "pitch_interval_std": pitch_interval_std,
        "rhythmic_variation": rhythmic_variation,
        "average_polyphony": average_polyphony,
        "max_polyphony": max_polyphony,
        "offbeat_onset_ratio": offbeat_onset_ratio
    }

    all_features.append(features)


# Convert to DataFrame
df = pd.DataFrame(all_features)

print("\nFIRST FIVE SAMPLES:")
print(df.head())

print("\nFEATURE INFORMATION:")
print(df.describe())

# Save results
df.to_csv("data/emopia_features.csv", index=False)

print("\nFeatures saved successfully!")
print("Total analysed samples:", len(df))
print("Total columns:", len(df.columns))
