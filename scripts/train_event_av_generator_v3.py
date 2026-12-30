from pathlib import Path
import json
import random
import shutil
import subprocess

import muspy
import numpy as np
import pandas as pd
import pretty_midi
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupShuffleSplit


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42
BATCH_SIZE = 32
EPOCHS = 100
PATIENCE = 12
MAX_EVENTS = 384

HIDDEN_SIZE = 256
NUM_LAYERS = 2
EMBED_SIZE = 32
MOOD_EMBED_SIZE = 16

BPM = 120
SAMPLES_PER_MOOD = 3
MIN_GENERATED_EVENTS = 24
MAX_GENERATED_EVENTS = 180

DATA_DIR = Path("data/emopia")
FEATURES_PATH = Path("data/emopia_features.csv")

MODEL_DIR = Path("models/event_av_v3")
MIDI_DIR = Path("generated_midi/event_av_v3")
AUDIO_DIR = Path("generated_audio/event_av_v3")

SOUNDFONT = Path.home() / "soundfonts/GeneralUser_GS.sf2"

for folder in [MODEL_DIR, MIDI_DIR, AUDIO_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

AV = {
    "1": [0.8, 0.8],    # Happy
    "2": [0.8, -0.8],   # Angry
    "3": [-0.8, -0.8],  # Sad
    "4": [-0.8, 0.8],   # Relaxed
}

MOODS = {
    "happy": [0.8, 0.8],
    "angry": [0.8, -0.8],
    "sad": [-0.8, -0.8],
    "relaxed": [-0.8, 0.8],
}

# The order here must match MOODS and the V3 generation script.
MOOD_INDEX = {
    "1": 0,  # Happy
    "2": 1,  # Angry
    "3": 2,  # Sad
    "4": 3   # Relaxed
}

NAMES = {
    "1": "happy",
    "2": "angry",
    "3": "sad",
    "4": "relaxed",
}

# Event categories.
NUM_PITCHES = 128
NUM_GAPS = 65       # 0 to 64 sixteenth-note steps
NUM_DURATIONS = 64  # 1 to 64 sixteenth-note steps
NUM_VELOCITIES = 16

BOS_PITCH = 128
BOS_GAP = 65
BOS_DURATION = 64
BOS_VELOCITY = 16

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.backends.mps.is_available():
        torch.mps.manual_seed(SEED)


# ============================================================
# MIDI -> NOTE EVENT REPRESENTATION
# ============================================================

def extract_events(music):
    """
    Each note becomes:
        pitch
        onset gap from previous note
        duration
        velocity

    Timing is represented in sixteenth-note steps.
    """

    resolution = max(int(music.resolution), 1)
    ticks_per_step = resolution / 4.0

    notes = []

    for track in music.tracks:
        for note in track.notes:
            notes.append(note)

    if not notes:
        return []

    notes.sort(key=lambda n: (n.time, n.pitch))

    events = []
    previous_onset = 0

    for note in notes:
        onset = max(0, int(note.time))
        duration_ticks = max(1, int(note.duration))

        gap = int(round(
            (onset - previous_onset) / ticks_per_step
        ))

        duration = int(round(
            duration_ticks / ticks_per_step
        ))

        gap = int(np.clip(gap, 0, 64))
        duration = int(np.clip(duration, 1, 64))

        pitch = int(np.clip(note.pitch, 0, 127))
        velocity = int(np.clip(note.velocity, 1, 127))

        velocity_bin = min(15, (velocity - 1) // 8)

        events.append([
            pitch,
            gap,
            duration - 1,
            velocity_bin
        ])

        previous_onset = onset

    return events[:MAX_EVENTS]


# ============================================================
# LOAD ORIGINAL EMOPIA MIDI DATA
# ============================================================

def load_dataset():

    print("\nLoading original EMOPIA MIDI dataset...")

    dataset = muspy.EMOPIADataset(str(DATA_DIR))
    dataset.convert()

    features = pd.read_csv(FEATURES_PATH).set_index("sample")

    sequences = []
    conditions = []
    groups = []
    moods = []

    skipped = 0
    truncated = 0

    for index, music in enumerate(dataset):

        if index not in features.index:
            skipped += 1
            continue

        row = features.loc[index]
        label = str(row["emotion"])

        if label not in AV:
            skipped += 1
            continue

        events = extract_events(music)

        if len(events) < 10:
            skipped += 1
            continue

        original_note_count = sum(
            len(track.notes) for track in music.tracks
        )

        if original_note_count > MAX_EVENTS:
            truncated += 1

        sequences.append(np.asarray(events, dtype=np.int64))
        conditions.append(AV[label])
        groups.append(str(row["youtube_id"]))
        moods.append(label)

    if not sequences:
        raise RuntimeError(
            "No usable EMOPIA compositions were loaded. "
            "Check DATA_DIR and FEATURES_PATH."
        )

    print("Usable compositions:", len(sequences))
    print("Skipped:", skipped)
    print("Compositions exceeding event limit:", truncated)

    lengths = np.asarray([len(s) for s in sequences])

    print(
        "Event count - min:", lengths.min(),
        "| median:", int(np.median(lengths)),
        "| mean:", round(float(lengths.mean()), 2),
        "| max:", lengths.max()
    )

    print(
        "Mood distribution:",
        {
            NAMES[k]: int(np.sum(np.asarray(moods) == k))
            for k in AV
        }
    )

    return (
        sequences,
        np.asarray(conditions, dtype=np.float32),
        np.asarray(groups),
        np.asarray(moods)
    )


# ============================================================
# COLLATE VARIABLE-LENGTH EVENT SEQUENCES
# ============================================================

def collate_events(batch):

    batch_size = len(batch)
    max_length = max(len(item[0]) for item in batch)

    # One extra position is reserved for EOS.
    time_steps = max_length + 1

    pitch_in = np.full(
        (batch_size, time_steps), BOS_PITCH, dtype=np.int64
    )
    gap_in = np.full(
        (batch_size, time_steps), BOS_GAP, dtype=np.int64
    )
    duration_in = np.full(
        (batch_size, time_steps), BOS_DURATION, dtype=np.int64
    )
    velocity_in = np.full(
        (batch_size, time_steps), BOS_VELOCITY, dtype=np.int64
    )

    pitch_target = np.zeros(
        (batch_size, time_steps), dtype=np.int64
    )
    gap_target = np.zeros(
        (batch_size, time_steps), dtype=np.int64
    )
    duration_target = np.zeros(
        (batch_size, time_steps), dtype=np.int64
    )
    velocity_target = np.zeros(
        (batch_size, time_steps), dtype=np.int64
    )

    event_mask = np.zeros(
        (batch_size, time_steps), dtype=np.float32
    )
    valid_mask = np.zeros(
        (batch_size, time_steps), dtype=np.float32
    )
    stop_target = np.zeros(
        (batch_size, time_steps), dtype=np.float32
    )

    conditions = []
    mood_indices = []

    for i, (events, condition, mood_index) in enumerate(batch):

        length = len(events)

        for j, event in enumerate(events):

            pitch, gap, duration, velocity = event

            pitch_target[i, j] = pitch
            gap_target[i, j] = gap
            duration_target[i, j] = duration
            velocity_target[i, j] = velocity

            event_mask[i, j] = 1.0

            if j > 0:
                pitch_in[i, j] = events[j - 1][0]
                gap_in[i, j] = events[j - 1][1]
                duration_in[i, j] = events[j - 1][2]
                velocity_in[i, j] = events[j - 1][3]

        # EOS target at position `length`.
        stop_target[i, length] = 1.0
        valid_mask[i, :length + 1] = 1.0

        conditions.append(condition)
        mood_indices.append(mood_index)

    return {
        "pitch_in": torch.from_numpy(pitch_in),
        "gap_in": torch.from_numpy(gap_in),
        "duration_in": torch.from_numpy(duration_in),
        "velocity_in": torch.from_numpy(velocity_in),

        "pitch_target": torch.from_numpy(pitch_target),
        "gap_target": torch.from_numpy(gap_target),
        "duration_target": torch.from_numpy(duration_target),
        "velocity_target": torch.from_numpy(velocity_target),

        "event_mask": torch.from_numpy(event_mask),
        "valid_mask": torch.from_numpy(valid_mask),
        "stop_target": torch.from_numpy(stop_target),

        "mood_index": torch.tensor(
            mood_indices, dtype=torch.long
        ),
        "condition": torch.tensor(
            np.asarray(conditions), dtype=torch.float32
        )
    }


class EventDataset(Dataset):

    def __init__(self, sequences, conditions, moods, indices):
        self.sequences = sequences
        self.conditions = conditions
        self.moods = moods
        self.indices = np.asarray(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i = int(self.indices[index])

        return (
            self.sequences[i],
            self.conditions[i],
            MOOD_INDEX[str(self.moods[i])]
        )


# ============================================================
# V3 MODEL
# ============================================================

class EmotionEventLSTM(nn.Module):

    def __init__(self):
        super().__init__()

        self.pitch_embedding = nn.Embedding(
            NUM_PITCHES + 1, EMBED_SIZE
        )
        self.gap_embedding = nn.Embedding(
            NUM_GAPS + 1, EMBED_SIZE
        )
        self.duration_embedding = nn.Embedding(
            NUM_DURATIONS + 1, EMBED_SIZE
        )
        self.velocity_embedding = nn.Embedding(
            NUM_VELOCITIES + 1, EMBED_SIZE
        )

        self.condition_embedding = nn.Sequential(
            nn.Linear(2, 32),
            nn.ReLU(),
            nn.Linear(32, 32)
        )

        # Explicit learned representation for the four EMOPIA moods.
        self.mood_embedding = nn.Embedding(
            4, MOOD_EMBED_SIZE
        )

        input_size = (
            EMBED_SIZE * 4
            + 32
            + MOOD_EMBED_SIZE
        )

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            batch_first=True,
            dropout=0.2
        )

        self.pitch_head = nn.Linear(HIDDEN_SIZE, NUM_PITCHES)
        self.gap_head = nn.Linear(HIDDEN_SIZE, NUM_GAPS)
        self.duration_head = nn.Linear(HIDDEN_SIZE, NUM_DURATIONS)
        self.velocity_head = nn.Linear(HIDDEN_SIZE, NUM_VELOCITIES)
        self.stop_head = nn.Linear(HIDDEN_SIZE, 1)

    def forward(
        self,
        pitch,
        gap,
        duration,
        velocity,
        condition,
        mood_index
    ):

        p = self.pitch_embedding(pitch)
        g = self.gap_embedding(gap)
        d = self.duration_embedding(duration)
        v = self.velocity_embedding(velocity)

        emotion = self.condition_embedding(condition)
        emotion = emotion.unsqueeze(1).expand(
            -1, pitch.shape[1], -1
        )

        mood = self.mood_embedding(mood_index)
        mood = mood.unsqueeze(1).expand(
            -1, pitch.shape[1], -1
        )

        x = torch.cat(
            [p, g, d, v, emotion, mood],
            dim=-1
        )

        output, _ = self.lstm(x)

        return {
            "pitch": self.pitch_head(output),
            "gap": self.gap_head(output),
            "duration": self.duration_head(output),
            "velocity": self.velocity_head(output),
            "stop": self.stop_head(output).squeeze(-1)
        }


# ============================================================
# LOSS
# ============================================================

def calculate_loss(outputs, batch, device):

    event_mask = batch["event_mask"].to(device)
    valid_mask = batch["valid_mask"].to(device)

    def categorical_loss(name):

        target = batch[f"{name}_target"].to(device)
        logits = outputs[name]

        loss = nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            target.reshape(-1),
            reduction="none"
        ).reshape_as(event_mask)

        return (
            (loss * event_mask).sum()
            / event_mask.sum().clamp(min=1)
        )

    pitch_loss = categorical_loss("pitch")
    gap_loss = categorical_loss("gap")
    duration_loss = categorical_loss("duration")
    velocity_loss = categorical_loss("velocity")

    stop_target = batch["stop_target"].to(device)

    stop_loss = nn.functional.binary_cross_entropy_with_logits(
        outputs["stop"],
        stop_target,
        reduction="none",
        pos_weight=torch.tensor(5.0, device=device)
    )

    stop_loss = (
        stop_loss * valid_mask
    ).sum() / valid_mask.sum().clamp(min=1)

    total = (
        pitch_loss
        + gap_loss
        + duration_loss
        + velocity_loss
        + 0.5 * stop_loss
    )

    return total


# ============================================================
# TRAIN / VALIDATION
# ============================================================

def run_epoch(model, loader, optimizer=None):

    training = optimizer is not None
    model.train(training)

    losses = []

    for batch in loader:

        batch = {
            key: value.to(DEVICE)
            for key, value in batch.items()
        }

        with torch.set_grad_enabled(training):

            outputs = model(
                batch["pitch_in"],
                batch["gap_in"],
                batch["duration_in"],
                batch["velocity_in"],
                batch["condition"],
                batch["mood_index"]
            )

            loss = calculate_loss(outputs, batch, DEVICE)

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )

                optimizer.step()

        losses.append(float(loss.detach().cpu()))

    return float(np.mean(losses))


# ============================================================
# GENERATION HELPERS FOR TRAINING-TIME SAMPLE EXPORT
# ============================================================

def sample_category(logits, temperature=0.9):

    logits = logits / temperature
    probabilities = torch.softmax(logits, dim=-1)

    return int(
        torch.multinomial(probabilities, num_samples=1).item()
    )


def generate_events(model, condition, mood_index, seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if DEVICE.type == "mps":
        torch.mps.manual_seed(seed)

    model.eval()

    pitch = BOS_PITCH
    gap = BOS_GAP
    duration = BOS_DURATION
    velocity = BOS_VELOCITY

    condition_tensor = torch.tensor(
        condition, dtype=torch.float32, device=DEVICE
    ).view(1, 2)

    mood_tensor = torch.tensor(
        [mood_index], dtype=torch.long, device=DEVICE
    )

    events = []

    with torch.no_grad():

        for step in range(MAX_GENERATED_EVENTS):

            inputs = [
                torch.tensor([[pitch]], dtype=torch.long, device=DEVICE),
                torch.tensor([[gap]], dtype=torch.long, device=DEVICE),
                torch.tensor([[duration]], dtype=torch.long, device=DEVICE),
                torch.tensor([[velocity]], dtype=torch.long, device=DEVICE)
            ]

            outputs = model(
                inputs[0],
                inputs[1],
                inputs[2],
                inputs[3],
                condition_tensor,
                mood_tensor
            )

            stop_probability = torch.sigmoid(
                outputs["stop"][0, -1]
            ).item()

            if (
                step >= MIN_GENERATED_EVENTS
                and stop_probability > 0.5
            ):
                break

            pitch = sample_category(outputs["pitch"][0, -1])
            gap = sample_category(outputs["gap"][0, -1])
            duration = sample_category(outputs["duration"][0, -1])
            velocity = sample_category(outputs["velocity"][0, -1])

            events.append([
                pitch,
                gap,
                duration,
                velocity
            ])

    return events


# ============================================================
# EVENTS -> MIDI
# ============================================================

def events_to_midi(events, path):

    midi = pretty_midi.PrettyMIDI(
        initial_tempo=BPM
    )

    instrument = pretty_midi.Instrument(
        program=0,
        name="Emotion Conditioned Piano"
    )

    current_step = 0
    seconds_per_step = 60.0 / BPM / 4.0

    for pitch, gap, duration, velocity_bin in events:

        current_step += gap

        start = current_step * seconds_per_step
        end = (
            current_step + duration + 1
        ) * seconds_per_step

        velocity = int(
            np.clip(velocity_bin * 8 + 5, 1, 127)
        )

        instrument.notes.append(
            pretty_midi.Note(
                velocity=velocity,
                pitch=int(pitch),
                start=float(start),
                end=float(max(end, start + 0.05))
            )
        )

    midi.instruments.append(instrument)
    midi.write(str(path))

    return len(instrument.notes)


# ============================================================
# MIDI -> WAV
# ============================================================

def render_audio(midi_path, wav_path):

    fluidsynth = shutil.which("fluidsynth")

    if not fluidsynth or not SOUNDFONT.exists():
        print("FluidSynth/SoundFont unavailable. MIDI retained.")
        return False

    try:
        subprocess.run(
            [
                fluidsynth,
                "-ni",
                "-F",
                str(wav_path),
                str(SOUNDFONT),
                str(midi_path)
            ],
            check=True,
            capture_output=True,
            text=True
        )

        return True

    except subprocess.CalledProcessError as error:
        print("Audio rendering failed:", error.stderr[-1000:])
        return False


# ============================================================
# GENERATE SAMPLE CLIPS
# ============================================================

def generate_samples(model):

    print("\nGenerating mood-conditioned samples...")

    summary = []

    for mood_index, (mood, condition) in enumerate(MOODS.items()):

        print(f"\n{mood.upper()}")

        for sample_number in range(1, SAMPLES_PER_MOOD + 1):

            seed = SEED + mood_index * 100 + sample_number

            events = generate_events(
                model,
                condition,
                mood_index,
                seed
            )

            midi_path = MIDI_DIR / f"{mood}_{sample_number}.mid"
            wav_path = AUDIO_DIR / f"{mood}_{sample_number}.wav"

            note_count = events_to_midi(events, midi_path)
            rendered = render_audio(midi_path, wav_path)

            velocities = [
                int(np.clip(v * 8 + 5, 1, 127))
                for _, _, _, v in events
            ]

            durations = [
                d + 1 for _, _, d, _ in events
            ]

            gaps = [
                g for _, g, _, _ in events
            ]

            result = {
                "mood": mood,
                "sample": sample_number,
                "event_count": len(events),
                "note_count": note_count,
                "unique_pitches": len(set(e[0] for e in events)),
                "mean_velocity": (
                    float(np.mean(velocities)) if velocities else 0
                ),
                "mean_duration_steps": (
                    float(np.mean(durations)) if durations else 0
                ),
                "mean_onset_gap_steps": (
                    float(np.mean(gaps)) if gaps else 0
                ),
                "midi": str(midi_path),
                "wav_rendered": rendered,
                "wav": str(wav_path) if rendered else None
            }

            summary.append(result)

            print(
                f"Sample {sample_number}: "
                f"{note_count} notes | "
                f"{result['unique_pitches']} pitches | "
                f"velocity {result['mean_velocity']:.1f} | "
                f"duration {result['mean_duration_steps']:.2f} steps"
            )

    output_path = MODEL_DIR / "generation_summary.json"
    output_path.write_text(json.dumps(summary, indent=2))

    print("\nGeneration summary saved:", output_path)


# ============================================================
# MAIN
# ============================================================

def main():

    seed_everything()

    print("=" * 65)
    print("EMOTION-CONDITIONED EVENT LSTM V3")
    print("=" * 65)
    print("Device:", DEVICE)

    sequences, conditions, groups, moods = load_dataset()

    # Grouped split: YouTube sources never cross partitions.
    indices = np.arange(len(sequences))

    train_val, test = next(
        GroupShuffleSplit(
            n_splits=1,
            test_size=0.15,
            random_state=SEED
        ).split(indices, moods, groups)
    )

    train_rel, val_rel = next(
        GroupShuffleSplit(
            n_splits=1,
            test_size=0.15 / 0.85,
            random_state=SEED
        ).split(
            train_val,
            moods[train_val],
            groups[train_val]
        )
    )

    train_indices = train_val[train_rel]
    val_indices = train_val[val_rel]

    train_groups = set(groups[train_indices])
    val_groups = set(groups[val_indices])
    test_groups = set(groups[test])

    assert not (train_groups & val_groups)
    assert not (train_groups & test_groups)
    assert not (val_groups & test_groups)

    print("\nGrouped split:")
    print("Train:", len(train_indices))
    print("Validation:", len(val_indices))
    print("Test:", len(test))
    print("YouTube group overlap: none")

    pd.DataFrame([
        {
            "split": "train",
            "samples": len(train_indices),
            "groups": len(train_groups)
        },
        {
            "split": "validation",
            "samples": len(val_indices),
            "groups": len(val_groups)
        },
        {
            "split": "test",
            "samples": len(test),
            "groups": len(test_groups)
        }
    ]).to_csv(MODEL_DIR / "split_metadata.csv", index=False)

    train_dataset = EventDataset(
        sequences, conditions, moods, train_indices
    )
    val_dataset = EventDataset(
        sequences, conditions, moods, val_indices
    )
    test_dataset = EventDataset(
        sequences, conditions, moods, test
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_events
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_events
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_events
    )

    model = EmotionEventLSTM().to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.0005,
        weight_decay=0.0001
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3
    )

    checkpoint_path = (
        MODEL_DIR / "best_emotion_event_lstm_v3.pth"
    )

    best_val = float("inf")
    best_epoch = 0
    wait = 0
    history = []

    print("\nStarting training...\n")

    for epoch in range(1, EPOCHS + 1):

        train_loss = run_epoch(model, train_loader, optimizer)
        val_loss = run_epoch(model, val_loader)

        scheduler.step(val_loss)
        learning_rate = optimizer.param_groups[0]["lr"]

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "learning_rate": learning_rate
        })

        print(
            f"Epoch {epoch:03d} | "
            f"Train {train_loss:.5f} | "
            f"Val {val_loss:.5f} | "
            f"LR {learning_rate:.2e}"
        )

        if val_loss < best_val:

            best_val = val_loss
            best_epoch = epoch
            wait = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "best_epoch": best_epoch,
                    "best_validation_loss": best_val,
                    "model_config": {
                        "hidden_size": HIDDEN_SIZE,
                        "num_layers": NUM_LAYERS,
                        "embed_size": EMBED_SIZE,
                        "mood_embed_size": MOOD_EMBED_SIZE
                    },
                    "av_conditions": MOODS,
                    "mood_order": list(MOODS.keys()),
                    "bpm": BPM,
                    "max_events": MAX_EVENTS
                },
                checkpoint_path
            )

        else:

            wait += 1

            if wait >= PATIENCE:
                print("\nEarly stopping.")
                break

    pd.DataFrame(history).to_csv(
        MODEL_DIR / "training_history.csv",
        index=False
    )

    # Load the best checkpoint before testing/generation.
    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    test_loss = run_epoch(model, test_loader)

    summary = {
        "best_epoch": best_epoch,
        "best_validation_loss": best_val,
        "test_loss": test_loss,
        "train_samples": len(train_indices),
        "validation_samples": len(val_indices),
        "test_samples": len(test),
        "group_overlap": False,
        "representation": (
            "MIDI note events: pitch, onset gap, duration, velocity"
        ),
        "conditioning": (
            "Two numerical Arousal-Valence inputs plus a learned "
            "four-category mood embedding; trained on the four "
            "approximate EMOPIA quadrant anchors"
        ),
        "generation_bpm": BPM
    }

    (MODEL_DIR / "training_summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    print("\n" + "=" * 65)
    print("TRAINING COMPLETE")
    print("=" * 65)
    print(json.dumps(summary, indent=2))
    print("Checkpoint:", checkpoint_path)

    generate_samples(model)

    print("\nALL TASKS COMPLETED.")


if __name__ == "__main__":
    main()
