from pathlib import Path
import argparse
import random
import shutil
import subprocess

import numpy as np
import pretty_midi
import soundfile as sf
import torch
from torch import nn

# ============================================================
# CONFIGURATION — MUST MATCH SCRIPT 46 V3
# ============================================================
CHECKPOINT = Path("models/event_av_v3/best_emotion_event_lstm_v3.pth")
SOUNDFONT = Path.home() / "soundfonts/GeneralUser_GS.sf2"
MIDI_DIR = Path("generated_midi/on_demand_v3")
AUDIO_DIR = Path("generated_audio/on_demand_v3")

BPM = 120
CLIP_SECONDS = 10.0
STEPS_PER_CLIP = 80  # 16th notes at 120 BPM
MIN_EVENTS = 24
MAX_EVENTS = 180

HIDDEN_SIZE = 256
NUM_LAYERS = 2
EMBED_SIZE = 32
MOOD_EMBED_SIZE = 16

NUM_PITCHES = 128
NUM_GAPS = 65
NUM_DURATIONS = 64
NUM_VELOCITIES = 16

BOS_PITCH = 128
BOS_GAP = 65
BOS_DURATION = 64
BOS_VELOCITY = 16

MOODS = {
    "happy":   {"av": [0.8, 0.8],  "index": 0},
    "angry":   {"av": [0.8, -0.8], "index": 1},
    "sad":     {"av": [-0.8, -0.8], "index": 2},
    "relaxed": {"av": [-0.8, 0.8],  "index": 3},
}

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

MIDI_DIR.mkdir(parents=True, exist_ok=True)
AUDIO_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# MODEL — IDENTICAL ARCHITECTURE TO SCRIPT 46
# ============================================================
class EmotionEventLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.pitch_embedding = nn.Embedding(NUM_PITCHES + 1, EMBED_SIZE)
        self.gap_embedding = nn.Embedding(NUM_GAPS + 1, EMBED_SIZE)
        self.duration_embedding = nn.Embedding(NUM_DURATIONS + 1, EMBED_SIZE)
        self.velocity_embedding = nn.Embedding(NUM_VELOCITIES + 1, EMBED_SIZE)

        self.condition_embedding = nn.Sequential(
            nn.Linear(2, 32),
            nn.ReLU(),
            nn.Linear(32, 32)
        )
        self.mood_embedding = nn.Embedding(4, MOOD_EMBED_SIZE)

        input_size = EMBED_SIZE * 4 + 32 + MOOD_EMBED_SIZE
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

    def forward(self, pitch, gap, duration, velocity, condition, mood_index):
        p = self.pitch_embedding(pitch)
        g = self.gap_embedding(gap)
        d = self.duration_embedding(duration)
        v = self.velocity_embedding(velocity)

        emotion = self.condition_embedding(condition).unsqueeze(1)
        emotion = emotion.expand(-1, pitch.shape[1], -1)
        mood = self.mood_embedding(mood_index).unsqueeze(1)
        mood = mood.expand(-1, pitch.shape[1], -1)

        x = torch.cat([p, g, d, v, emotion, mood], dim=-1)
        output, _ = self.lstm(x)
        return {
            "pitch": self.pitch_head(output),
            "gap": self.gap_head(output),
            "duration": self.duration_head(output),
            "velocity": self.velocity_head(output),
            "stop": self.stop_head(output).squeeze(-1)
        }


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def load_model():
    if not CHECKPOINT.exists():
        raise FileNotFoundError(
            f"V3 checkpoint not found: {CHECKPOINT}\n"
            "Run 46_train_event_av_generator_v3.py first."
        )

    checkpoint = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=False)
    # Script 46 saves the model state under this key.
    state = checkpoint.get("model_state_dict", checkpoint.get("model_state", checkpoint))
    model = EmotionEventLSTM().to(DEVICE)
    model.load_state_dict(state)
    model.eval()
    return model


def sample_category(logits, temperature, generator=None):
    temperature = max(float(temperature), 0.05)
    probabilities = torch.softmax(logits / temperature, dim=-1)
    return int(torch.multinomial(probabilities, 1, generator=generator).item())


def generate_events(model, condition, mood_index, seed, temperature):
    seed_everything(seed)
    # Use a device-local generator so repeated runs with the same seed are reproducible.
    generator_device = DEVICE.type if DEVICE.type != "mps" else "mps"
    generator = torch.Generator(device=generator_device)
    generator.manual_seed(seed)

    pitches = [BOS_PITCH]
    gaps = [BOS_GAP]
    durations = [BOS_DURATION]
    velocities = [BOS_VELOCITY]

    condition_tensor = torch.tensor([condition], dtype=torch.float32, device=DEVICE)
    mood_tensor = torch.tensor([mood_index], dtype=torch.long, device=DEVICE)

    events = []
    current_onset = 0

    with torch.no_grad():
        for event_number in range(MAX_EVENTS):
            inputs = [
                torch.tensor([pitches], dtype=torch.long, device=DEVICE),
                torch.tensor([gaps], dtype=torch.long, device=DEVICE),
                torch.tensor([durations], dtype=torch.long, device=DEVICE),
                torch.tensor([velocities], dtype=torch.long, device=DEVICE),
            ]
            output = model(*inputs, condition_tensor, mood_tensor)
            last = {key: value[0, -1] for key, value in output.items()}

            stop_probability = torch.sigmoid(last["stop"]).item()
            if event_number >= MIN_EVENTS and stop_probability > 0.5:
                break

            pitch = sample_category(last["pitch"], temperature, generator)
            gap = sample_category(last["gap"], temperature, generator)
            duration = sample_category(last["duration"], temperature, generator)
            velocity = sample_category(last["velocity"], temperature, generator)

            # Avoid generating events beyond the ten-second musical window.
            proposed_onset = current_onset + gap
            if proposed_onset >= STEPS_PER_CLIP:
                break
            current_onset = proposed_onset

            events.append([pitch, gap, duration, velocity])
            pitches.append(pitch)
            gaps.append(gap)
            durations.append(duration)
            velocities.append(velocity)

    return events


def save_midi(events, output_path):
    midi = pretty_midi.PrettyMIDI(initial_tempo=BPM)
    instrument = pretty_midi.Instrument(program=0, name="Emotion Conditioned Piano")
    seconds_per_step = 60.0 / BPM / 4.0
    current_step = 0

    for pitch, gap, duration_index, velocity_bin in events:
        current_step += int(gap)
        if current_step >= STEPS_PER_CLIP:
            break

        start = current_step * seconds_per_step
        # duration_index is zero-based; convert back to 1–64 steps.
        duration_steps = int(duration_index) + 1
        end_step = min(current_step + duration_steps, STEPS_PER_CLIP)
        end = end_step * seconds_per_step
        velocity = int(np.clip(velocity_bin * 8 + 5, 1, 127))

        if end > start:
            instrument.notes.append(pretty_midi.Note(
                velocity=velocity,
                pitch=int(pitch),
                start=float(start),
                end=float(end)
            ))

    midi.instruments.append(instrument)
    midi.write(str(output_path))
    return instrument.notes


def render_audio(midi_path, wav_path):
    fluidsynth = shutil.which("fluidsynth")
    if not fluidsynth:
        print("FluidSynth not found. MIDI file was saved, but WAV was not rendered.")
        return False
    if not SOUNDFONT.exists():
        print(f"SoundFont not found: {SOUNDFONT}. MIDI file was saved, but WAV was not rendered.")
        return False

    temp_wav = wav_path.with_name(wav_path.stem + "_rendered.wav")
    try:
        subprocess.run(
            [fluidsynth, "-ni", "-F", str(temp_wav), str(SOUNDFONT), str(midi_path)],
            check=True, capture_output=True, text=True
        )
        audio, sample_rate = sf.read(str(temp_wav), dtype="float32", always_2d=True)
        target_samples = int(round(CLIP_SECONDS * sample_rate))

        if len(audio) < target_samples:
            audio = np.pad(audio, ((0, target_samples - len(audio)), (0, 0)))
        else:
            audio = audio[:target_samples].copy()

        # Gentle 0.6-second fade to reduce the abrupt cutoff at the clip boundary.
        fade_samples = min(int(0.6 * sample_rate), target_samples)
        if fade_samples > 0:
            fade = np.linspace(1.0, 0.0, fade_samples, dtype=np.float32)
            audio[-fade_samples:, :] *= fade[:, None]

        sf.write(str(wav_path), audio, sample_rate)
        temp_wav.unlink(missing_ok=True)
        return True
    except Exception as error:
        print(f"Audio rendering failed: {error}")
        if temp_wav.exists():
            temp_wav.unlink(missing_ok=True)
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Generate a ten-second music clip using the V3 emotion-conditioned event LSTM."
    )
    parser.add_argument("--mood", choices=list(MOODS.keys()), default="happy")
    parser.add_argument("--arousal", type=float, default=None,
                        help="Optional continuous arousal value in [-1, 1].")
    parser.add_argument("--valence", type=float, default=None,
                        help="Optional continuous valence value in [-1, 1].")
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default=None,
                        help="Optional output name (without extension).")
    args = parser.parse_args()

    if (args.arousal is None) != (args.valence is None):
        parser.error("Provide both --arousal and --valence, or neither.")
    if args.arousal is not None:
        if not (-1.0 <= args.arousal <= 1.0 and -1.0 <= args.valence <= 1.0):
            parser.error("Arousal and valence must be between -1 and 1.")
        condition = [args.arousal, args.valence]
        # The V3 model also requires a categorical mood embedding. Choose the
        # nearest quadrant anchor by signs; continuous A/V values remain intact.
        if args.arousal >= 0 and args.valence >= 0:
            mood_index, inferred_mood = 0, "happy"
        elif args.arousal >= 0 and args.valence < 0:
            mood_index, inferred_mood = 1, "angry"
        elif args.arousal < 0 and args.valence < 0:
            mood_index, inferred_mood = 2, "sad"
        else:
            mood_index, inferred_mood = 3, "relaxed"
        print(
            f"Custom A/V: {condition}; categorical embedding: {inferred_mood}. "
            "This nearest-quadrant combination is not independently validated."
        )
        mood_name = inferred_mood
    else:
        condition = MOODS[args.mood]["av"]
        mood_index = MOODS[args.mood]["index"]
        mood_name = args.mood

    output_name = args.output or f"{mood_name}_seed{args.seed}"
    midi_path = MIDI_DIR / f"{output_name}.mid"
    wav_path = AUDIO_DIR / f"{output_name}.wav"

    print("=" * 62)
    print("ON-DEMAND EMOTION-CONDITIONED MUSIC GENERATION — V3")
    print("=" * 62)
    print("Device:", DEVICE)
    print("Mood:", mood_name)
    print("Arousal / Valence:", condition)
    print("Temperature:", args.temperature)
    print("Seed:", args.seed)

    model = load_model()
    events = generate_events(model, condition, mood_index, args.seed, args.temperature)
    notes = save_midi(events, midi_path)
    rendered = render_audio(midi_path, wav_path)

    if notes:
        final_note = max(notes, key=lambda note: note.end)
        print(f"Last note ends at: {final_note.end:.2f}s")
        print(f"Final note pitch: {final_note.pitch}")

    print("Generated events:", len(events))
    print("Saved MIDI:", midi_path)
    if rendered:
        print("Saved WAV:", wav_path)
        print("WAV duration: 10.00 seconds (with a 0.60-second fade-out)")
    else:
        print("WAV not created; use the saved MIDI file.")


if __name__ == "__main__":
    main()