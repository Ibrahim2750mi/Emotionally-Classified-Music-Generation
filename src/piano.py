"""Week 3: turn piano notes (MIDI) into sound."""
from pathlib import Path

import numpy as np
import pretty_midi
import tinysoundfont

RATE = 44100
SOUNDFONT = Path(pretty_midi.__file__).with_name("TimGM6mb.sf2")     # recorded instrument sounds; preset 0 is a piano


def render(midi, rate=RATE):
    """PrettyMIDI object -> mono audio. Plays every note, and the sustain pedal, on one piano."""
    synth = tinysoundfont.Synth(samplerate=rate, gain=-12)
    synth.program_select(0, synth.sfload(str(SOUNDFONT)), 0, 0)
    events = []
    for instrument in midi.instruments:
        for n in instrument.notes:
            events.append((n.start, 2, lambda n=n: synth.noteon(0, n.pitch, n.velocity)))
            # Stops come before starts at the same moment, so repeated notes are heard again.
            events.append((n.end, 1, lambda n=n: synth.noteoff(0, n.pitch)))
        for c in instrument.control_changes:
            if c.number == 64:
                events.append((c.time, 0, lambda c=c: synth.control_change(0, 64, c.value)))
    events.sort(key=lambda e: e[:2])
    audio, position = [], 0
    for time, _, play in events + [(midi.get_end_time() + 0.5, 3, lambda: None)]:
        count = int(time * rate) - position
        if count > 0:
            audio.append(np.frombuffer(synth.generate(count), dtype=np.float32).reshape(-1, 2).mean(axis=1))
            position += count
        play()
    return np.concatenate(audio)
