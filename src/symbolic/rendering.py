"""Deterministic MIDI -> audio rendering for the cross-domain probe (Phase H).

Renderers:
  * ``soundfont``: sample-based piano from a SoundFont via TinySoundFont (``tinysoundfont``
    wheel, MIT). Default bank: GeneralUser GS v2.0.3 "Grand Piano" (bank 0, preset 0; free for
    any use, see its LICENSE.txt). Rendered at 44.1 kHz and resampled to 16 kHz with a
    polyphase anti-aliasing filter; notes and CC64 sustain events come from the MIDI.
  * ``fluidsynth``: the FluidSynth CLI with a user-provided General MIDI SoundFont
    (``--soundfont path.sf2``). Used only when both are available; never downloaded.
  * ``additive``: a dependency-free, deterministic piano-like additive synthesiser
    (8 partials, slight inharmonicity, pitch-dependent exponential decay, 5 ms attack,
    80 ms release, sustain pedal extends releases until pedal-up, velocity -> amplitude
    via (v/127)^1.6). It is NOT a realistic piano; results are a lower bound on what
    a better renderer would show and are labelled with the renderer name.

Loudness is controlled because the DEAM audio is not loudness-normalised and the
audio recognisers might rely on level. The level metric is identical to the
Module 2.3 audit: mean over frames of total mel power in dB (Module 1 log-mel).
  * ``velocity`` variant: one global gain for the whole clip set so the median clip
    matches the DEAM development median level; between-clip dynamics are kept.
  * ``matched`` variant: per-clip gain to the DEAM median; the level cue is removed.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
DEAM_MEDIAN_LEVEL_DB = -22.13      # DEAM development median mel level (results/verification/audio_provenance_audit.json)
PARTIALS = 8
DEFAULT_SOUNDFONT = Path(os.environ.get("EMOTION_SOUNDFONT", "models/soundfonts/GeneralUser-GS.sf2"))


def soundfont(notes, pedal, sf2=DEFAULT_SOUNDFONT, sr=SAMPLE_RATE, render_rate=44100, preset=0, tail=1.5):
    """Sample-based rendering of (start, end, pitch, velocity) notes with CC64 sustain intervals."""
    import tinysoundfont
    from math import gcd
    from scipy.signal import resample_poly
    notes = np.asarray(notes, float).reshape(-1, 4)
    synth = tinysoundfont.Synth(samplerate=render_rate)
    sfid = synth.sfload(str(sf2))
    synth.program_select(0, sfid, 0, preset)
    events = []                                   # (time, order, kind, a, b): note-offs before note-ons at ties
    for start, stop, pitch, velocity in notes:
        events.append((start, 1, "on", int(pitch), int(velocity)))
        events.append((max(stop, start + 1e-3), 0, "off", int(pitch), 0))
    for down, up in np.asarray(pedal if pedal is not None else [], float).reshape(-1, 2):
        events.append((down, 0, "cc", 64, 127))
        events.append((up, 0, "cc", 64, 0))
    events.sort(key=lambda e: (e[0], e[1]))
    end = (max(e[0] for e in events) if events else 0.0) + tail
    chunks, cursor = [], 0
    for t, _, kind, a, b in events + [(end, 2, "end", 0, 0)]:
        target = int(round(t * render_rate))
        if target > cursor:
            chunks.append(np.frombuffer(synth.generate(target - cursor), dtype=np.float32).copy())
            cursor = target
        if kind == "on":
            synth.noteon(0, a, b)
        elif kind == "off":
            synth.noteoff(0, a)
        elif kind == "cc":
            synth.control_change(0, a, b)
    stereo = np.concatenate(chunks).reshape(-1, 2) if chunks else np.zeros((render_rate, 2), np.float32)
    mono = stereo.mean(1).astype(np.float64)
    g = gcd(render_rate, sr)
    out = resample_poly(mono, sr // g, render_rate // g)
    last = np.nonzero(np.abs(out) > 1e-5)[0]
    return out[: last[-1] + 1].astype(np.float32) if len(last) else out.astype(np.float32)


def available_fluidsynth(soundfont=None):
    return bool(soundfont and Path(soundfont).is_file() and shutil.which("fluidsynth"))


def additive(notes, pedal, sr=SAMPLE_RATE, tail=1.0):
    """notes: (n, 4) start, end, pitch, velocity in seconds; pedal: list of (down, up) seconds."""
    notes = np.asarray(notes, float).reshape(-1, 4)
    end = float(notes[:, 1].max()) if len(notes) else 0.0
    out = np.zeros(int((end + tail + 2.0) * sr) + 1, np.float64)
    pedal = sorted(map(tuple, np.asarray(pedal if pedal is not None else [], float).reshape(-1, 2)))
    for start, stop, pitch, velocity in notes:
        release_at = stop
        for down, up in pedal:                    # sustain: note keeps sounding until pedal-up
            if down <= stop < up:
                release_at = max(stop, up)
                break
        f0 = 440.0 * 2 ** ((pitch - 69) / 12)
        decay = 0.6 + 2.2 * (pitch - 21) / 87      # higher notes decay faster (1/s)
        dur = release_at - start + 0.08
        n = int(dur * sr)
        if n <= 0:
            continue
        t = np.arange(n) / sr
        wave = np.zeros(n)
        for k in range(1, PARTIALS + 1):
            fk = f0 * k * np.sqrt(1 + 0.0004 * k * k)
            if fk >= sr / 2:
                break
            wave += (k ** -1.2) * np.exp(-decay * (1 + 0.35 * (k - 1)) * t) * np.sin(2 * np.pi * fk * t)
        env = np.minimum(1.0, t / 0.005)
        hold = release_at - start
        env *= np.where(t <= hold, 1.0, np.clip(1 - (t - hold) / 0.08, 0, 1))
        amp = (velocity / 127.0) ** 1.6 * 0.25
        first = int(start * sr)
        out[first:first + n] += amp * wave * env
    last = np.nonzero(np.abs(out) > 1e-6)[0]
    out = out[: last[-1] + 1] if len(last) else out[: sr]
    return out.astype(np.float32)


def fluidsynth(midi_bytes, soundfont, sr=SAMPLE_RATE):
    import soundfile as sf
    with tempfile.TemporaryDirectory() as tmp:
        mid, wav = Path(tmp) / "in.mid", Path(tmp) / "out.wav"
        mid.write_bytes(midi_bytes)
        subprocess.run(["fluidsynth", "-ni", "-g", "1.0", "-r", str(sr), "-F", str(wav), str(soundfont), str(mid)],
                       check=True, capture_output=True, timeout=600)
        x, rate = sf.read(wav, dtype="float32", always_2d=True)
    if rate != sr:
        raise ValueError("FluidSynth ignored the requested sample rate")
    return x.mean(1)


def mel_level_db(wave, cfg):
    """Module 2.3 audit level: mean total mel power (dB) of the Module 1 log-mel."""
    from src.preprocessing.feature_extraction import log_mel
    width = cfg["sample_rate"] * cfg["clip_seconds"]
    levels = []
    for start in range(0, max(1, len(wave) - width + 1), width):
        seg = wave[start:start + width]
        seg = np.pad(seg, (0, width - len(seg)))
        mel = log_mel(seg, cfg)
        levels.append(np.mean(10 * np.log10(np.maximum((10 ** (mel / 10)).sum(0), 1e-10))))
    return float(np.mean(levels))


def apply_gain(wave, gain_db):
    y = wave * 10 ** (gain_db / 20)
    clipped = int((np.abs(y) > 0.999).sum())
    return np.clip(y, -0.999, 0.999).astype(np.float32), clipped


def gains(levels, mode, target=DEAM_MEDIAN_LEVEL_DB):
    levels = np.asarray(levels, float)
    if mode == "velocity":
        return np.full(len(levels), target - float(np.median(levels)))
    if mode == "matched":
        return target - levels
    raise ValueError(mode)
