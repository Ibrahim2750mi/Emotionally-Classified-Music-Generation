"""MIDI-to-WAV synthesis via FluidSynth CLI subprocess."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


DEFAULT_SOUNDFONT_CANDIDATES = (
    "/usr/share/sounds/sf2/TimGM6mb.sf2",
    "/usr/share/sounds/sf2/FluidR3_GM.sf2",
    "/opt/homebrew/share/soundfonts/default.sf2",
)


def find_fluidsynth_binary() -> str | None:
    """Return path to the fluidsynth executable if installed on PATH."""
    return shutil.which("fluidsynth")


def find_soundfont(explicit_path: str | Path | None = None) -> Path | None:
    """Locate an installed SoundFont (.sf2) file from config, env, or system paths."""
    env_sf2 = os.environ.get("SOUNDFONT_PATH")
    candidates: list[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    if env_sf2:
        candidates.append(Path(env_sf2))
    candidates.extend(Path(p) for p in DEFAULT_SOUNDFONT_CANDIDATES)
    for path in candidates:
        if path.exists() and path.is_file():
            return path
    return None


def synthesize_midi(
    midi_path: str | Path,
    wav_path: str | Path,
    soundfont_path: str | Path | None = None,
    sample_rate: int = 22050,
) -> Path:
    """Render a MIDI file to WAV using FluidSynth CLI.

    Raises RuntimeError with actionable install hints if FluidSynth or a
    SoundFont cannot be located on the current machine.
    """
    binary = find_fluidsynth_binary()
    if binary is None:
        raise RuntimeError(
            "fluidsynth binary not found on PATH. Install via `packages.txt` on Linux "
            "or `brew install fluid-synth` on macOS."
        )

    sf2 = find_soundfont(soundfont_path)
    if sf2 is None:
        raise RuntimeError(
            "No SoundFont (.sf2) found. Install `timgm6mb-soundfont` or set SOUNDFONT_PATH."
        )

    out_wav = Path(wav_path)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        binary,
        "-ni",
        str(sf2),
        str(midi_path),
        "-F",
        str(out_wav),
        "-r",
        str(sample_rate),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not out_wav.exists() or out_wav.stat().st_size == 0:
        raise RuntimeError(
            f"FluidSynth failed (code={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
        )
    return out_wav
