"""UI-agnostic pipeline facade for Day 2 walking skeleton and future inference."""

from __future__ import annotations

import tempfile
from pathlib import Path

from src.dsp.audio_io import compute_rms, load_audio, normalize_rms, slice_or_pad
from src.dsp.spectrograms import extract_log_mel
from src.generation.tokenizer import (
    build_demo_score,
    build_tokenizer,
    decode_tokens,
    dump_score,
    encode_score,
    measure_score_duration_sec,
)
from src.synthesis.midi_to_wav import synthesize_midi
from src.utils import load_config


def run_walking_skeleton_roundtrip(
    bpm: float = 132.0,
    config_path: str | Path = "configs/default.yaml",
) -> dict:
    """Create a demo piano MIDI, round-trip via REMI (use_tempos=True), and render WAV."""
    cfg = load_config(config_path)
    tokenizer = build_tokenizer(cfg)
    score_tick = build_demo_score(bpm=bpm)
    token_ids = encode_score(tokenizer, score_tick)
    decoded_tick = decode_tokens(tokenizer, token_ids)
    duration_sec = measure_score_duration_sec(decoded_tick)

    tmp_dir = Path(tempfile.mkdtemp(prefix="emomusic_demo_"))
    midi_path = dump_score(decoded_tick, tmp_dir / "skeleton.mid")
    wav_path = tmp_dir / "skeleton.wav"

    synth_error = None
    wav_bytes = None
    try:
        synthesize_midi(
            midi_path,
            wav_path,
            sample_rate=int(cfg["audio"]["sample_rate"]),
        )
        wav_bytes = wav_path.read_bytes()
    except RuntimeError as exc:
        synth_error = str(exc)

    return {
        "token_count": len(token_ids),
        "duration_sec": round(duration_sec, 2),
        "midi_bytes": midi_path.read_bytes(),
        "wav_bytes": wav_bytes,
        "synth_error": synth_error,
    }


def inspect_uploaded_audio(
    file_bytes: bytes,
    suffix: str,
    config_path: str | Path = "configs/default.yaml",
) -> dict:
    """Decode an uploaded WAV/MP3 via librosa/ffmpeg, check RMS silence floor, and extract Log-Mel."""
    cfg = load_config(config_path)
    aud = cfg["audio"]
    sr = int(aud["sample_rate"])
    clip_sec = float(aud["clip_seconds"])

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = Path(tmp.name)

    try:
        waveform, loaded_sr = load_audio(tmp_path, sr=sr, mono=bool(aud["mono"]))
    finally:
        tmp_path.unlink(missing_ok=True)

    segment = slice_or_pad(waveform, sr=loaded_sr, start_sec=0.0, clip_sec=clip_sec)
    raw_rms = compute_rms(segment)
    _, is_silent = normalize_rms(
        segment, target_rms=float(aud["target_rms"]), rms_floor=float(aud["rms_floor"])
    )
    mel = extract_log_mel(
        segment,
        sr=loaded_sr,
        n_fft=int(aud["n_fft"]),
        hop_length=int(aud["hop_length"]),
        n_mels=int(aud["n_mels"]),
        fmin=float(aud["fmin"]),
        fmax=float(aud["fmax"]),
        top_db=float(aud["top_db"]),
    )
    return {
        "sample_rate": loaded_sr,
        "raw_duration_sec": round(waveform.shape[0] / float(loaded_sr), 2),
        "raw_rms": raw_rms,
        "is_silent": is_silent,
        "mel_shape": mel.shape,
        "mel": mel,
    }
