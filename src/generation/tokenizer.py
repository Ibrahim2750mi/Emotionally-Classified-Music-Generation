"""Tempo-aware MidiTok REMI tokenization and mid-piece window slicing."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from miditok import REMI, TokenizerConfig
from symusic import Note, Score, Tempo, TimeSignature, Track


def build_tokenizer(cfg: dict) -> REMI:
    """Create a MidiTok REMI tokenizer with tempo tokens explicitly enabled."""
    sym = cfg["symbolic"]
    tok_cfg = TokenizerConfig(
        pitch_range=tuple(sym["pitch_range"]),
        beat_res={(0, 4): int(sym["beat_res_0_4"]), (4, 12): int(sym["beat_res_4_12"])},
        num_velocities=int(sym["num_velocities"]),
        use_chords=False,
        use_rests=False,
        use_tempos=bool(sym["use_tempos"]),
        num_tempos=int(sym["num_tempos"]),
        tempo_range=tuple(sym["tempo_range"]),
    )
    return REMI(tok_cfg)


def get_tempo_at(score_sec: Score, t_sec: float, default_bpm: float = 120.0) -> float:
    """Return the active BPM at t_sec by scanning tempo events up to t_sec."""
    tempos = sorted(score_sec.tempos, key=lambda item: float(item.time))
    if not tempos:
        return float(default_bpm)
    active = float(tempos[0].qpm)
    for event in tempos:
        if float(event.time) <= t_sec + 1e-6:
            active = float(event.qpm)
        else:
            break
    return active


def get_timesig_at(score_sec: Score, t_sec: float) -> tuple[int, int]:
    """Return the active (numerator, denominator) time signature at t_sec."""
    sigs = sorted(score_sec.time_signatures, key=lambda item: float(item.time))
    if not sigs:
        return (4, 4)
    num, den = int(sigs[0].numerator), int(sigs[0].denominator)
    for sig in sigs:
        if float(sig.time) <= t_sec + 1e-6:
            num, den = int(sig.numerator), int(sig.denominator)
        else:
            break
    return (num, den)


def slice_score_window(
    score_sec: Score,
    t_start: float,
    window_sec: float,
    min_pitch: int = 21,
    max_pitch: int = 108,
    min_notes: int = 8,
) -> Score | None:
    """Slice [t_start, t_start + window_sec) into a single-piano ScoreTick.

    Carries over the tempo active at t_start into a t=0 Tempo event, retains
    in-window tempo changes, merges non-drum tracks, and rejects windows with
    notes outside [min_pitch, max_pitch] or fewer than min_notes notes.
    """
    t_end = t_start + window_sec
    tpq = int(score_sec.tpq) if score_sec.tpq > 0 else 480
    sliced = Score(tpq, ttype="tick").to("second")

    # Carry over tempo and time signature active at window start (t=0).
    start_bpm = get_tempo_at(score_sec, t_start)
    sliced.tempos.append(Tempo(0.0, start_bpm, ttype="second"))
    for event in sorted(score_sec.tempos, key=lambda item: float(item.time)):
        et = float(event.time)
        if t_start + 1e-6 < et < t_end - 1e-6:
            sliced.tempos.append(Tempo(et - t_start, float(event.qpm), ttype="second"))

    num, den = get_timesig_at(score_sec, t_start)
    sliced.time_signatures.append(TimeSignature(0.0, num, den, ttype="second"))

    merged = Track(program=0, is_drum=False, name="Piano", ttype="second")
    collected: list[tuple[float, float, int, int]] = []
    for track in score_sec.tracks:
        if track.is_drum:
            continue
        for note in track.notes:
            n_start = float(note.time)
            if t_start - 1e-6 <= n_start < t_end - 1e-6:
                pitch = int(note.pitch)
                if pitch < min_pitch or pitch > max_pitch:
                    return None
                rel_start = max(0.0, n_start - t_start)
                rel_dur = min(float(note.duration), window_sec - rel_start)
                if rel_dur > 0.02:
                    collected.append((rel_start, rel_dur, pitch, int(note.velocity)))

    if len(collected) < min_notes:
        return None

    collected.sort(key=lambda item: (item[0], item[2]))
    for rel_start, rel_dur, pitch, vel in collected:
        merged.notes.append(Note(rel_start, rel_dur, pitch, vel, ttype="second"))

    sliced.tracks.append(merged)
    return sliced.to("tick")


def encode_score(tokenizer: REMI, score_tick: Score) -> list[int]:
    """Encode a merged single-track ScoreTick into token IDs."""
    seq = tokenizer.encode(score_tick)
    if isinstance(seq, list):
        return list(seq[0].ids)
    return list(seq.ids)


def decode_tokens(tokenizer: REMI, token_ids: Iterable[int]) -> Score:
    """Decode a token ID sequence back into a ScoreTick."""
    ids = [int(x) for x in token_ids]
    return tokenizer.decode([ids])


def measure_score_duration_sec(score: Score) -> float:
    """Measure end-to-end wall-clock duration in seconds using active tempos."""
    sec_score = score.to("second")
    max_end = 0.0
    for track in sec_score.tracks:
        for note in track.notes:
            max_end = max(max_end, float(note.time) + float(note.duration))
    return max_end


def build_demo_score(bpm: float = 132.0) -> Score:
    """Build a short in-memory 4-bar solo-piano ScoreTick for smoke tests."""
    score = Score(480, ttype="tick").to("second")
    score.tempos.append(Tempo(0.0, bpm, ttype="second"))
    score.time_signatures.append(TimeSignature(0.0, 4, 4, ttype="second"))
    track = Track(program=0, is_drum=False, name="Piano", ttype="second")
    beat = 60.0 / bpm
    melody = [60, 64, 67, 72, 71, 67, 64, 62, 60, 64, 67, 71, 72, 67, 64, 60]
    for i, pitch in enumerate(melody):
        track.notes.append(Note(i * 0.5 * beat, 0.45 * beat, pitch, 84, ttype="second"))
    score.tracks.append(track)
    return score.to("tick")


def dump_score(score: Score, out_path: str | Path) -> Path:
    """Write a symusic Score to a MIDI file on disk."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    score.dump_midi(str(target))
    return target
