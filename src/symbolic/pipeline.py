"""EMOPIA preparation and tokenisation pipeline (development partitions only).

Outputs
  results/verification/emopia_dataset_audit.json, emopia_tokenization_report.json,
  models/midi_tokenizer/{tokenizer_config.json, vocabulary.json}
  data/cache/midi/tokens_<fingerprint>.npz   (train/validation token cache)
"""
from __future__ import annotations

import zipfile

import numpy as np
import pandas as pd

from src.common import Progress, save_frame, save_json, sha256_file, utc_now
from src.symbolic import splits as S
from src.paths import MIDI_TOKENIZER, VERIFICATION
from src.symbolic.dataset import ARCHIVE, DATA, Clip, descriptive_audit
from src.symbolic.tokenizer import (chunk_clip, decode_tokens, encode_midi, fingerprint, load_config, save_tokenizer_artifacts,
                        tokenizer, validate_ids)


def development_clips(final=False):
    table = S.load_splits(final=final)
    return [Clip(r.clip_id, r.song, int(r.clip_id.rsplit("_", 1)[1]), r.quadrant, f"EMOPIA_2.2/midis/{r.clip_id}.mid")
            for r in table.itertuples()], table


def read_clip_bytes(clips, final=False):
    with zipfile.ZipFile(ARCHIVE) as z:
        out = {}
        for c in clips:
            S.guard(split_of(c.clip_id), final)
            out[c.clip_id] = z.read(c.member)
    return out


_SPLIT_CACHE = {}


def split_of(clip_id):
    if not _SPLIT_CACHE:
        table = pd.read_csv(S.SPLITS)
        _SPLIT_CACHE.update(zip(table.clip_id, table.split))
    return _SPLIT_CACHE[clip_id]


def prepare(log, force=False):
    manifest = S.prepare(log, force=force)
    clips, table = development_clips()
    blobs = read_clip_bytes(clips)
    stats = descriptive_audit(clips, blobs)
    summary = dict(created=utc_now(), dataset="EMOPIA 2.2 (Zenodo record 5257995)", split_manifest=str(S.MANIFEST),
                   split_decision=manifest["decision"], split_fingerprint=manifest["fingerprint"],
                   integrity=dict(clips_in_archive=manifest["clips_in_archive"], valid_midi=manifest["valid_midi"],
                                  invalid_midi=manifest["invalid_midi"], labels_without_midi=manifest["labels_without_midi"],
                                  exact_duplicate_groups_across_songs=manifest["exact_duplicate_groups_across_songs"],
                                  normalised_duplicate_groups_across_songs=manifest["normalised_duplicate_groups_across_songs"],
                                  near_duplicate_pairs=manifest["near_duplicate_pairs"], merged_song_groups=manifest["merged_song_groups"]),
                   split_checks=manifest["checks"],
                   descriptive_scope="train + validation clips only (test locked before descriptive analysis)",
                   descriptive=dict(clips=len(stats),
                                    by_quadrant=stats.groupby("quadrant")[["duration_s", "notes", "note_density", "velocity_mean",
                                                                            "polyphony_mean", "pedal_down_fraction"]].mean().round(3).to_dict("index"),
                                    quantiles=stats[["duration_s", "first_onset_s", "notes", "note_density", "pitch_min", "pitch_max",
                                                     "velocity_mean", "velocity_std", "polyphony_mean", "polyphony_max",
                                                     "pedal_events", "pedal_down_fraction"]].quantile([0, .05, .5, .95, 1]).round(3).to_dict(),
                                    tempo_values=stats.tempo.round(3).value_counts().to_dict(),
                                    tempo_changes=stats.tempo_changes.value_counts().to_dict(),
                                    time_signatures=stats.time_signature.value_counts().to_dict(),
                                    resolution=stats.resolution.value_counts().to_dict()),
                   findings=["All clips are single-track piano (program 0) with sustain-pedal CC64 and no drums.",
                             "Every clip carries one nominal 120 BPM tempo and 4/4 metre (audio transcriptions); "
                             "REMI bars are therefore fixed 2 s frames rather than musical bars.",
                             "Both pre-existing splits (Module 1 and official) let a same-content group cross partitions; "
                             "a new grouped split was created and the test partition locked."],
                   status="completed")
    save_json(VERIFICATION / "emopia_dataset_audit.json", summary)
    save_frame(stats, VERIFICATION / "emopia_development_clip_statistics.csv")
    log(f"EMOPIA development clips: {len(stats)}; split={manifest['decision']}")
    return summary


def token_cache_path(cfg=None):
    return DATA / f"tokens_{fingerprint(cfg)[:12]}.npz"


def tokenize(log, force=False, cfg=None):
    cfg = cfg or load_config()
    path = token_cache_path(cfg)
    clips, table = development_clips()
    if path.is_file() and not force:
        cache = load_tokens(cfg)
        if sorted(cache["clip_ids"]) == sorted(c.clip_id for c in clips):
            log(f"Reusing validated token cache {path.name}")
            return cache
    blobs = read_clip_bytes(clips)
    save_tokenizer_artifacts(MIDI_TOKENIZER, cfg)
    ids, offsets, names = [], [0], []
    report_rows = []
    progress = Progress(len(clips), log, "Tokenise")
    import symusic
    for i, c in enumerate(clips):
        seq = encode_midi(blobs[c.clip_id], cfg)
        validate_ids(seq, cfg)
        ids.extend(seq)
        offsets.append(len(ids))
        names.append(c.clip_id)
        report_rows.append(dict(clip_id=c.clip_id, split=split_of(c.clip_id), tokens=len(seq),
                                **round_trip(blobs[c.clip_id], seq, cfg)))
        if (i + 1) % 200 == 0:
            progress.step(200)
    progress.step(len(clips) % 200, "done")
    DATA.mkdir(parents=True, exist_ok=True)
    from src.common import save_npz
    save_npz(path, ids=np.asarray(ids, np.int32), offsets=np.asarray(offsets, np.int64), clip_ids=np.asarray(names, str),
             fingerprint=np.asarray(fingerprint(cfg)))
    rt = pd.DataFrame(report_rows)
    save_frame(rt, VERIFICATION / "emopia_tokenization_round_trip.csv")
    chunk_stats = {}
    for length in (512, 1024):
        n_eval = n_train = 0
        for c, seq in zip(names, split_sequences(np.asarray(ids), np.asarray(offsets))):
            n_eval += len(chunk_clip(c, "", list(seq), length, None, cfg))
            n_train += len(chunk_clip(c, "", list(seq), length, length // 2, cfg))
        chunk_stats[str(length)] = dict(eval_chunks=n_eval, train_chunks_with_overlap=n_train)
    report = dict(created=utc_now(), tokenizer_fingerprint=fingerprint(cfg), cache=str(path), cache_sha256=sha256_file(path),
                  clips=len(names), scope="train + validation (test locked)", vocab_size=len(tokenizer(cfg)),
                  tokens_per_clip=rt.tokens.describe().round(2).to_dict(),
                  round_trip=dict(note_count_exact=float((rt.note_delta == 0).mean()), note_delta_total=int(rt.note_delta.sum()),
                                  notes_dropped_out_of_range=int(rt.out_of_range.sum()),
                                  pitch_multiset_preserved=float(rt.pitch_multiset_equal.mean()),
                                  onset_error_ms=dict(mean=float(rt.onset_err_ms_mean.mean()), p95_of_clip_max=float(rt.onset_err_ms_max.quantile(.95)),
                                                      max=float(rt.onset_err_ms_max.max())),
                                  duration_error_ms=dict(mean=float(rt.duration_err_ms_mean.mean()), max=float(rt.duration_err_ms_max.max())),
                                  durations_clipped_at_max=int(rt.durations_clipped.sum()),
                                  velocity_error=dict(mean=float(rt.velocity_err_mean.mean()), max=float(rt.velocity_err_max.max())),
                                  pedal_count_exact_share=float((rt.pedal_delta == 0).mean()),
                                  pedal_intervals_retained_ratio=float(rt.pedals_decoded.sum() / max(1, rt.pedals_original.sum())),
                                  pedal_note="Re-pedalling within one 62.5 ms position step merges into one interval.",
                                  empty_sequences=int((rt.tokens == 0).sum()), invalid_or_stuck_notes=int(rt.zero_length_notes.sum()),
                                  token_error_ratio_max=float(rt.token_error_ratio.max())),
                  quantisation=dict(position_step_ms=62.5, velocity_bins=cfg["num_velocities"], max_duration_beats=12,
                                    tempo_note="Tempo bins of 10 BPM include 120 exactly; EMOPIA tempo is nominal."),
                  chunks=chunk_stats, status="completed")
    save_json(VERIFICATION / "emopia_tokenization_report.json", report)
    log(f"Tokenised {len(names)} clips; mean onset error {report['round_trip']['onset_error_ms']['mean']:.1f} ms; "
        f"note counts exact in {100 * report['round_trip']['note_count_exact']:.1f}% of clips")
    return load_tokens(cfg)


def split_sequences(ids, offsets):
    return [ids[offsets[i]:offsets[i + 1]] for i in range(len(offsets) - 1)]


def load_tokens(cfg=None):
    path = token_cache_path(cfg)
    with np.load(path, allow_pickle=False) as z:
        if str(z["fingerprint"]) != fingerprint(cfg):
            raise ValueError("Token cache was built with a different tokenizer configuration")
        ids, offsets, names = z["ids"], z["offsets"], z["clip_ids"].tolist()
    if offsets[0] != 0 or offsets[-1] != len(ids) or (np.diff(offsets) < 0).any() or len(names) != len(offsets) - 1:
        raise ValueError("Corrupted token cache offsets")
    if (ids < 0).any() or (ids >= len(tokenizer(cfg))).any():
        raise ValueError("Token cache contains unknown ids")
    for name in names:
        S.guard(split_of(name))
    seqs = split_sequences(ids, offsets)
    return dict(clip_ids=names, sequences=dict(zip(names, seqs)))


def _notes_seconds(score):
    s = score.to("second")
    out = []
    for track in s.tracks:
        out += [(n.time, n.time + n.duration, n.pitch, n.velocity) for n in track.notes]
    pedals = sum(len(t.pedals) for t in s.tracks)
    return np.array(sorted(out), float).reshape(-1, 4), pedals


def round_trip(data, ids, cfg=None):
    """MIDI -> tokens -> MIDI comparison with quantisation tolerance (no bitwise equality)."""
    import symusic
    from miditok import TokSequence
    original, ped_a = _notes_seconds(symusic.Score.from_midi(data))
    decoded, ped_b = _notes_seconds(decode_tokens(ids, cfg))
    in_range = (original[:, 2] >= 21) & (original[:, 2] <= 108)
    out_of_range = int((~in_range).sum())
    original = original[in_range]
    onset, dur, vel = [], [], []
    for p in np.unique(original[:, 2]):
        a = original[original[:, 2] == p]
        b = decoded[decoded[:, 2] == p]
        k = min(len(a), len(b))
        a, b = a[np.argsort(a[:, 0])][:k], b[np.argsort(b[:, 0])][:k]
        onset += list(np.abs(a[:, 0] - b[:, 0]))
        dur += list(np.abs((a[:, 1] - a[:, 0]) - (b[:, 1] - b[:, 0])))
        vel += list(np.abs(a[:, 3] - b[:, 3]))
    onset, dur, vel = (np.array(v) if v else np.zeros(1) for v in (onset, dur, vel))
    tok = tokenizer(cfg)
    seq = TokSequence(ids=list(map(int, ids)))
    tok.complete_sequence(seq)
    err = tok.tokens_errors(seq)
    max_beats_s = 12 * 0.5 + 0.0625      # longest duration token (12 beats at 120 BPM) plus one position step
    return dict(note_delta=int(len(decoded) - len(original)), out_of_range=out_of_range,
                pitch_multiset_equal=bool(np.array_equal(np.sort(original[:, 2]), np.sort(decoded[:, 2]))),
                onset_err_ms_mean=float(onset.mean() * 1000), onset_err_ms_max=float(onset.max() * 1000),
                duration_err_ms_mean=float(dur.mean() * 1000), duration_err_ms_max=float(dur.max() * 1000),
                durations_clipped=int(((original[:, 1] - original[:, 0]) > max_beats_s + 1e-6).sum()),
                velocity_err_mean=float(vel.mean()), velocity_err_max=float(vel.max()),
                pedal_delta=int(ped_b - ped_a), pedals_original=int(ped_a), pedals_decoded=int(ped_b), zero_length_notes=int((decoded[:, 1] <= decoded[:, 0]).sum()) if len(decoded) else 0,
                token_error_ratio=float(err[0] if isinstance(err, list) else err))
