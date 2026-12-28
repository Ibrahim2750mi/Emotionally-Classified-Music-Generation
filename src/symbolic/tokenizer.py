"""REMI tokenisation, chunking and leakage-safe input builders.

Two separate builders exist on purpose:
* ``classification_input``: BOS + musical tokens + EOS (+ PAD). It raises if any
  emotion-conditioning token is present, so labels can never become inputs.
* ``generation_input``: an emotion (Q1-Q4) or NONE token, then BOS + tokens.
  Reserved for Module 3; never used by the recogniser.

Chunks start at Bar tokens so no musical event is split. A bar longer than the
budget is split at a Position token (the start of a new onset group).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from src.common import ROOT, save_json

CONFIG = ROOT / "configs" / "tokenization.yaml"
EMOTION_TOKENS = ("Q1_None", "Q2_None", "Q3_None", "Q4_None", "NONE_None")


def load_config(path=CONFIG):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


@lru_cache(maxsize=4)
def _tokenizer(config_json: str):
    from miditok import REMI, TokenizerConfig
    cfg = json.loads(config_json)
    beat_res = {tuple(int(v) for v in k.split("_")): r for k, r in cfg["beat_res"].items()}
    return REMI(TokenizerConfig(
        pitch_range=tuple(cfg["pitch_range"]), beat_res=beat_res, num_velocities=cfg["num_velocities"],
        use_velocities=cfg["use_velocities"], use_sustain_pedals=cfg["use_sustain_pedals"],
        sustain_pedal_duration=cfg["sustain_pedal_duration"], use_tempos=cfg["use_tempos"],
        num_tempos=cfg["num_tempos"], tempo_range=tuple(cfg["tempo_range"]),
        use_time_signatures=cfg["use_time_signatures"], special_tokens=list(cfg["special_tokens"])))


def tokenizer(cfg=None):
    cfg = cfg or load_config()
    return _tokenizer(json.dumps(cfg, sort_keys=True))


def fingerprint(cfg=None):
    tok = tokenizer(cfg)
    vocab = sorted(tok.vocab.items(), key=lambda kv: kv[1])
    return hashlib.sha256(json.dumps(dict(config=cfg or load_config(), vocab=vocab), sort_keys=True).encode()).hexdigest()


def special_ids(cfg=None):
    tok = tokenizer(cfg)
    return {name.split("_")[0]: tok.vocab[name] for name in tok.vocab if name.endswith("_None")
            and name.split("_")[0] in ("PAD", "BOS", "EOS", "MASK", "Q1", "Q2", "Q3", "Q4", "NONE")}


def encode_midi(source, cfg=None):
    """MIDI bytes or path -> list of REMI token ids (no special tokens)."""
    import symusic
    data = Path(source).read_bytes() if isinstance(source, (str, Path)) else source
    score = symusic.Score.from_midi(data)
    seqs = tokenizer(cfg).encode(score)
    seq = seqs[0] if isinstance(seqs, list) else seqs
    return list(seq.ids)


def decode_tokens(ids, cfg=None, path=None):
    """Token ids (specials removed) -> symusic Score; optionally written to a MIDI file."""
    from miditok import TokSequence
    tok = tokenizer(cfg)
    specials = set(special_ids(cfg).values())
    clean = [int(i) for i in ids if int(i) not in specials]
    validate_ids(clean, cfg)
    score = tok.decode([TokSequence(ids=clean)])
    if path is not None:
        score.dump_midi(str(path))
    return score


def id_to_token(cfg=None):
    tok = tokenizer(cfg)
    return {i: t for t, i in tok.vocab.items()}


def validate_ids(ids, cfg=None, max_error_ratio=0.0):
    """Reject unknown ids and ungrammatical REMI sequences (MidiTok error ratio)."""
    from miditok import TokSequence
    tok = tokenizer(cfg)
    n = len(tok)
    bad = [i for i in ids if not 0 <= int(i) < n]
    if bad:
        raise ValueError(f"Unknown token ids: {bad[:5]}")
    if ids:
        seq = TokSequence(ids=[int(i) for i in ids])
        tok.complete_sequence(seq)
        ratio = tok.tokens_errors(seq)
        ratio = ratio[0] if isinstance(ratio, list) else ratio
        if ratio > max_error_ratio:
            raise ValueError(f"Invalid REMI token order (error ratio {ratio:.3f})")
    return True


@dataclass(frozen=True)
class Chunk:
    clip_id: str
    song: str
    start: int            # token offset in the clip sequence
    end: int
    bar: int              # bar index of the first token
    ids: tuple


def bar_starts(ids, cfg=None):
    tok = tokenizer(cfg)
    bar = tok.vocab["Bar_None"]
    return [i for i, t in enumerate(ids) if t == bar]


def chunk_clip(clip_id, song, ids, length, stride=None, cfg=None, min_tokens=32):
    """Bar-aligned chunks of at most ``length - 2`` tokens (room for BOS/EOS).

    ``stride=None`` gives non-overlapping evaluation chunks covering the clip.
    With a stride, chunk starts advance to the first bar at or after start+stride.
    """
    budget = length - 2
    tok = tokenizer(cfg)
    position_ids = {i for t, i in tok.vocab.items() if t.startswith("Position_")}
    bars = bar_starts(ids, cfg) or [0]
    if bars[0] != 0:
        bars = [0] + bars
    chunks, start, bar_index = [], 0, 0
    while start < len(ids):
        end = min(len(ids), start + budget)
        if end < len(ids):
            cut = [b for b in bars if start < b <= end]
            if cut:
                end = cut[-1]
            else:   # single bar longer than the budget: cut before the last onset group
                onsets = [j for j in range(start + 1, end + 1) if ids[j] in position_ids]
                end = onsets[-1] if onsets else end
        if end - start >= min_tokens or not chunks:
            bar_index = sum(1 for b in bars if b <= start) - 1
            chunks.append(Chunk(clip_id, song, start, end, bar_index, tuple(ids[start:end])))
        if end >= len(ids):
            break
        if stride is None:
            start = end
        else:
            target = start + stride
            nxt = [b for b in bars if b >= target and b > start]
            start = nxt[0] if nxt and nxt[0] < end else end
    return chunks


def classification_input(chunk_ids, length, cfg=None):
    """BOS + tokens + EOS, padded. Raises if any emotion-conditioning token is present."""
    sp = special_ids(cfg)
    forbidden = {sp[k] for k in ("Q1", "Q2", "Q3", "Q4", "NONE")}
    if forbidden & set(int(i) for i in chunk_ids):
        raise ValueError("Emotion token found in a classifier input")
    body = [sp["BOS"], *[int(i) for i in chunk_ids][:length - 2], sp["EOS"]]
    ids = np.full(length, sp["PAD"], dtype=np.int64)
    ids[:len(body)] = body
    mask = np.zeros(length, dtype=bool)
    mask[:len(body)] = True
    return ids, mask


def generation_input(chunk_ids, quadrant, length, cfg=None):
    """[Qk|NONE] + BOS + tokens + EOS for future emotion-conditioned generation (Module 3)."""
    sp = special_ids(cfg)
    cond = sp[quadrant] if quadrant in ("Q1", "Q2", "Q3", "Q4") else sp["NONE"]
    body = [cond, sp["BOS"], *[int(i) for i in chunk_ids][:length - 3], sp["EOS"]]
    ids = np.full(length, sp["PAD"], dtype=np.int64)
    ids[:len(body)] = body
    mask = np.zeros(length, dtype=bool)
    mask[:len(body)] = True
    return ids, mask


def save_tokenizer_artifacts(out_dir, cfg=None):
    tok = tokenizer(cfg)
    cfg = cfg or load_config()
    out_dir = Path(out_dir)
    save_json(out_dir / "tokenizer_config.json", dict(config=cfg, miditok_params=json.loads(json.dumps(tok.to_dict(), default=str)),
                                                       vocab_size=len(tok), fingerprint=fingerprint(cfg),
                                                       learned_vocabulary=False,
                                                       note="No BPE or learned vocabulary; nothing is fitted on data."))
    save_json(out_dir / "vocabulary.json", dict(sorted(tok.vocab.items(), key=lambda kv: kv[1])))
