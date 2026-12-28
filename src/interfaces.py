"""Public interfaces of the emotion recognition models (Modules 1-2) for Module 3 and the app.

Models come from the registry ``configs/models.yaml`` (one canonical bundle per task):
  * audio emotion:          audio_emotion_classifier         (B0 CatBoost pair, Module 2.1 bundle)
  * valence / arousal:      audio_valence_arousal_regressor  (M6: MERT + 709-D ridge; needs HF_HOME)
  * audio ranking:          audio_valence_arousal_regressor
  * MIDI emotion, ranking:  midi_emotion_ensemble            (F1-fusion: feature logistic + 3-seed BiGRU)
Pass ``model=``/``version=`` to use another registry entry (e.g. ``midi_feature_classifier``).
Tokens: REMI per ``configs/tokenization.yaml``.

Label convention everywhere: index 0..3 = Q1 happy, Q2 angry, Q3 sad, Q4 calm (Russell;
valence >= 0 and arousal >= 0 are positive).

Command line (prints JSON):
  python -m src.interfaces audio  song.mp3
  python -m src.interfaces va     song.mp3 [--model audio_emotion_classifier]
  python -m src.interfaces midi   piece.mid [--model midi_feature_classifier]
  python -m src.interfaces rank   --target calm a.mid b.mid c.mid [--domain audio]
"""
from __future__ import annotations

import argparse
import io
import json
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from src.paths import MODELS, REGISTRY, ROOT

LABELS = ("happy", "angry", "sad", "calm")
QUADRANTS = dict(zip(LABELS, ("Q1", "Q2", "Q3", "Q4")))


def _root():
    import os
    os.chdir(ROOT)


def _midi_bytes(midi) -> bytes:
    if isinstance(midi, (bytes, bytearray)):
        return bytes(midi)
    if isinstance(midi, (str, Path)):
        return Path(midi).read_bytes()
    if hasattr(midi, "write"):                         # pretty_midi.PrettyMIDI
        buf = io.BytesIO()
        midi.write(buf)
        return buf.getvalue()
    if hasattr(midi, "dumps_midi"):                    # symusic.Score
        return midi.dumps_midi()
    raise TypeError("midi must be bytes, a path, a PrettyMIDI or a symusic Score")


# --------------------------------------------------------------- registry
@lru_cache(maxsize=1)
def model_registry() -> dict:
    """The model registry (``configs/models.yaml``); defaults change only there."""
    import yaml
    return yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))


def resolve_version(domain, version=None) -> tuple[str, dict]:
    """(name, spec) of a registry entry; ``spec["path"]`` is absolute. Legacy identifiers are accepted."""
    registry = model_registry()
    reg = registry[domain]
    version = version or reg["default"]
    if version in registry.get("retired", {}):
        raise ValueError(f"Model {version!r} was retired: {registry['retired'][version]}")
    version = registry.get("aliases", {}).get(version, version)
    if version not in reg["versions"]:
        raise ValueError(f"Unknown {domain} model {version!r}; available: {sorted(reg['versions'])}")
    spec = dict(reg["versions"][version])
    spec["path"] = MODELS / spec["path"]
    if not spec["path"].exists():
        raise FileNotFoundError(f"{domain} model {version} not found at {spec['path']}")
    return version, spec


# ------------------------------------------------------------------ audio
def predict_audio_emotion(audio, model_dir=None) -> dict:
    """Quadrant, class probabilities, valence and arousal for a WAV/MP3 path or file object.

    Returns ``dict(quadrant, probabilities{label: p}, valence, arousal, axis_quadrant, model,
    regression_model, duration_s, padded, windows=[...])``.
    """
    _root()
    from src.audio.classifier import predict_file
    if model_dir is None:
        _, spec = resolve_version("audio")
        model_dir = spec["path"]
    return predict_file(audio, model_dir)


@lru_cache(maxsize=1)
def _regressor():
    from src.audio.regressor import runtime
    return runtime()


def predict_valence_arousal(audio, model_dir=None, version=None) -> dict:
    """Continuous valence/arousal in [-1, 1] (default: audio_valence_arousal_regressor, needs MERT weights).

    ``version="audio_emotion_classifier"`` uses the classifier's kernel ridge head instead (no MERT).
    """
    if model_dir is not None:
        r = predict_audio_emotion(audio, model_dir)
        return dict(valence=r["valence"], arousal=r["arousal"], model=r["regression_model"])
    name, spec = resolve_version("audio_regression", version)
    if spec["kind"] == "mert_ridge":
        _root()
        r = _regressor().predict(audio)
        return dict(valence=r["valence"], arousal=r["arousal"], model=name, windows=r["windows"])
    r = predict_audio_emotion(audio, spec["path"])
    return dict(valence=r["valence"], arousal=r["arousal"], model=r["regression_model"])


def audio_probabilities(audios: Iterable, model=None) -> np.ndarray:
    """(n, 4) quadrant probabilities of audio files with the audio ranking model."""
    name, spec = resolve_version("audio_ranking", model)
    rows = []
    for a in audios:
        if spec["kind"] == "mert_ridge":
            _root()
            r = _regressor().predict(a)
        else:
            r = predict_audio_emotion(a, spec["path"])
        rows.append([r["probabilities"][l] for l in LABELS])
    return np.asarray(rows)


# --------------------------------------------------------------- symbolic
@lru_cache(maxsize=4)
def _symbolic_model(name=None):
    """Load a MIDI model by registry name (or legacy identifier); default = registry default."""
    version, spec = resolve_version("symbolic", name)
    if spec["kind"] == "feature_classifier":
        import joblib
        bundle = joblib.load(spec["path"])
    elif spec["kind"] == "midi_ensemble":
        from src.symbolic.ensemble import MidiEmotionEnsemble
        bundle = dict(runtime=MidiEmotionEnsemble(spec["path"]))
    else:
        raise ValueError(f"Unsupported symbolic model kind {spec['kind']!r}")
    bundle["name"] = version
    return bundle


def symbolic_probabilities(midis: Iterable, model=None) -> np.ndarray:
    from src.symbolic.dataset import notes_and_pedal
    from src.symbolic.features import extract
    bundle = _symbolic_model(model)
    if "runtime" in bundle:
        return bundle["runtime"].probabilities([_midi_bytes(m) for m in midis])
    rows = []
    for m in midis:
        notes, pedal, _ = notes_and_pedal(_midi_bytes(m))
        if not len(notes):
            raise ValueError("MIDI contains no pitched notes")
        f = extract(notes, pedal)
        rows.append([f[k] for k in bundle["features"]])
    x = np.asarray(rows, float)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite symbolic features")
    p = bundle["model"].predict_proba(x)
    order = np.argsort(bundle["model"].classes_)
    return p[:, order]


def predict_symbolic_emotion(midi, model=None) -> dict:
    """Emotion of a piano MIDI (path, bytes, PrettyMIDI or symusic Score)."""
    p = symbolic_probabilities([midi], model)[0]
    k = int(np.argmax(p))
    return dict(quadrant=LABELS[k], emopia=QUADRANTS[LABELS[k]], probabilities=dict(zip(LABELS, map(float, p))),
                valence_positive=float(p[0] + p[3]), arousal_positive=float(p[0] + p[1]), model=_symbolic_model(model)["name"])


def target_index(target) -> int:
    """'happy'|'angry'|'sad'|'calm', 'Q1'..'Q4' or 0..3 -> class index; anything else raises ValueError."""
    if isinstance(target, str):
        t = target.strip()
        if t.upper() in ("Q1", "Q2", "Q3", "Q4"):
            return int(t[1]) - 1
        if t.lower() in LABELS:
            return LABELS.index(t.lower())
    elif isinstance(target, (int, np.integer)) and not isinstance(target, bool) and 0 <= int(target) < 4:
        return int(target)
    raise ValueError(f"Unknown target emotion {target!r}; use one of {LABELS}, Q1..Q4 or 0..3")


def score_emotion_candidates(candidates: Sequence, target, domain="symbolic", model=None) -> list[dict]:
    """Rank generated candidates by the recogniser's probability of the target emotion.

    ``target``: 'happy'|'angry'|'sad'|'calm', 'Q1'..'Q4' or 0..3. ``domain``: 'symbolic'
    (MIDI candidates; recommended - see the cross-domain assessment) or 'audio' (audio files).
    Returns the candidates' indices sorted best first with probabilities.
    """
    k = target_index(target)
    if domain == "symbolic":
        p = symbolic_probabilities(candidates, model)
    elif domain == "audio":
        p = audio_probabilities(candidates, model)
    else:
        raise ValueError("domain must be 'symbolic' or 'audio'")
    order = np.argsort(-p[:, k], kind="stable")
    return [dict(index=int(i), target=LABELS[k], score=float(p[i, k]), predicted=LABELS[int(p[i].argmax())],
                 probabilities=dict(zip(LABELS, map(float, p[i])))) for i in order]


# ----------------------------------------------------------------- tokens
def encode_midi(midi, emotion=None, cfg=None) -> list[int]:
    """Full-length REMI token ids (no padding, no truncation).

    Without ``emotion``: plain REMI ids with no special tokens (classifier inputs are made
    with ``tokenizer.classification_input``). With ``emotion`` (label, 'Q1'..'Q4' or 'NONE'):
    ``[Qk|NONE, BOS, ..., EOS]`` for emotion-conditioned generation in Module 3."""
    from src.symbolic import tokenizer as T
    ids = T.encode_midi(_midi_bytes(midi), cfg)
    if emotion is None:
        return ids
    if isinstance(emotion, str) and emotion.lower() in LABELS:
        emotion = QUADRANTS[emotion.lower()]
    if emotion not in ("Q1", "Q2", "Q3", "Q4", "NONE"):
        raise ValueError("emotion must be a label, Q1..Q4 or NONE")
    sp = T.special_ids(cfg)
    return [sp[emotion], sp["BOS"], *ids, sp["EOS"]]


def decode_tokens(ids, path=None, cfg=None):
    """symusic Score from REMI ids (special/emotion tokens stripped); optionally written to ``path``."""
    from src.symbolic import tokenizer as T
    return T.decode_tokens(ids, cfg, path)


__all__ = ["predict_audio_emotion", "predict_valence_arousal", "predict_symbolic_emotion", "symbolic_probabilities",
           "audio_probabilities", "score_emotion_candidates", "encode_midi", "decode_tokens", "model_registry",
           "resolve_version", "LABELS"]


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m src.interfaces", description="Emotion recognition from the command line.")
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("audio", help="quadrant, probabilities and valence/arousal of a recording")
    a.add_argument("file")
    v = sub.add_parser("va", help="valence/arousal of a recording")
    v.add_argument("file")
    v.add_argument("--model")
    m = sub.add_parser("midi", help="quadrant and probabilities of a piano MIDI")
    m.add_argument("file")
    m.add_argument("--model")
    r = sub.add_parser("rank", help="rank candidates by the probability of a target emotion")
    r.add_argument("files", nargs="+")
    r.add_argument("--target", required=True, help="happy|angry|sad|calm, Q1..Q4 or 0..3")
    r.add_argument("--domain", choices=["symbolic", "audio"], default="symbolic")
    r.add_argument("--model")
    args = p.parse_args(argv)
    files = [str(Path(f).resolve()) for f in getattr(args, "files", [getattr(args, "file", None)]) if f]
    if args.command == "audio":
        out = predict_audio_emotion(files[0])
        out.pop("windows")
    elif args.command == "va":
        out = predict_valence_arousal(files[0], version=args.model)
        out.pop("windows", None)
    elif args.command == "midi":
        out = predict_symbolic_emotion(files[0], args.model)
    else:
        target = int(args.target) if args.target.isdigit() else args.target
        out = [dict(file=files[x["index"]], **x) for x in score_emotion_candidates(files, target, args.domain, args.model)]
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
